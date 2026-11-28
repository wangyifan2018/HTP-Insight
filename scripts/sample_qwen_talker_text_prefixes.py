"""Capture first-frame CP inputs by running the pinned Talker on natural text."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from htp_insight.core import atomic_write, encode
from htp_insight.profiles import make_session
from scripts.fuse_qwen3_tts_cp import VOCAB, WIDTH
from scripts.profile_qwen3_tts import REPO, REVISION

TEXT_SHAPE = (151936, 2048)
TEXT_BYTES = 1244659840


def fetch_rows(url, ids):
    def byte_range(start, size):
        stop = start + size - 1
        request = Request(url, headers={"Range": f"bytes={start}-{stop}"})
        with urlopen(request, timeout=30) as response:
            if (response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {start}-{stop}/{TEXT_BYTES}"):
                raise ValueError("The embedding server returned an unexpected range")
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("Truncated text embedding data")
        return data

    header = BytesIO(byte_range(0, 128))
    if (np.lib.format.read_magic(header) != (1, 0)
            or np.lib.format.read_array_header_1_0(header) != (TEXT_SHAPE, False, np.dtype("<f4"))):
        raise ValueError("Unexpected pinned text embedding layout")
    offset = header.tell()
    row_bytes = TEXT_SHAPE[1] * 4
    with ThreadPoolExecutor(max_workers=6) as workers:
        rows = list(workers.map(lambda index: byte_range(offset + int(index) * row_bytes, row_bytes), ids))
    return np.frombuffer(b"".join(rows), dtype="<f4").reshape(-1, TEXT_SHAPE[1])


def capture(model_dir, texts, speaker, language, host, output):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prefixes = [tokenizer(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")["input_ids"][:4]
                for text in texts]
    if not prefixes or any(len(ids) != 4 for ids in prefixes):
        raise ValueError("Expected at least one prompt with a content token")
    folder = model_dir / "embeddings"
    cfg = json.loads((folder / "config.json").read_bytes())
    talker = cfg["talker"]
    ids = np.unique([*np.asarray(prefixes).reshape(-1), cfg["tts"]["tts_bos_token_id"],
                     cfg["tts"]["tts_pad_token_id"]])
    if ids.min() < 0 or ids.max() >= TEXT_SHAPE[0]:
        raise ValueError("Tokenizer IDs are outside the pinned embedding table")
    table_path = folder / "text_embedding.npy"
    row_cache = output / "text-rows.npz"
    if table_path.is_file():
        table = np.load(table_path, mmap_mode="r", allow_pickle=False)
        if table.shape != TEXT_SHAPE or table.dtype != np.float32:
            raise ValueError("Incorrect text embedding table")
        rows = table[ids]
    elif row_cache.is_file():
        with np.load(row_cache, allow_pickle=False) as cached:
            if not np.array_equal(cached["ids"], ids):
                raise ValueError("Text row cache covers a different prompt set. Use a fresh output directory.")
            rows = cached["rows"]
    else:
        url = f"https://{host}/{REPO}/resolve/{REVISION}/embeddings/text_embedding.npy"
        rows = fetch_rows(url, ids)
        np.savez(row_cache, ids=ids, rows=rows)

    weight1, bias1, weight2, bias2 = (np.load(folder / f"text_projection_{name}.npy", allow_pickle=False)
                                     for name in ("fc1_weight", "fc1_bias", "fc2_weight", "fc2_bias"))
    hidden = rows @ weight1.T + bias1
    projected = (hidden / (1 + np.exp(-hidden))) @ weight2.T + bias2
    text = dict(zip(ids, projected))
    codec = np.load(folder / "talker_codec_embedding.npy", allow_pickle=False)
    neutral_speaker = np.zeros(WIDTH, dtype=np.float32) if speaker is None else np.load(speaker, allow_pickle=False)
    if neutral_speaker.size != WIDTH or not np.isfinite(neutral_speaker).all():
        raise ValueError("Expected a finite 1024-element speaker embedding")

    bos = text[cfg["tts"]["tts_bos_token_id"]]
    pad = text[cfg["tts"]["tts_pad_token_id"]]
    if language == "auto":
        lang_ids = [talker["codec_nothink_id"], talker["codec_think_bos_id"], talker["codec_think_eos_id"]]
    else:
        lang_ids = [talker["codec_think_id"], talker["codec_think_bos_id"],
                    talker["codec_language_id"][language], talker["codec_think_eos_id"]]
    codec_prefix = [*codec[lang_ids], neutral_speaker.reshape(WIDTH), codec[talker["codec_pad_id"]]]
    condition = np.stack(codec_prefix) + np.stack([*[pad] * (len(codec_prefix) - 1), bos])
    session = make_session(model_dir / "talker_prefill.onnx", low_memory=True)
    cp_prefixes, code0s = [], []
    for prompt in prefixes:
        model_input = np.stack([*(text[token] for token in prompt[:3]), *condition,
                                text[prompt[3]] + codec[talker["codec_bos_id"]]])[None].astype(np.float32)
        seq = model_input.shape[1]
        logits, hidden = session.run(["logits", "hidden_states"], {
            "inputs_embeds": model_input, "attention_mask": np.ones((1, seq), dtype=np.int64),
            "position_ids": np.broadcast_to(np.arange(seq, dtype=np.int64), (3, 1, seq)).copy(),
        })
        code0 = int(np.argmax(logits[0, -1, :VOCAB]))
        cp_prefixes.append(np.concatenate((hidden[:, -1:, :], codec[code0].reshape(1, 1, WIDTH)), axis=1))
        code0s.append(code0)
    result = np.stack(cp_prefixes)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite Talker output")
    np.save(output / "prefixes.npy", result, allow_pickle=False)
    atomic_write(output / "source.json", encode({
        "input_origin": "First audio frame of each natural-text prompt executed by the pinned Talker ONNX",
        "repo": REPO, "revision": REVISION, "language": language,
        "speaker": "zero embedding" if speaker is None else "provided embedding",
        "prefix_tokens": prefixes, "code0": code0s,
        "text_rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
    }))
    print(f"Saved {len(result)} prefixes to {output / 'prefixes.npy'}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-dir", type=Path, required=True)
    cli.add_argument("--texts", type=Path, required=True, help="UTF-8 natural text, one prompt per line")
    cli.add_argument("--speaker", type=Path, help="Optional NPY speaker embedding")
    cli.add_argument("--language", default="auto")
    cli.add_argument("--mirror", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    texts = [line.strip() for line in args.texts.read_text(encoding="utf-8").splitlines() if line.strip()]
    capture(args.model_dir, texts, args.speaker, args.language,
            "hf-mirror.com" if args.mirror else "huggingface.co", args.output)


if __name__ == "__main__":
    main()
