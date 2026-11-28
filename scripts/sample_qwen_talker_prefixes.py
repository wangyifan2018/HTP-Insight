"""Generate real Code Predictor prefixes with the pinned Talker ONNX and synthetic prompts."""

import argparse

import numpy as np

from htp_insight.core import Core, atomic_write, encode
from htp_insight.profiles import make_session
from scripts.fuse_qwen3_tts_cp import VOCAB, WIDTH
from scripts.profile_qwen3_tts import fetch

FILES = {
    "talker_prefill.onnx": "dbf7f0bd64ee9bf5a793e9864de31e183423120b4c72a106e1e2bc1b2b5e9097",
    "talker_prefill.onnx.data": "2e6913f97e5e79d673238f62f6baaf787c1f625ec29d858c4ee8a98bb7fafc4f",
    "embeddings/talker_codec_embedding.npy": "47fa9e30f98b1528fc9b332d314f22a32fa33e187509a4d3537f8b2c31199e39",
}


def sample(session, embedding, seed, count):
    rng = np.random.default_rng(seed)
    prefixes, codes = [], []
    for case in range(count):
        length = 4 + case % 5
        tokens = rng.integers(0, VOCAB, size=length)
        prompt = embedding[tokens][None, :, :].copy()
        prompt[:, :2] += rng.normal(0, .025, (1, 2, WIDTH)).astype(np.float32)
        positions = np.broadcast_to(np.arange(length, dtype=np.int64), (3, 1, length)).copy()
        logits, hidden = session.run(["logits", "hidden_states"], {
            "inputs_embeds": prompt, "attention_mask": np.ones((1, length), np.int64), "position_ids": positions,
        })
        code = int(np.argmax(logits[0, -1, :VOCAB]))
        code_embedding = embedding[code].reshape(1, 1, WIDTH)
        prefixes.append(np.concatenate((hidden[:, -1:, :], code_embedding), axis=1))
        codes.append(code)
    batch = np.stack(prefixes)
    if not np.isfinite(batch).all():
        raise ValueError("Nonfinite Talker output")
    return batch, codes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mirror", action="store_true")
    args = cli.parse_args()
    core = Core()
    folder = core.inbox / "qwen3-tts-0.6b"
    fetch(folder, "hf-mirror.com" if args.mirror else "huggingface.co", FILES)
    embedding = np.load(folder / "embeddings/talker_codec_embedding.npy", allow_pickle=False)
    if embedding.ndim != 2 or embedding.shape[0] < VOCAB or embedding.shape[1] != WIDTH or embedding.dtype != np.float32:
        raise ValueError("Unexpected Talker codec embedding layout")
    session = make_session(folder / "talker_prefill.onnx", low_memory=True)
    work = core.root / "qwen3-tts-0.6b" / "talker-prefixes"
    work.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for name, seed, count in (("calibration", 419, 27), ("holdouts", 683, 12)):
        prefixes, codes = sample(session, embedding, seed, count)
        np.save(work / f"{name}.npy", prefixes, allow_pickle=False)
        metadata[name] = {"seed": seed, "count": count, "code0": codes}
        print(name, len(codes), flush=True)
    atomic_write(work / "source.json", encode({
        "input_origin": "Real Talker outputs from synthetic prompts built with the official codec embeddings",
        "source_sha256": FILES, **metadata,
    }))


if __name__ == "__main__":
    main()
