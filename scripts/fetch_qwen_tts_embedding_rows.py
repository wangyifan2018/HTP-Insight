"""Fetch only the text-embedding rows a prompt needs from the pinned 1.2 GB table."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

REPO = "romara-labs/Qwen3-TTS-12Hz-0.6B-Base-ONNX"
REVISION = "aee727788cab0154fcf663a9cc1aec2616704eca"
HOST = "https://hf-mirror.com"
HEADER_BYTES = 128
ROW_BYTES = 2048 * 4


def fetch_row(token_id):
    url = f'{HOST}/{REPO}/resolve/{REVISION}/embeddings/text_embedding.npy'
    start = HEADER_BYTES + token_id * ROW_BYTES
    blob = subprocess.run(['curl', '-sL', '--max-time', '60', '-r', f'{start}-{start + ROW_BYTES - 1}', url],
                          check=True, capture_output=True).stdout
    if len(blob) != ROW_BYTES:
        raise RuntimeError(f'row {token_id} came back with {len(blob)} bytes')
    return np.frombuffer(blob, dtype="<f4").copy()


def prompt_ids(model_dir, text):
    config = json.loads((model_dir / "embeddings/config.json").read_bytes())
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompt = f"<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n"
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].numpy().reshape(-1).tolist()
    tts = config["tts"]
    ids += [tts["tts_bos_token_id"], tts["tts_eos_token_id"], tts["tts_pad_token_id"]]
    return sorted({int(value) for value in ids})


def ensure_rows(model_dir, text, out):
    """Fetch any text-embedding row this prompt needs and cache them in ``out``."""
    rows = dict(np.load(out)) if out.is_file() else {}
    wanted = prompt_ids(model_dir, text)
    missing = [token_id for token_id in wanted if str(token_id) not in rows]
    for token_id in missing:
        rows[str(token_id)] = fetch_row(token_id)
    if missing:
        np.savez(out, **rows)
    return len(missing), len(wanted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    missing, wanted = ensure_rows(args.model_dir, args.text, args.out)
    print(f"{args.out}: fetched {missing} new rows, {wanted} needed by this prompt")


if __name__ == "__main__":
    main()
