"""Record the greedy ORT reference for each held-out Code Predictor prefix."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from htp_insight.core import atomic_write
from scripts.fuse_qwen3_tts_cp import STEPS, VOCAB, WIDTH
from scripts.sample_qwen3_tts_audio import cpu_predictor, load_embeddings


def round_to_grid(values, row, axis):
    shape = [1] * values.ndim
    shape[axis] = values.shape[axis]
    scale = np.asarray(row["scale"], dtype=np.float32).reshape(shape)
    lower = np.asarray(row["offset"], dtype=np.float32).reshape(shape)
    upper = lower + (1 << row["bw"]) - 1
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f"Invalid weight scale for {row['name']}")
    return np.clip(np.rint(values / scale), lower, upper) * scale


def materialize_seqmse_reference(source, builds):
    """Round the dynamic CP's 35 body weights and 15 packed head slices."""
    params = [{row["name"]: row for row in json.loads(
        (builds / f"seqmse-{step:02d}.encodings").read_bytes())["param_encodings"]}
        for step in range(1, STEPS + 1)]
    body = {name: row for name, row in params[0].items() if not name.startswith("head_")}
    heads = [rows[f"head_{index}"] for index, rows in enumerate(params)]
    if len(body) != 35 or any(any(rows.get(name) != row for name, row in body.items()) for rows in params):
        raise ValueError("Expected a single shared Seq-MSE grid per body weight")
    model = onnx.load(source, load_external_data=False)
    target = source.with_name(f"{source.stem}_seqmse_rounded.onnx")
    packed_name = "lm_head_weights"
    descriptors = [(tensor, {row.key: row.value for row in tensor.external_data})
                   for tensor in model.graph.initializer if tensor.external_data]
    selected = [(tensor, entry) for tensor, entry in descriptors if tensor.name in body or tensor.name == packed_name]
    locations = {entry["location"] for _, entry in selected}
    if len(selected) != len(body) + 1 or len(locations) != 1:
        raise ValueError("Expected all CP body and packed head weights in one external file")
    location = locations.pop()
    blob = target.with_suffix(".data")
    shutil.copyfile(source.parent / location, blob)
    changed = 0
    with blob.open("r+b") as stream:
        for tensor, entry in selected:
            shape = tuple(tensor.dims)
            values = np.memmap(source.parent / location, dtype="<f4", mode="r",
                               offset=int(entry["offset"]), shape=shape)
            if tensor.name == packed_name:
                if shape != (STEPS, VOCAB, WIDTH):
                    raise ValueError("Unexpected dynamic CP head layout")
                rounded = np.stack([round_to_grid(value, row, 0) for value, row in zip(values, heads)])
            else:
                # The exported ONNX MatMul matrices are [input, output].
                if values.ndim != 2:
                    raise ValueError(f"Unexpected MatMul layout for {tensor.name}")
                rounded = round_to_grid(values, body[tensor.name], 1)
            changed += int(np.count_nonzero(rounded != values))
            stream.seek(int(entry["offset"]))
            stream.write(np.ascontiguousarray(rounded, dtype="<f4").tobytes())
    if not changed:
        raise ValueError("Seq-MSE materialization did not modify any weight values")
    for tensor, entry in descriptors:
        if entry["location"] == location:
            for item in tensor.external_data:
                if item.key == "location":
                    item.value = blob.name
    atomic_write(target, model.SerializeToString())
    print(f"{target}: {changed:,} scalar weights changed", flush=True)
    return target


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prefixes", "model-dir", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--cp-model", type=Path, required=True, help="Original pinned dynamic FP32 CP")
    cli.add_argument("--seqmse-context-build", type=Path, required=True,
                     help="Directory with the exact encoding overrides sent to QAIRT")
    args = cli.parse_args()
    prefixes = np.load(args.prefixes, allow_pickle=False)
    if prefixes.ndim != 4 or prefixes.shape[1:] != (1, 2, WIDTH) or not np.isfinite(prefixes).all():
        cli.error("Expected finite [N,1,2,1024] Talker prefixes")
    rounded = materialize_seqmse_reference(args.cp_model, args.seqmse_context_build)
    embs = load_embeddings(args.model_dir / "embeddings")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    codes = {}
    for label, model in (("fp32", args.cp_model), ("seqmse_rounded", rounded)):
        predict = cpu_predictor(model, embs["cp_embs"][:STEPS - 1], embs["config"]["code_predictor"], options)
        codes[label] = np.asarray([predict(prefix) for prefix in prefixes])
        del predict
        print(f"{model.stem}: {codes[label].shape}", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.output, **codes)


if __name__ == "__main__":
    main()
