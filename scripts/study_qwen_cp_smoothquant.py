"""Offline SmoothQuant/AWQ study: does per-input-channel scaling reduce 4-bit weight error?"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper, numpy_helper


def quantize_weight(value, bits=4):
    levels = (1 << (bits - 1)) - 1
    scale = np.max(np.abs(value), axis=1, keepdims=True) / levels
    scale[scale == 0] = 1e-8
    return np.clip(np.round(value / scale), -levels, levels) * scale


def relative_error(x, w, bits=4):
    reference = x @ w
    actual = x @ quantize_weight(w, bits)
    return float(np.linalg.norm(reference - actual) / max(1e-9, np.linalg.norm(reference)))


def scaled_error(x, w, alpha, bits=4):
    act = np.mean(np.abs(x).reshape(-1, x.shape[-1]), axis=0) + 1e-8
    mag = np.mean(np.abs(w), axis=1) + 1e-8
    scale = (act ** alpha) / (mag ** (1.0 - alpha))
    scale = scale / np.mean(scale)
    w_scaled = w * scale[:, None]
    x_scaled = x / scale
    reference = x_scaled @ w_scaled
    actual = x_scaled @ quantize_weight(w_scaled, bits)
    return float(np.linalg.norm(reference - actual) / max(1e-9, np.linalg.norm(reference)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--feeds", type=Path, required=True)
    cli.add_argument("--samples", type=int, default=8)
    args = cli.parse_args()
    model = onnx.load(args.model, load_external_data=True)
    graph = model.graph
    weights = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
    matmuls = [(node.name, node.input[0], node.input[1]) for node in graph.node
               if node.op_type == "MatMul" and len(node.input) == 2 and node.input[1] in weights]
    tapped = sorted({inp for _, inp, _ in matmuls})
    for name in tapped:
        graph.output.append(helper.make_tensor_value_info(name, T.FLOAT, None))
    probe = args.model.with_name(args.model.stem + "-probe.onnx")
    onnx.save(model, probe)
    session = ort.InferenceSession(str(probe), providers=["CPUExecutionProvider"])
    data = np.load(args.feeds)
    count = min(args.samples, len(data[data.files[0]]))
    feeds = [{key: data[key][index] for key in data.files} for index in range(count)]
    collected = {name: [] for name in tapped}
    for feed in feeds:
        outputs = session.run(tapped, feed)
        for name, value in zip(tapped, outputs):
            collected[name].append(value.reshape(-1, value.shape[-1]))
    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    rows = []
    for node, source, weight in matmuls:
        x = np.concatenate(collected[source], axis=0).astype(np.float32)
        w = np.asarray(weights[weight], np.float32)
        base = relative_error(x, w)
        best = min((scaled_error(x, w, a), a) for a in alphas)
        rows.append((node, base, best[0], best[1]))
    probe.unlink()
    print(f"{len(rows)} weighted MatMuls, {count} samples")
    improvement = [row[1] / row[2] for row in rows]
    print("mean relative error: RTN %.4f -> best-scaled %.4f (x%.2f)"
          % (np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows]), np.mean(improvement)))
    for node, base, best, alpha in sorted(rows, key=lambda r: r[1] / r[2])[:8]:
        print(f"  {node.split(chr(47))[-2]:>12s} {base:.4f} -> {best:.4f} (x{base / best:.2f}, alpha={alpha})")


if __name__ == "__main__":
    main()
