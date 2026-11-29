"""Blend AdaRound 4-bit weights with int8 originals to probe mixed precision."""

import argparse
import re
from pathlib import Path

import numpy as np
import onnx


def quantize_int8(value):
    scale = np.max(np.abs(value), axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1e-8
    return (np.clip(np.round(value / scale), -127, 127) * scale).astype(np.float32)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True, help="Original Code Predictor ONNX")
    cli.add_argument("--adar", type=Path, required=True, help="AdaRound 4-bit weights NPZ")
    cli.add_argument("--w8-pattern", required=True, help="Regex on tensor names kept at int8")
    cli.add_argument("--target", type=Path, required=True, help="Mixed weights NPZ")
    args = cli.parse_args()
    model = onnx.load(args.source, load_external_data=False)
    blob = {}
    for tensor in model.graph.initializer:
        entry = {row.key: row.value for row in tensor.external_data}
        if not entry or len(tensor.dims) != 2:
            continue
        blob[tensor.name] = np.memmap(args.source.parent / entry["location"], dtype="<f4", mode="r",
                                      offset=int(entry["offset"]), shape=tuple(int(d) for d in tensor.dims))
    adar = np.load(args.adar)
    pattern = re.compile(args.w8_pattern)
    owner = {node.input[1]: node.name for node in model.graph.node
             if node.op_type == "MatMul" and len(node.input) == 2}
    mixed, kept8, kept4 = {}, 0, 0
    for name, value in blob.items():
        if pattern.search(owner.get(name, name)):
            mixed[name] = quantize_int8(np.asarray(value))
            kept8 += 1
        elif name in adar.files:
            mixed[name] = np.asarray(adar[name], np.float32)
            kept4 += 1
        else:
            mixed[name] = np.asarray(value, np.float32)
    np.savez(args.target, **mixed)
    print(f"{args.target}: {kept4} AdaRound 4-bit, {kept8} int8, {len(mixed)} total")


if __name__ == "__main__":
    main()
