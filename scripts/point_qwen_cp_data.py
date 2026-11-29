"""Point an ONNX model's external tensors at another local weight blob."""

import argparse
from pathlib import Path

import onnx

from htp_insight.core import atomic_write


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True, help="Weight blob to reference")
    cli.add_argument("--target", type=Path, required=True)
    args = cli.parse_args()
    model = onnx.load(args.source, load_external_data=False)
    replaced = 0
    for tensor in model.graph.initializer:
        for row in tensor.external_data:
            if row.key == "location" and row.value.endswith(".data") and "embedding" not in row.value:
                row.value = args.data.name
                replaced += 1
    atomic_write(args.target, model.SerializeToString())
    print(f"{args.target}: {replaced} tensors point at {args.data.name}")


if __name__ == "__main__":
    main()
