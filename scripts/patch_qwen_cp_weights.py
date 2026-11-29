"""Write AdaRound-rounded weights back into a copy of the pinned Code Predictor."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx

from htp_insight.core import atomic_write


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--target", type=Path, required=True)
    args = cli.parse_args()
    model = onnx.load(args.source, load_external_data=False)
    data = np.load(args.weights, allow_pickle=False)
    locations = {}
    for tensor in model.graph.initializer:
        entry = {item.key: item.value for item in tensor.external_data}
        if not entry:
            continue
        locations.setdefault(entry["location"], []).append(tensor)
    if not locations:
        raise SystemExit("No external weight tensors found")
    location, tensors = max(locations.items(), key=lambda item: len(item[1]))
    blob = args.target.with_name(args.target.stem + ".data")
    shutil.copyfile(args.source.parent / location, blob)
    replaced = 0
    with blob.open("r+b") as stream:
        for tensor in tensors:
            if tensor.name not in data.files:
                continue
            value = np.asarray(data[tensor.name], np.float32)
            if list(value.shape) != list(tensor.dims) or value.nbytes != int(
                    {item.key: item.value for item in tensor.external_data}["length"]):
                raise ValueError(f"Shape or size mismatch for {tensor.name}")
            entry = {item.key: item.value for item in tensor.external_data}
            stream.seek(int(entry["offset"]))
            stream.write(value.tobytes())
            replaced += 1
    for tensor in tensors:
        for item in tensor.external_data:
            if item.key == "location":
                item.value = blob.name
    atomic_write(args.target, model.SerializeToString())
    mapped = {tensor.name for tensor in tensors}
    unused = [name for name in data.files if name not in mapped]
    print(f"{args.target}: {replaced} tensors rewritten from {location}, {len(unused)} dumped tensors not in this file")
    if not replaced:
        raise SystemExit("No rounded tensor mapped to the pinned weights")


if __name__ == "__main__":
    main()
