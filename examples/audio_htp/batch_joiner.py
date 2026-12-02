"""Build a fixed-batch joiner ONNX and matching calibration records."""
import argparse
from pathlib import Path

import numpy as np
import onnx


def set_batch(model, batch):
    for value in [*model.graph.input, *model.graph.output]:
        dimensions = value.type.tensor_type.shape.dim
        if not dimensions:
            raise ValueError(f"Expected a batched tensor: {value.name}")
        first = dimensions[0]
        if first.dim_param not in ("", "N") and first.dim_value not in (0, 1):
            raise ValueError(f"Unexpected batch dimension for {value.name}: {first.dim_value}")
        first.Clear()
        first.dim_value = batch


def read_records(directory, model):
    types = {value.name: value.type.tensor_type for value in model.graph.input}
    records = []
    for line in (directory / "inputs.txt").read_text().splitlines():
        if not line.strip():
            continue
        record = {}
        for entry in line.split():
            name, filename = entry.split(":=", 1)
            if name not in types:
                raise ValueError(f"Unexpected calibration input: {name}")
            shape = [1] + [dim.dim_value for dim in types[name].shape.dim[1:]]
            values = np.fromfile(directory / Path(filename).name, dtype="<f4")
            if values.size != int(np.prod(shape)):
                raise ValueError(f"Unexpected record size for {filename}: {values.size}")
            record[name] = values.reshape(shape)
        records.append(record)
    if not records:
        raise ValueError("Calibration records are empty")
    return records


def write_groups(records, target, batch):
    target.mkdir(parents=True, exist_ok=True)
    groups = (len(records) + batch - 1) // batch
    # Interleave records so every batch spans the whole recording.
    lines = []
    for group in range(groups):
        indices = [group + index * groups for index in range(batch)]
        indices = [index for index in indices if index < len(records)]
        indices += [indices[-1]] * (batch - len(indices))
        entries = []
        for name in records[0]:
            data = np.concatenate([records[index][name] for index in indices], axis=0)
            filename = f"{group:03d}-{name}.raw"
            np.ascontiguousarray(data, dtype="<f4").tofile(target / filename)
            entries.append(f"{name}:=calibration/{filename}")
        lines.append(" ".join(entries))
    (target / "inputs.txt").write_text("\n".join(lines) + "\n")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original batch-one joiner ONNX")
    parser.add_argument("calibration", type=Path, help="Directory with single-record inputs.txt and raw tensors")
    parser.add_argument("output", type=Path, help="Directory for batched model and calibration")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if args.batch < 2:
        parser.error("Expected --batch >= 2")
    model = onnx.load(args.source)
    records = read_records(args.calibration, model)
    set_batch(model, args.batch)
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model)
    args.output.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output / "model.onnx")
    groups = write_groups(records, args.output / "calibration", args.batch)
    print(f"batch {args.batch}: {len(records)} records -> {groups} calibration groups")


if __name__ == "__main__":
    main()
