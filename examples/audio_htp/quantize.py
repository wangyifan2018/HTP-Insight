"""Calibrate W8A16 AIMET ONNX encodings for one fixed-batch audio graph."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx


def write_htp_encodings(model, source, output):
    """Apply Hexagon's fixed U16 activation grids to AIMET's export."""
    outputs = {node.output[0]: node.op_type for node in model.graph.node
               if node.op_type in ("Tanh", "Sigmoid")}
    document = json.loads(source.read_text())
    for row in document["encodings"]:
        if row["output_dtype"] != "uint16":
            continue
        kind = outputs.get(row["name"])
        if kind == "Tanh":
            row.update(y_scale=1 / 32768, y_zero_point=32768)
        elif kind == "Sigmoid":
            row["y_scale"] = 1 / 65536
            row.pop("y_zero_point", None)
    output.write_text(json.dumps(document, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--weight-bits", type=int, choices=(8, 16), default=8)
    parser.add_argument("--fix-existing", action="store_true", help="Reuse model.encodings from the output directory")
    args = parser.parse_args()
    model = onnx.load(args.model)
    if args.fix_existing:
        write_htp_encodings(model, args.output / "model.encodings", args.output / "htp.encodings")
        return
    from aimet_onnx.quantsim import QuantizationSimModel
    types = {value.name: value.type.tensor_type for value in model.graph.input}
    feeds = []
    for line in (args.calibration / "inputs.txt").read_text().splitlines()[:args.limit]:
        tensors = {}
        for entry in line.split():
            name, filename = entry.split(":=", 1)
            dtype = onnx.helper.tensor_dtype_to_np_dtype(types[name].elem_type)
            shape = [d.dim_value for d in types[name].shape.dim]
            values = np.fromfile(args.calibration / Path(filename).name,
                                 dtype="<i4" if np.issubdtype(dtype, np.integer) else "<f4")
            tensors[name] = values.astype(dtype).reshape(shape)
        feeds.append(tensors)
    if not feeds:
        parser.error("Calibration inputs are empty")
    simulation = QuantizationSimModel(model, param_type=f"int{args.weight_bits}", activation_type="int16",
                                      dummy_input=feeds[0], providers=["CPUExecutionProvider"],
                                      session_options_kwargs={"intra_op_num_threads": 1})

    def collect(session, data):
        for feed in data:
            session.run(None, feed)

    simulation.compute_encodings(collect, feeds)
    args.output.mkdir(parents=True, exist_ok=True)
    simulation.export(str(args.output), "model", export_model=False, encoding_version="2.0.0")
    write_htp_encodings(model, args.output / "model.encodings", args.output / "htp.encodings")


if __name__ == "__main__":
    main()
