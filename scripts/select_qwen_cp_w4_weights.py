"""Use W4 for selected attention projections and keep the original A16 and W8 grids."""

import argparse
import json
from pathlib import Path

import onnx

from htp_insight.core import atomic_write, encode

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def mixed_encodings(graph, w8, w4, projections):
    quantized_names = {row["name"] for row in w4["param_encodings"]}
    selected = set()
    unselected = set()
    for node in graph.node:
        if node.op_type != "MatMul" or len(node.input) != 2 or node.input[1] not in quantized_names:
            continue
        role = node.name.partition("/self_attn/")[2].partition("/")[0]
        (selected if role in projections else unselected).add(node.input[1])
    if selected & unselected:
        raise ValueError("Selected and unselected projections share weight tensors")
    if not selected:
        raise ValueError("No matching static attention projection weights")

    inputs = {row["name"]: row for row in w8["encodings"]}
    params = []
    for row in w4["param_encodings"]:
        name = row["name"]
        baseline = inputs[name]
        scale = baseline["y_scale"]
        if (row["bw"] != 4 or row["enc_type"] != "PER_CHANNEL" or not row["is_sym"]
                or baseline["output_dtype"] != "int8" or "y_zero_point" in baseline
                or not isinstance(scale, list) or len(scale) != len(row["scale"])):
            raise ValueError(f"Expected matching signed per-channel weights for {name}")
        params.append(row if name in selected else {**row, "bw": 8, "scale": scale,
                                                     "offset": [-128.0] * len(scale)})
    return {**w4, "param_encodings": params}, sorted(selected)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "w8-encodings", "w4-encodings", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--projections", nargs="+", choices=PROJECTIONS, default=PROJECTIONS)
    args = cli.parse_args()
    w8 = json.loads(args.w8_encodings.read_bytes())
    w4 = json.loads(args.w4_encodings.read_bytes())
    if w8.get("version") != "2.0.0" or w4.get("version") != "1.0.0":
        cli.error("Expected W8 2.0.0 encodings and native W4 1.0.0 encodings")
    graph = onnx.load(args.model, load_external_data=False).graph
    output, selected = mixed_encodings(graph, w8, w4, set(args.projections))
    atomic_write(args.output, encode(output))
    print(f"{args.output}: {len(selected)} W4 weights and {len(output['param_encodings']) - len(selected)} W8 weights")


if __name__ == "__main__":
    main()
