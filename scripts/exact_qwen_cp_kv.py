"""Build the SM6650 W8A16 CP bridge with the split runner's uint16 lookup."""

import argparse
from pathlib import Path

import numpy as np
import onnx

from htp_insight.core import atomic_write, encode
from scripts.audit_qwen_cp_encodings import read_encodings, write_encodings
from scripts.fuse_qwen3_tts_cp import cache_shape, init, op

BIAS_CODES = {
    "decode1/bridge_keys": 1,
    "decode1/bridge_values": 32768,
    "decode3/bridge_keys": 1,
}


def grid(row):
    scale = np.float32(row["y_scale"])
    zero = int(row.get("y_zero_point", 0))
    if row["output_dtype"] != "uint16" or not np.isfinite(scale) or scale <= 0 or not 0 <= zero <= 65535:
        raise ValueError(f"Expected a uint16 scale and zero point for {row['name']}")
    return scale, zero


def lookup(source_scale, source_zero, target_scale, target_zero):
    codes = np.arange(65536, dtype=np.float32)
    source = (codes - source_zero) * source_scale
    target = source / target_scale + target_zero
    # The native runner rounds positive half-integers up and saturates to uint16.
    return np.clip(np.floor(target.astype(np.float64) + 0.5), 0, 65535).astype(np.uint16)


def rewrite(graph, rows):
    nodes = []
    plan = []
    for node in graph.node:
        if node.name not in BIAS_CODES:
            nodes.append(node)
            continue
        target = node.name
        if node.op_type != "Clip" or list(node.output) != [target]:
            raise ValueError(f"Expected a Clip bridge at {target}")
        source = node.input[0]
        source_scale, source_zero = grid(rows[source])
        target_scale, target_zero = grid(rows[target])
        lut = lookup(source_scale, source_zero, target_scale, target_zero)
        stage, state = target.split("/")
        shape = cache_shape(int(stage.removeprefix("decode")) + 1)
        prefix = f"htp_exact_kv_{stage}_{state.removeprefix('bridge_')}"
        names = {key: f"{prefix}_{key}" for key in ("shape", "flatten", "flat", "inverse", "scaled", "bias",
                                                    "affine", "index", "table", "selected")}
        inverse = np.float32(1.0) / source_scale
        bias = np.float32(source_zero + 0.125)
        graph.initializer.extend([
            init(names["shape"], shape), init(names["flatten"], [1, 1, int(np.prod(shape[:-1])), shape[-1]]),
            init(names["inverse"], inverse, np.float32), init(names["bias"], bias, np.float32),
            init(names["table"], (lut.astype(np.float32) - target_zero) * target_scale, np.float32),
        ])
        for key, scale, zero in (
            ("flat", source_scale, source_zero), ("inverse", inverse / 32768, 0), ("scaled", 1, source_zero),
            ("bias", source_zero / BIAS_CODES[target], 0), ("affine", 1, 0),
            ("table", target_scale, target_zero), ("selected", target_scale, target_zero),
        ):
            name = names[key]
            rows[name] = {"name": name, "output_dtype": "uint16", "y_scale": float(np.float32(scale)),
                          "y_zero_point": zero}
        nodes.extend([
            op("Reshape", [source, names["flatten"]], names["flat"]),
            op("Mul", [names["flat"], names["inverse"]], names["scaled"]),
            op("Add", [names["scaled"], names["bias"]], names["affine"]),
            op("Cast", [names["affine"]], names["index"], to=onnx.TensorProto.INT32),
            op("Gather", [names["table"], names["index"]], names["selected"], axis=0),
            op("Reshape", [names["selected"], names["shape"]], target),
        ])
        plan.append({"boundary": target, "cast": names["index"], "affine": names["affine"],
                     "shape": shape, "source": rows[source], "target": rows[target]})
    if not {"decode1/bridge_keys", "decode1/bridge_values"} <= {step["boundary"] for step in plan}:
        raise ValueError("Expected both first-boundary Clip bridges")
    del graph.node[:]
    graph.node.extend(nodes)
    return plan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "encodings", "target-encodings", "plan"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if source == target or source.parent != target.parent:
        cli.error("Use a sibling ONNX target to share external weights")
    model = onnx.load(source, load_external_data=False)
    rows = {row["name"]: row for row in read_encodings(args.encodings)}
    plan = rewrite(model.graph, rows)
    atomic_write(target, model.SerializeToString())
    onnx.checker.check_model(str(target))
    write_encodings(args.encodings, list(rows.values()), args.target_encodings)
    atomic_write(args.plan, encode({"bridges": plan}))


if __name__ == "__main__":
    main()
