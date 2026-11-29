"""Rewrite the Code Predictor RMSNorm reductions into two-level chunked sums.

On SM6650 a 1024-element uFxp_16 ReduceSum loses roughly a quarter of the exact
sum, which inflates the RMSNorm scale by about 17% and flips the residual codes.
Splitting the reduction into fixed chunks keeps every partial sum small, so the
accumulator keeps its low bits. The rewrite is algebraically exact in FP32.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from htp_insight.core import atomic_write, encode
from htp_insight.profiles import make_session, output_error
from scripts.fuse_qwen3_tts_cp import OUTPUTS, op
from scripts.validate_qwen_cp_step import mask_feeds, prefix_feeds, read_prefixes

INVERSE = "cp_norm_inverse_width_"


def reduction_widths(nodes):
    """Read each norm's width from the 1/width constant its reduction feeds."""
    consumers = {node.input[0]: node for node in nodes if node.op_type == "Mul" and len(node.input) == 2}
    widths = {}
    for node in nodes:
        if node.op_type != "ReduceSum" or not node.name.endswith("/norm_sum"):
            continue
        consumer = consumers.get(node.output[0])
        constants = [name for name in consumer.input if name.startswith(INVERSE)]
        if len(constants) != 1:
            raise ValueError(f"Cannot resolve the width of {node.name}")
        widths[node.output[0]] = int(constants[0][len(INVERSE):])
    return widths


def initializers(widths, chunks, restore_shapes=None):
    rows = [
        helper.make_tensor("cp_norm_slice_starts", TensorProto.INT64, [1], [0]),
        helper.make_tensor("cp_norm_slice_ends", TensorProto.INT64, [1], [-1]),
        helper.make_tensor("cp_norm_slice_axes", TensorProto.INT64, [1], [0]),
        helper.make_tensor("cp_norm_last_axis", TensorProto.INT64, [1], [1]),
    ]
    for index, shape in enumerate(dict.fromkeys((restore_shapes or {}).values())):
        rows.append(helper.make_tensor(f"cp_norm_restore_{index}", TensorProto.INT64, [len(shape)], list(shape)))
    for width in sorted(widths):
        if width % chunks:
            raise ValueError(f"Cannot split {width} elements into {chunks} chunks")
        rows.extend([
            helper.make_tensor(f"cp_norm_split_{width}", TensorProto.INT64, [3], [-1, chunks, width // chunks]),
            helper.make_tensor(f"cp_norm_rows_{width}", TensorProto.INT64, [1], [2]),
            helper.make_tensor(f"cp_norm_chunks_{width}", TensorProto.INT64, [1], [1]),
        ])
    return rows


def rewrite(nodes, widths, chunks, chunk_widths=None, restore_shapes=None):
    rows, scopes = [], []
    order = list(dict.fromkeys((restore_shapes or {}).values()))
    for node in nodes:
        if node.output[0] not in widths:
            rows.append(node)
            continue
        width, name = widths[node.output[0]], node.output[0]
        scope = node.name[: -len("norm_sum")]
        scopes.append(scope)
        if chunk_widths is not None and width not in chunk_widths:
            # A 128-wide reduction stays exact on device; keep it as one op.
            rows.append(node)
            continue
        shape = (restore_shapes or {}).get(name)
        target = f"cp_norm_restore_{order.index(shape)}" if shape else scope + "norm_target"
        rows.extend([
            *( [] if shape else [
                op("Shape", [node.input[0]], scope + "norm_shape"),
                op("Slice", [scope + "norm_shape", "cp_norm_slice_starts", "cp_norm_slice_ends",
                             "cp_norm_slice_axes"], scope + "norm_lead"),
                op("Concat", [scope + "norm_lead", "cp_norm_last_axis"], scope + "norm_target", axis=0),
            ]),
            op("Reshape", [node.input[0], f"cp_norm_split_{width}"], scope + "norm_view"),
            op("ReduceSum", [scope + "norm_view", f"cp_norm_rows_{width}"], scope + "norm_partial", keepdims=1),
            op("ReduceSum", [scope + "norm_partial", f"cp_norm_chunks_{width}"], scope + "norm_total", keepdims=1),
            op("Reshape", [scope + "norm_total", target], name),
        ])
    if len(scopes) != len(widths):
        raise ValueError("Some RMSNorm reductions were not rewritten")
    if chunk_widths is not None and len(rows) == len(nodes):
        raise ValueError("No RMSNorm reduction was chunked")
    return rows, scopes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--target", type=Path, required=True,
                     help="Rewritten model; keep it beside the pinned external weights")
    cli.add_argument("--work", type=Path, required=True, help="Workspace with holdouts.npy and reference.npz")
    cli.add_argument("--chunks", type=int, default=8)
    cli.add_argument("--atol", type=float, default=1e-4)
    args = cli.parse_args()
    model = onnx.load(args.source, load_external_data=False)
    graph = model.graph
    widths = reduction_widths(graph.node)
    if set(widths.values()) != {128, 1024}:
        raise ValueError("Expected the two known RMSNorm widths")
    rows, scopes = rewrite(graph.node, widths, args.chunks)
    del graph.node[:]
    graph.node.extend(rows)
    graph.initializer.extend(initializers(set(widths.values()), args.chunks))
    if args.target.parent != args.source.parent:
        raise SystemExit("Keep the rewritten model next to the pinned weights")
    atomic_write(args.target, model.SerializeToString())
    onnx.checker.check_model(str(args.target))

    reference = np.load(args.work / "reference.npz", allow_pickle=False)
    holdouts = read_prefixes(args.work / "holdouts.npy")
    masks = mask_feeds(np.load(args.work / "attention-mask.npy", allow_pickle=False))
    split = bool(json.loads((args.work / "fp32.json").read_bytes()).get("split_prefix_input"))
    session = make_session(args.target, low_memory=True)
    checks, equal = [], 0
    for index, prefix in enumerate(holdouts):
        actual = session.run(OUTPUTS, {**prefix_feeds(prefix, split), **masks})
        expected = [reference[name][index] for name in OUTPUTS]
        check = output_error(dict(zip(OUTPUTS, expected)), dict(zip(OUTPUTS, actual)), atol=args.atol)
        check["equal_codes"] = int(expected[0] == actual[0])
        equal += check["equal_codes"]
        checks.append(check)
    report = {
        "source_sha256": json.loads((args.work / "fp32.json").read_bytes())["source_sha256"],
        "model": str(args.target), "norm_scopes": scopes, "split_prefix_input": split,
        "chunks": args.chunks, "calibration_count": 27, "validation": checks,
        "rewrite": f"two-level ReduceSum over {args.chunks} chunks, algebraically equal in FP32",
        "calibration_origin": str(args.work / "calibration.npy"), "holdout_origin": str(args.work / "holdouts.npy"),
    }
    args.work.mkdir(parents=True, exist_ok=True)
    atomic_write(args.work / "fp32.json", encode(report))
    print(f"{args.target}: {equal}/{len(checks)} FP32 codes match, atol {args.atol}, {len(scopes)} norms")
    if equal != len(checks):
        raise SystemExit("Chunked reduction changed the FP32 greedy codes")


if __name__ == "__main__":
    main()
