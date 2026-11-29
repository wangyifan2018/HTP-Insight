"""Merge the Code Predictor gate and up projections into one weight stream.

Each MLP step currently fetches two 3072x1024 weight tensors. Merging them into a
single 6144x1024 tensor keeps the arithmetic identical but gives the DMA engine
one contiguous stream per FFN, which is the region Optrace shows spending most of
its cycles waiting on weights_to_vtcm.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper

from htp_insight.core import atomic_write, encode
from htp_insight.profiles import make_session, output_error

MLP = re.compile(r"^(?P<scope>.+/mlp/(?:Token[01]/)?)(?P<kind>gate|up)_proj/MatMul$")
OUTPUTS = ["codes", "frame_logits", "final_keys", "final_values"]
WIDTH, INTERMEDIATE = 1024, 3072


def external_array(tensor, root):
    entry = {item.key: item.value for item in tensor.external_data}
    if not entry:
        raise ValueError(f"{tensor.name} is not stored externally")
    return np.memmap(root / entry["location"], dtype="<f4", mode="r", offset=int(entry["offset"]),
                     shape=tuple(int(dim) for dim in tensor.dims))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--target", type=Path, required=True)
    cli.add_argument("--feeds", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--atol", type=float, default=1e-4)
    args = cli.parse_args()
    model = onnx.load(args.source, load_external_data=False)
    graph = model.graph
    root = args.source.parent
    weights = {tensor.name: tensor for tensor in graph.initializer}
    scopes, order = {}, []
    for node in graph.node:
        match = MLP.match(node.name)
        if match:
            scope = match.group("scope")
            if scope not in scopes:
                scopes[scope] = {}
                order.append(scope)
            scopes[scope][match.group("kind")] = node
    if not order or any(sorted(pair) != ["gate", "up"] for pair in scopes.values()):
        raise SystemExit("Every MLP scope needs exactly one gate and one up projection")

    graph.initializer.extend([
        helper.make_tensor("cp_merge_start_gate", T.INT64, [1], [0]),
        helper.make_tensor("cp_merge_end_gate", T.INT64, [1], [INTERMEDIATE]),
        helper.make_tensor("cp_merge_start_up", T.INT64, [1], [INTERMEDIATE]),
        helper.make_tensor("cp_merge_end_up", T.INT64, [1], [2 * INTERMEDIATE]),
        helper.make_tensor("cp_merge_axis", T.INT64, [1], [-1]),
    ])
    blob, cache, merged_names = bytearray(), {}, []
    per_scope = {}
    for scope in order:
        pair = scopes[scope]
        gate, up = pair["gate"], pair["up"]
        key = (gate.input[1], up.input[1])
        if key not in cache:
            gate_data = external_array(weights[key[0]], root)
            up_data = external_array(weights[key[1]], root)
            if list(gate_data.shape) != [WIDTH, INTERMEDIATE] or list(up_data.shape) != [WIDTH, INTERMEDIATE]:
                raise ValueError(f"Unexpected projection shapes {gate_data.shape} {up_data.shape}")
            offset = (len(blob) + 63) // 64 * 64
            blob.extend(b"\0" * (offset - len(blob)))
            blob.extend(np.concatenate([gate_data, up_data], axis=1).astype(np.float32).tobytes())
            name = f"cp_merged_gate_up_{len(cache)}"
            tensor = onnx.TensorProto()
            tensor.name = name
            tensor.data_type = T.FLOAT
            tensor.dims.extend([WIDTH, 2 * INTERMEDIATE])
            tensor.data_location = T.EXTERNAL
            for k, v in (("location", "cp_merged_mlp.data"), ("offset", offset),
                         ("length", 2 * INTERMEDIATE * WIDTH * 4)):
                tensor.external_data.add(key=k, value=str(v))
            graph.initializer.append(tensor)
            cache[key] = name
            merged_names.append(name)
        name = cache[key]
        out = f"{scope}merged_proj"
        per_scope[scope] = [
            helper.make_node("MatMul", [gate.input[0], name], [out + "_out"], name=out),
            helper.make_node("Slice", [out + "_out", "cp_merge_start_gate", "cp_merge_end_gate",
                                       "cp_merge_axis"], [gate.output[0]], name=out + "_gate"),
            helper.make_node("Slice", [out + "_out", "cp_merge_start_up", "cp_merge_end_up",
                                       "cp_merge_axis"], [up.output[0]], name=out + "_up"),
        ]
    members = {node.name: scope for scope, pair in scopes.items() for node in pair.values()}
    rebuilt, done = [], set()
    for node in graph.node:
        scope = members.get(node.name)
        if scope is None:
            rebuilt.append(node)
            continue
        if scope in done:
            continue
        done.add(scope)
        rebuilt.extend(per_scope[scope])
    del graph.node[:]
    graph.node.extend(rebuilt)
    atomic_write(args.target.with_name("cp_merged_mlp.data"), bytes(blob))
    atomic_write(args.target, model.SerializeToString())
    onnx.checker.check_model(str(args.target))

    data = np.load(args.feeds, allow_pickle=False)
    feeds = [{name: data[name][index] for name in data.files} for index in range(len(data[data.files[0]]))]
    reference = np.load(args.reference, allow_pickle=False)
    session = make_session(args.target, low_memory=True)
    checks, equal = [], 0
    for index, feed in enumerate(feeds):
        actual = session.run(OUTPUTS, feed)
        expected = [np.asarray(reference[name][index]).reshape(np.asarray(value).shape)
                    for name, value in zip(OUTPUTS, actual)]
        check = output_error(dict(zip(OUTPUTS, expected)), dict(zip(OUTPUTS, actual)), atol=args.atol)
        check["equal_codes"] = int(np.array_equal(expected[0].reshape(-1), actual[0].reshape(-1)))
        equal += check["equal_codes"]
        checks.append(check)
    report = {"source": str(args.source), "target": str(args.target), "mlp_scopes": len(scopes),
              "merged_weights": merged_names, "cases": len(checks), "equal_codes": equal}
    if args.report:
        atomic_write(args.report, encode({**report, "checks": checks}))
    print(f"{args.target}: {equal}/{len(checks)} FP32 code sequences match, {len(scopes)} MLP scopes merged")
    if equal != len(checks):
        raise SystemExit("Merged projection changed the FP32 codes")


if __name__ == "__main__":
    main()
