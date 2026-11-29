"""Reduce one Q/K head in a single sum while keeping the wider norms chunked."""

import argparse
from pathlib import Path

import numpy as np
import onnx

from htp_insight.core import atomic_write
from htp_insight.profiles import make_session, output_error
from scripts.fuse_qwen3_tts_cp import init, op
from scripts.validate_qwen_cp_step import remove_unused


def compact(graph):
    producers = {name: node for node in graph.node for name in node.output}
    nodes = []
    axis = "cp_norm_head_axis"
    count = 0
    for node in graph.node:
        if (node.op_type != "Reshape" or not node.name.endswith("/norm_sum")
                or not any(f"/self_attn/{name}_norm/" in node.name for name in ("q", "k"))):
            nodes.append(node)
            continue
        total = producers[node.input[0]]
        partial = producers[total.input[0]]
        view = producers[partial.input[0]]
        if (total.op_type, partial.op_type, view.op_type) != ("ReduceSum", "ReduceSum", "Reshape"):
            raise ValueError(f"Unexpected norm reduction chain at {node.name}")
        if view.input[1] != "cp_norm_split_128":
            raise ValueError(f"Expected 128-element head at {node.name}")
        nodes.append(op("ReduceSum", [view.input[0], axis], node.output[0], keepdims=1))
        count += 1
    if not count or count % 10:
        raise ValueError(f"Expected ten Q/K reductions per Code Predictor step, found {count}")
    graph.initializer.append(init(axis, [-1]))
    del graph.node[:]
    graph.node.extend(remove_unused(graph, nodes))
    return count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--target", type=Path, required=True)
    cli.add_argument("--feeds", type=Path, required=True, help="Named batched inputs for FP32 validation")
    args = cli.parse_args()
    if args.source.resolve() == args.target.resolve() or args.source.resolve().parent != args.target.resolve().parent:
        cli.error("Use a separate ONNX name in the same directory to share external weights")
    model = onnx.load(args.source, load_external_data=False)
    count = compact(model.graph)
    atomic_write(args.target, model.SerializeToString())
    onnx.checker.check_model(str(args.target))
    with np.load(args.feeds, allow_pickle=False) as data:
        tensors = dict(data)
    samples = {len(values) for values in tensors.values()}
    if len(samples) != 1 or not next(iter(samples)):
        raise ValueError("Expected a nonempty aligned set of model feeds")
    before, after = (make_session(path, low_memory=True) for path in (args.source, args.target))
    names = [value.name for value in before.get_outputs()]
    frames = samples.pop()
    for i in range(frames):
        feed = {name: values[i] for name, values in tensors.items()}
        reference = dict(zip(names, before.run(names, feed)))
        candidate = dict(zip(names, after.run(names, feed)))
        if not output_error(reference, candidate, atol=1e-4)["passed"]:
            raise SystemExit(f"Compacted reductions changed FP32 validation output at input {i}")
    print(f"{count} Q/K reductions compacted, FP32 validation passed on {frames} inputs")


if __name__ == "__main__":
    main()
