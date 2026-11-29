"""Build an A16 Add probe for only the first KV bridge of a matched CP graph."""

import argparse
from pathlib import Path

import onnx

from htp_insight.core import atomic_write
from scripts.audit_qwen_cp_encodings import read_encodings, write_encodings
from scripts.match_qwen_cp_frame_encodings import bridge_nodes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("source", "target", "encodings", "target-encodings"):
        cli.add_argument(f"--{argument}", type=Path, required=True)
    args = cli.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if source == target or source.parent != target.parent:
        cli.error("Use a sibling ONNX target to share external weights")

    model = onnx.load(source, load_external_data=False)
    graph = model.graph
    rows = {row["name"]: row for row in read_encodings(args.encodings)}
    bridges = {f"decode1/bridge_{part}" for part in ("keys", "values")}
    updated = []
    for node in graph.node:
        if node.name not in bridges:
            updated.append(node)
            continue
        if node.op_type != "Clip" or list(node.output) != [node.name] or node.name not in rows:
            cli.error(f"Expected a Clip bridge with an encoding at {node.name}")
        updated.extend(bridge_nodes(graph, rows, node.input[0], node.name, rows[node.name], "add"))
        bridges.remove(node.name)
    if bridges:
        cli.error("Expected both first-boundary Clip bridges in the source graph")
    del graph.node[:]
    graph.node.extend(updated)
    atomic_write(target, model.SerializeToString())
    onnx.checker.check_model(str(target))
    write_encodings(args.encodings, list(rows.values()), args.target_encodings)


if __name__ == "__main__":
    main()
