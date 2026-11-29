"""Replace the first fused KV bridge with recorded split and fused device inputs."""

import argparse
from pathlib import Path

import numpy as np
import onnx

from htp_insight.core import atomic_write
from scripts.audit_qwen_cp_encodings import read_encodings, write_encodings
from scripts.validate_qwen_cp_step import remove_unused, external_mask_names


def prepare_replay(source, target, encodings, output):
    model = onnx.load(source, load_external_data=False)
    graph = model.graph
    bridges = {f"decode1/bridge_{kind}": f"replay_kv_{kind}" for kind in ("keys", "values")}
    taps = {value.name: value for value in graph.output if value.name in bridges}
    if taps.keys() != bridges.keys():
        raise ValueError("Expected first KV bridge tensors as diagnostic graph outputs")

    shapes = {}
    for old, new in bridges.items():
        value = graph.input.add()
        value.CopyFrom(taps[old])
        value.name = new
        shapes[new] = tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
    outputs = [value for value in graph.output if value.name not in bridges]
    del graph.output[:]
    graph.output.extend(outputs)
    nodes = []
    for node in graph.node:
        if any(name in bridges for name in node.output):
            continue
        for index, name in enumerate(node.input):
            node.input[index] = bridges.get(name, name)
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(remove_unused(graph, nodes))
    atomic_write(target, model.SerializeToString())
    onnx.checker.check_model(str(target))

    rows = read_encodings(encodings)
    by_name = {row["name"]: row for row in rows}
    replay_rows = [row for row in rows if row["name"] not in bridges]
    replay_rows.extend({**by_name[old], "name": new} for old, new in bridges.items())
    write_encodings(encodings, replay_rows, output / "replay.encodings")
    return shapes


def replay_feeds(prefixes_path, masks_path, buffers, shapes, output):
    prefixes = np.load(prefixes_path, allow_pickle=False)
    masks = np.load(masks_path, allow_pickle=False)
    cases = len(prefixes)
    feeds = {f"prefix_token_{i}": np.concatenate([prefixes[:, :, i:i + 1, :]] * 2) for i in range(2)}
    feeds.update({name: np.repeat(mask[None], 2 * cases, axis=0)
                  for name, mask in zip(external_mask_names(True), masks, strict=True)})
    for kind in ("keys", "values"):
        name = f"replay_kv_{kind}"
        split = [buffers / f"lookup_a-case{i}-stage1-input-past_{kind}.f32" for i in range(cases)]
        fused = [buffers / f"fused-case{i}-stage0-output-decode1_bridge_{kind}.f32" for i in range(cases)]
        feeds[name] = np.stack([np.fromfile(path, dtype="<f4").reshape(shapes[name]) for path in split + fused])
    np.savez(output / "replay-inputs.npz", **feeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("source", "target", "encodings", "prefixes", "masks", "buffers", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if source == target or source.parent != target.parent:
        parser.error("Use a sibling ONNX target to share external weights")
    args.output.mkdir(parents=True, exist_ok=True)
    shapes = prepare_replay(source, target, args.encodings, args.output)
    replay_feeds(args.prefixes, args.masks, args.buffers, shapes, args.output)


if __name__ == "__main__":
    main()
