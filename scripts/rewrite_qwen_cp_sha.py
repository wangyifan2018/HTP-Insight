"""Rewrite the Qwen3-TTS CP attention core as split heads with shared KV."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper

from htp_insight.profiles import make_session, output_error
from scripts.fuse_qwen3_tts_cp import init, op, save_graph
from scripts.validate_qwen_cp_step import remove_unused

QUERY_HEADS = 16
KV_HEADS = 8


def split_heads(nodes, source, stem, count):
    heads = [f"{stem}/{head}" for head in range(count)]
    nodes.append(helper.make_node("Split", [source], heads, axis=1, name=stem))
    return heads


def grouped_attention(graph, node, queries, key, value, scores, mask, softmax, probabilities, stem):
    tokens = 2 if mask.op_type == "Add" else 1
    head_width = 128
    group_size = QUERY_HEADS // KV_HEADS
    grouped_shape = stem + "/grouped_shape"
    output_shape = stem + "/output_shape"
    graph.initializer.extend([
        init(grouped_shape, [1, KV_HEADS, group_size * tokens, head_width]),
        init(output_shape, [1, QUERY_HEADS, tokens, head_width]),
    ])
    grouped_query = stem + "/grouped_query"
    grouped_context = stem + "/grouped_context"
    rows = [
        op("Reshape", [queries, grouped_shape], grouped_query),
        op("MatMul", [grouped_query, key], scores.output[0]),
    ]
    if mask.op_type == "Add":
        grouped_mask = stem + "/grouped_mask"
        rows.append(op("Concat", [mask.input[1]] * group_size, grouped_mask, axis=2))
        rows.append(op("Add", [scores.output[0], grouped_mask], mask.output[0]))
    else:
        rows.append(mask)
    rows.extend([
        softmax,
        probabilities,
        op("MatMul", [probabilities.output[0], value], grouped_context),
        op("Reshape", [grouped_context, output_shape], node.output[0]),
    ])
    return rows


def rewrite(graph, layout="sha", *, decode_only=False):
    producers = {name: node for node in graph.node for name in node.output}

    def producer(name, operator):
        node = producers[name]
        if node.op_type != operator:
            raise ValueError(f"Expected {operator} at {name}, found {node.op_type}")
        return node

    def unrepeated(tensor):
        repeat = producer(producer(tensor, "Reshape").input[0], "Concat")
        if len(repeat.input) != QUERY_HEADS // KV_HEADS or len(set(repeat.input)) != 1:
            raise ValueError(f"Unexpected KV repeat at {repeat.name}")
        return producer(repeat.input[0], "Unsqueeze").input[0]

    replacements = {}
    sites = 0
    # Work from the value MatMul back through Softmax to QK. The mask is kept
    # for prefill and is an Identity in the unpadded single-token path.
    for node in graph.node:
        if node.op_type != "MatMul" or not node.name.endswith("/self_attn/MatMul_1"):
            continue
        if decode_only and node.name.startswith("prefill/"):
            continue
        sites += 1
        probabilities = producer(node.input[0], "Identity")
        softmax = producer(probabilities.input[0], "Softmax")
        mask = producers[softmax.input[0]]
        if mask.op_type not in ("Add", "Identity"):
            raise ValueError(f"Unexpected additive mask at {mask.name}")
        scores = producer(mask.input[0], "MatMul")
        key_scale = producer(scores.input[1], "Mul")
        old_transpose = producer(key_scale.input[0], "Transpose")
        key = unrepeated(old_transpose.input[0])
        value = unrepeated(node.input[1])

        stem = node.name.removesuffix("MatMul_1") + "sha"
        perm = next(attr.ints for attr in old_transpose.attribute if attr.name == "perm")
        if layout == "grouped":
            # Put the queries sharing a KV head on the row axis so the batched
            # MatMul has equal batch dimensions and no head broadcasting.
            rows = [
                op("Transpose", [key], old_transpose.output[0], perm=list(perm)),
                key_scale,
                *grouped_attention(graph, node, scores.input[0], key_scale.output[0], value,
                                   scores, mask, softmax, probabilities, stem),
            ]
            # These tensors retain their names for quantization overrides.
            for old in (old_transpose, key_scale, scores, mask, softmax, probabilities):
                replacements[old.name] = []
            replacements[node.name] = rows
            continue
        rows = [op("Transpose", [key], stem + "/key_transposed", perm=list(perm)),
                op("Mul", [stem + "/key_transposed", key_scale.input[1]], stem + "/key_scaled")]
        queries = split_heads(rows, scores.input[0], stem + "/q", QUERY_HEADS)
        keys = split_heads(rows, stem + "/key_scaled", stem + "/k", KV_HEADS)
        values = split_heads(rows, value, stem + "/v", KV_HEADS)
        outputs = []
        for index, query in enumerate(queries):
            kv = index // (QUERY_HEADS // KV_HEADS)
            scope = f"{stem}/head_{index:02d}"
            score = scope + "/score"
            rows.append(op("MatMul", [query, keys[kv]], score))
            if mask.op_type == "Add":
                rows.append(op("Add", [score, mask.input[1]], scope + "/masked"))
                score = scope + "/masked"
            probability = scope + "/probability"
            rows.append(op("Softmax", [score], probability, axis=-1))
            outputs.append(scope + "/context")
            rows.append(op("MatMul", [probability, values[kv]], outputs[-1]))
        rows.append(op("Concat", outputs, node.output[0], axis=1))
        replacements[node.name] = rows

    if not sites or sites % 5:
        raise ValueError(f"Expected five CP attention sites per step, found {sites}")
    nodes = [replacement for node in graph.node for replacement in replacements.get(node.name, [node])]
    del graph.node[:]
    graph.node.extend(remove_unused(graph, nodes))
    return sites


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--feeds", type=Path, required=True, help="Named batched inputs for FP32 equivalence")
    parser.add_argument("--layout", choices=("sha", "grouped"), default="sha")
    parser.add_argument("--decode-only", action="store_true", help="Keep the two-token CP prefill attention layout")
    args = parser.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if source.parent != target.parent or source == target:
        parser.error("Use distinct ONNX names in the same directory to share external weights")
    model = onnx.load(source, load_external_data=False)
    sites = rewrite(model.graph, args.layout, decode_only=args.decode_only)
    save_graph(model.graph, target)
    baseline, candidate = (make_session(path, low_memory=True) for path in (source, target))
    names = [item.name for item in baseline.get_outputs()]
    maxima = dict.fromkeys(names, 0.0)
    with np.load(args.feeds, allow_pickle=False) as data:
        tensors = dict(data)
    count = len(next(iter(tensors.values())))
    if count == 0 or any(len(values) != count for values in tensors.values()):
        raise ValueError("Expected a nonempty aligned set of model feeds")
    for index in range(count):
        feed = {name: values[index] for name, values in tensors.items()}
        before = dict(zip(names, baseline.run(names, feed)))
        after = dict(zip(names, candidate.run(names, feed)))
        if not output_error(before, after, atol=1e-4)["passed"]:
            raise SystemExit(f"SHA changed the FP32 outputs for input {index}")
        for name in names:
            maxima[name] = max(maxima[name], float(np.max(np.abs(before[name] - after[name]))))
    print(f"{target}: {sites} {args.layout} attention sites, {count}/{count} FP32 cases passed. Max abs errors: {maxima}")


if __name__ == "__main__":
    main()
