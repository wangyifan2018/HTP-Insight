"""Carry the resident single-step CP encodings into a statically unrolled frame."""

import argparse
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from htp_insight.core import atomic_write, encode
from scripts.audit_qwen_cp_encodings import read_encodings, write_encodings
from scripts.fuse_qwen3_tts_cp import STEPS, init, op
from scripts.validate_qwen_cp_step import remove_unused


def encoding_row(rows, source, target):
    rows[target] = {**rows[source], "name": target}


def same_grid(first, second):
    return (first["output_dtype"] == second["output_dtype"]
            and first.get("y_zero_point") == second.get("y_zero_point")
            and np.float32(first["y_scale"]) == np.float32(second["y_scale"]))


def bridge_nodes(graph, rows, source, target, encoding, method):
    if encoding["output_dtype"] != "uint16" or isinstance(encoding["y_scale"], list):
        raise ValueError(f"Expected a scalar W8A16 boundary for {target}")
    scale = np.float32(encoding["y_scale"])
    zero = np.uint16(encoding.get("y_zero_point", 0))
    rows[target] = {**encoding, "name": target}
    if method == "add":
        bias = target + "_probe_bias"
        value = np.float32(scale * 0.001)
        graph.initializer.append(init(bias, value.reshape(1, 1, 1, 1, 1), np.float32))
        rows[bias] = {"name": bias, "output_dtype": "uint16", "y_scale": float(value) / 16384,
                      "y_zero_point": 32768}
        return [op("Add", [source, bias], target)]
    if method == "clip":
        low, high = target + "/min", target + "/max"
        graph.initializer.extend([init(low, -int(zero) * scale, np.float32),
                                  init(high, (65535 - int(zero)) * scale, np.float32)])
        return [op("Clip", [source, low, high], target)]
    scale_name, zero_name, quantized = (target + suffix for suffix in ("/scale", "/zero", "/uint16"))
    graph.initializer.extend([init(scale_name, scale, np.float32), init(zero_name, zero, np.uint16)])
    return [op("QuantizeLinear", [source, scale_name, zero_name], quantized),
            op("DequantizeLinear", [quantized, scale_name, zero_name], target)]


def bind_attention_layout(node, rows):
    target = node.output[0]
    if target.endswith(("/sha/grouped_query", "/sha/grouped_mask")):
        encoding_row(rows, node.input[0], target)
    elif target.endswith("/self_attn/MatMul_1_output_0") and node.input[0].endswith("/sha/grouped_context"):
        encoding_row(rows, target, node.input[0])
    elif node.op_type == "Split" and node.name.endswith(("/sha/q", "/sha/k", "/sha/v")):
        for head in node.output:
            encoding_row(rows, node.input[0], head)
    elif "/sha/" in target:
        scope, branch = target.rsplit("/sha/", 1)
        alias = {
            "key_transposed": "Transpose_3_output_0", "key_scaled": "Mul_9_output_0",
            "score": "MatMul_output_0", "masked": "Add_2_output_0",
            "probability": "Softmax_output_0", "context": "MatMul_1_output_0",
        }.get(branch.rsplit("/", 1)[-1])
        if alias:
            encoding_row(rows, f"{scope}/{alias}", target)


def prepare_attention_value(graph, node, rows):
    if node.name.endswith("/sha/grouped_context"):
        index = 1
    elif node.op_type == "Split" and node.name.endswith("/sha/v"):
        index = 0
    else:
        return []
    scope = node.name.split("/sha/", 1)[0]
    source = node.input[index]
    encoding = rows[f"{scope}/Reshape_6_output_0"]
    if same_grid(rows[source], encoding):
        return []
    # The repeated V tensor in the single-step DLC had its own MatMul grid.
    # Keep that grid on the attention edge and the original grid on the cache.
    target = scope + "/sha/value_matmul_grid"
    node.input[index] = target
    return bridge_nodes(graph, rows, source, target, encoding, "clip")


def carry_cache_by_layer(graph, nodes, rows):
    """Bypass the layer-axis Concat/Gather pair while keeping its encoding boundaries."""
    producers = {name: node for node in nodes for name in node.output}
    output = []
    rewrites = 0
    for node in nodes:
        if (node.op_type != "Gather" or not node.name.startswith("decode")
                or not node.input[0].endswith(("/present_keys", "/present_values", "/bridge_keys", "/bridge_values"))):
            output.append(node)
            continue
        layer = producers[node.input[1]]
        if layer.op_type != "Constant":
            raise ValueError(f"Expected a scalar static layer index at {node.name}")
        index = numpy_helper.to_array(helper.get_attribute_value(layer.attribute[0]))
        if index.ndim != 0 or not 0 <= int(index) < 5:
            raise ValueError(f"Invalid layer index at {node.name}")
        parent = producers[node.input[0]]
        previous = rows[node.input[0]]
        grids = [previous, rows[node.output[0]]]
        if parent.op_type == "Clip":
            grids.insert(0, rows[parent.input[0]])
            parent = producers[parent.input[0]]
        if parent.op_type != "Concat" or len(parent.input) != 5:
            raise ValueError(f"Expected a packed five-layer cache at {node.name}")
        view = producers[parent.input[int(index)]]
        if view.op_type != "Unsqueeze":
            raise ValueError(f"Expected caching layer-axis Unsqueeze at {view.name}")
        source = view.input[0]
        grids.insert(0, rows[view.output[0]])
        target = node.output[0]
        encoding = rows[source]
        for grid_index, grid in enumerate(grids):
            if same_grid(encoding, grid):
                continue
            next_value = f"{target}/cache_grid_{grid_index}"
            output.extend(bridge_nodes(graph, rows, source, next_value, grid, "clip"))
            source, encoding = next_value, grid
        output.append(op("Identity", [source], target))
        rewrites += 1
    return output, rewrites


def transplant(graph, frame, baseline, method, codes_only, layer_cache):
    rows = dict(frame)
    count = len(baseline)
    expected = next(value for value in graph.output if value.name == "codes")
    if expected.type.tensor_type.shape.dim[1].dim_value != count:
        raise ValueError("Number of step encoding files must equal the frame's number of codes")
    for index, step in enumerate(baseline):
        scope = "prefill/" if index == 0 else f"decode{index}/"
        rows.update((name, row) for name, row in step.items()
                    if name.startswith(scope) or (index == 0 and name.startswith(("prefix_token_", "attention_mask_"))))
        encoding_row(rows, f"{scope}last_logits", f"{scope}scan_logits")
        for state in ("keys", "values"):
            name = f"{scope}present_{state}"
            rows[name] = {**step[f"final_{state}"], "name": name}
        if index:
            for name in (f"embed_{index - 1}", f"{scope}row", f"{scope}embed"):
                rows[name] = {**step["previous_embedding"], "name": name}
    for output in ("final_keys", "final_values"):
        rows[output] = baseline[-1][output]

    # The same external FP32 tensor can have more than one compiled grid.
    # Preserve sharing only among steps whose weight encodings are identical.
    weights = {weight.name: weight for weight in graph.initializer}
    aliases = {}
    rewired = {}
    bridges = []
    value_bridges = 0
    nodes = []
    scope_pattern = re.compile(r"^(prefill|decode(\d+))/")
    for node in graph.node:
        if node.output and node.input:
            prepared = prepare_attention_value(graph, node, rows)
            value_bridges += len(prepared)
            nodes.extend(prepared)
            bind_attention_layout(node, rows)
        match = scope_pattern.match(node.name)
        if match:
            step = int(match.group(2)) if match.group(2) else 0
            for index, name in enumerate(node.input):
                if name in weights and name in baseline[step]:
                    encoding = baseline[step][name]
                    group = aliases.setdefault(name, [])
                    if encoding in group:
                        copy_index = group.index(encoding)
                    else:
                        copy_index = len(group)
                        group.append(encoding)
                        alias = name if copy_index == 0 else f"{name}/cp_grid_{copy_index}"
                        if copy_index:
                            weight = onnx.TensorProto()
                            weight.CopyFrom(weights[name])
                            weight.name = alias
                            graph.initializer.append(weight)
                        rows[alias] = {**encoding, "name": alias}
                    if copy_index:
                        node.input[index] = f"{name}/cp_grid_{copy_index}"
                elif (step, name) in rewired:
                    node.input[index] = rewired[step, name]
        nodes.append(node)
        for state in ("keys", "values"):
            if not match or step + 1 == count or f"{match.group(1)}/present_{state}" not in node.output:
                continue
            source, target = node.output[0], f"decode{step + 1}/bridge_{state}"
            incoming = baseline[step + 1][f"past_{state}"]
            if method == "none" or same_grid(rows[source], incoming):
                continue
            nodes.extend(bridge_nodes(graph, rows, source, target, incoming, method))
            rewired[step + 1, source] = target
            bridges.append({"step": step + 1, "state": state, "source": rows[source], "consumer": rows[target]})

    if codes_only:
        del graph.output[:]
        graph.output.append(expected)
    layer_transfers = 0
    if layer_cache:
        nodes, layer_transfers = carry_cache_by_layer(graph, nodes, rows)
        if layer_transfers != (count - 1) * 10:
            raise ValueError(f"Expected ten cache routes per boundary, found {layer_transfers}")
    del graph.node[:]
    graph.node.extend(remove_unused(graph, nodes))
    names = {value.name for value in graph.input}
    names.update(weight.name for weight in graph.initializer)
    names.update(name for node in graph.node for name in node.output)
    return [row for name, row in rows.items() if name in names], {
        "steps": count, "weight_aliases": sum(len(group) - 1 for group in aliases.values()), "bridges": bridges,
        "method": method, "codes_only": codes_only, "layer_cache_transfers": layer_transfers,
        "attention_value_bridges": value_bridges,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--target", type=Path, required=True)
    cli.add_argument("--frame-encodings", type=Path, required=True)
    cli.add_argument("--step-encodings", type=Path, nargs="+", required=True)
    cli.add_argument("--target-encodings", type=Path, required=True)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--bridge", choices=("none", "clip", "qdq"), default="clip")
    cli.add_argument("--codes-only", action="store_true")
    cli.add_argument("--layer-cache", action="store_true", help="Keep caches separate by layer inside the frame")
    args = cli.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if source == target or source.parent != target.parent or not 2 <= len(args.step_encodings) <= STEPS:
        cli.error("Use a sibling ONNX target and one encoding file per CP step")
    if args.layer_cache and (not args.codes_only or args.bridge != "clip"):
        cli.error("--layer-cache requires --bridge clip and --codes-only")
    model = onnx.load(source, load_external_data=False)
    frame, *baseline = [{row["name"]: row for row in read_encodings(path)}
                        for path in (args.frame_encodings, *args.step_encodings)]
    rows, report = transplant(model.graph, frame, baseline, args.bridge, args.codes_only, args.layer_cache)
    if args.bridge == "qdq":
        next(opset for opset in model.opset_import if opset.domain == "").version = 21
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target, model.SerializeToString())
    onnx.checker.check_model(str(target))
    write_encodings(args.frame_encodings, rows, args.target_encodings)
    atomic_write(args.report, encode(report))
    print(f"{target}: {len(rows)} encodings, {len(report['bridges'])} cache bridges, "
          f"{report['weight_aliases']} weight aliases")


if __name__ == "__main__":
    main()
