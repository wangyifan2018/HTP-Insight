"""Export three five-step Qwen3-TTS Code Predictor groups for HTP."""

import argparse
import json
import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper

from htp_insight.core import atomic_write, encode
from htp_insight.profiles import make_session, output_error
from scripts.fuse_qwen3_tts_cp import (STEPS, VOCAB, WIDTH, build_static, cache_shape, fixed_rotary_tables,
                                      init, op, save_graph)
from scripts.rewrite_qwen_cp_norm import initializers, reduction_widths, rewrite
from scripts.validate_qwen_cp_step import PREFIX_INPUTS, TOKEN_INDICES, remove_unused, split_residual_tokens

INVERSE = "cp_norm_inverse_width_"
GROUP = 5


def group_bounds():
    return [(0, GROUP), (GROUP, 2 * GROUP), (2 * GROUP, 3 * GROUP)]


def adapt(nodes, first, masks, steps):
    """Drop decode masks and NaN guards, repeat KV heads with Concat, rewrite norms."""
    producers = {output: node for node in nodes for output in node.output}
    rows, repeats, guards, kept = [], 0, 0, 0
    for node in nodes:
        if node.op_type == "Expand" and "/self_attn/" in node.name:
            rows.append(op("Concat", [node.input[0], node.input[0]], node.output[0], axis=2))
            repeats += 1
        elif node.op_type == "Where" and producers[node.input[0]].op_type == "IsNaN":
            rows.append(op("Identity", [node.input[2]], node.output[0]))
            guards += 1
        elif (node.op_type == "Add" and "/self_attn/" in node.name
              and producers[node.input[1]].op_type == "Where"):
            if first == 0 and node.name.startswith("prefill/"):
                layer = int(node.name.split("layers.")[1].split("/")[0])
                name = f"attention_mask_{layer}"
                masks.add(layer)
                rows.append(op("Add", [node.input[0], name], node.output[0]))
                kept += 1
            else:
                rows.append(op("Identity", [node.input[0]], node.output[0]))
        else:
            rows.append(node)
    if repeats != 10 * steps or guards != 5 * steps or kept not in (0, 5):
        raise ValueError(f"Unexpected adaptation counts: repeats {repeats}, guards {guards}, masks {kept}, steps {steps}")
    return rows


def norm_shapes(path):
    """Resolve every ReduceMean output shape from ORT so the chunked reduction can
    restore it with a static Reshape instead of Shape/Slice/Concat plumbing."""
    model = onnx.load(path, load_external_data=False)
    model.graph.output.extend(helper.make_tensor_value_info(node.output[0], T.FLOAT, None)
                              for node in model.graph.node if node.op_type == "ReduceMean")
    probe = path.with_name(path.stem + "-probe.onnx")
    atomic_write(probe, model.SerializeToString())
    session = make_session(probe, low_memory=True)
    shapes = {value.name: tuple(value.shape) for value in session.get_outputs()}
    probe.unlink()
    return shapes


def rewrite_norms(nodes, widths):
    rows, scopes, produced = [], [], {}
    for node in nodes:
        if node.op_type != "ReduceMean":
            rows.append(node)
            continue
        scope = node.name.removesuffix("ReduceMean")
        weight = scope.split("//", 1)[1].rstrip("/").replace("/", ".") + ".weight"
        if weight not in widths:
            raise ValueError(f"Unknown RMSNorm weight for {node.name}")
        width = widths[weight]
        produced[scope + "norm_sum"] = (node.output[0], width)
        rows.extend([op("ReduceSum", [node.input[0], "cp_norm_axes"], scope + "norm_sum", keepdims=1),
                     op("Mul", [scope + "norm_sum", f"{INVERSE}{width}"], node.output[0])])
        scopes.append(scope)
    return rows, scopes, produced


def build(source, first, stop, widths, target, masks):
    built = build_static(source, first, stop, rotary=fixed_rotary_tables(source))
    graph = onnx.load(built, load_external_data=False)
    body = graph.graph
    shapes = norm_shapes(built)
    nodes = adapt(body.node, first, masks, stop - first)
    nodes, scopes, produced = rewrite_norms(nodes, widths)
    body.initializer.extend([init("cp_norm_axes", [-1]),
                             *(init(f"{INVERSE}{width}", 1 / width, np.float32)
                               for width in sorted(set(widths.values())))])
    if first == 0:
        # The two-token prefill needs the same per-token residual/MLP split as the
        # verified single step; the decode steps keep one token and are untouched.
        body.initializer.extend(init(name, [index]) for index, name in enumerate(TOKEN_INDICES))
        nodes, scopes = split_residual_tokens(nodes, list(body.initializer), scopes, from_input=True)
        survivors = [value for value in body.input if value.name != "prefix_embeds"]
        del body.input[:]
        body.input.extend(survivors)
        body.input.extend(helper.make_tensor_value_info(name, T.FLOAT, [1, 1, WIDTH])
                          for name in PREFIX_INPUTS)
    widths_by_output = reduction_widths(nodes)
    # ORT cannot resolve the leading dims of these reductions, so only use a
    # static restore when every dimension is concrete.
    restore = {name: tuple(shapes[source]) for name, (source, width) in produced.items()
               if width == 1024 and source in shapes and shapes[source]
               and all(isinstance(dim, int) and dim > 0 for dim in shapes[source])}
    nodes, chunked = rewrite(nodes, widths_by_output, 8, chunk_widths={1024}, restore_shapes=restore)
    body.initializer.extend(initializers(set(widths_by_output.values()), 8, restore_shapes=restore))
    for layer in sorted(masks):
        body.input.append(helper.make_tensor_value_info(f"attention_mask_{layer}", T.FLOAT, [1, 1, 2, 2]))
    if first:
        exec_ = f"decode{first}/embed"
        survivors = [value for value in body.input if value.name != "previous_code"]
        del body.input[:]
        body.input.extend(survivors)
        body.input.append(helper.make_tensor_value_info("previous_embedding", T.FLOAT, [1, 1, WIDTH]))
        replaced = 0
        for node in nodes:
            for index, name in enumerate(node.input):
                if name == exec_:
                    node.input[index] = "previous_embedding"
                    replaced += 1
        if not replaced:
            raise ValueError(f"Nothing consumed {exec_}")
    del body.node[:]
    body.node.extend(remove_unused(body, nodes))
    save_graph(body, target)
    return {"first": first, "stop": stop, "chunked_norms": len(chunked), "masks": sorted(masks)}


def dynamic_chain(source, prefixes, masks, steps=STEPS):
    """Run the pinned model one step at a time as the FP32 oracle."""
    session = make_session(source)
    tables = np.memmap(source.with_name("cp_greedy_embeddings.data"), dtype=np.float32, mode="r",
                       shape=(STEPS - 1, VOCAB, WIDTH))
    cases = []
    for prefix in prefixes:
        past_keys = np.empty(cache_shape(0), np.float32)
        past_values = np.empty(cache_shape(0), np.float32)
        embeds = prefix
        codes, logits, states = [], [], []
        for step in range(steps):
            out = session.run(None, {"inputs_embeds": embeds, "generation_steps": np.array([step], np.int64),
                                     "past_keys": past_keys, "past_values": past_values})
            step_logits, past_keys, past_values = out[0], out[1], out[2]
            code = int(np.argmax(step_logits[0, -1]))
            codes.append(code)
            logits.append(step_logits[0, -1])
            states.append((past_keys.copy(), past_values.copy()))
            if step + 1 < steps:
                embeds = np.asarray(tables[step][code], np.float32).reshape(1, 1, WIDTH)
        cases.append({"codes": codes, "logits": np.stack(logits), "states": states})
    return cases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out-dir", type=Path, required=True)
    cli.add_argument("--bounds", nargs="+", default=None,
                     help="Step intervals as first,stop (default: the three five-step groups)")
    args = cli.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    original = onnx.load(args.source, load_external_data=False).graph
    widths = {tensor.name: tensor.dims[-1] for tensor in original.initializer
              if tensor.name.endswith("norm.weight") or tensor.name.endswith("_norm.weight")}
    calibration = np.load(args.work / "calibration.npy", allow_pickle=False)
    holdouts = np.load(args.work / "holdouts.npy", allow_pickle=False)
    mask = np.load(args.work / "attention-mask.npy", allow_pickle=False)
    if mask.ndim == 5:
        masks = {f"attention_mask_{i}": row for i, row in enumerate(mask)}
    elif mask.ndim == 4:
        masks = {"attention_mask": mask}
    else:
        raise ValueError("Expected one additive mask or one per layer")
    # The pinned 15-call chain is the FP32 oracle, including the KV cache handed
    # between groups.
    oracle = {"calibration": dynamic_chain(args.source, calibration, masks),
              "holdout": dynamic_chain(args.source, holdouts, masks)}
    report = {"source": str(args.source), "groups": []}
    bounds = ([tuple(int(value) for value in item.split(",")) for item in args.bounds]
              if args.bounds else group_bounds())
    for first, stop in bounds:
        target = args.out_dir / f"cp_group_{first + 1:02d}_{stop:02d}.onnx"
        if stop - first > GROUP:
            target = args.out_dir / f"cp_unrolled_{first + 1:02d}_{stop:02d}.onnx"
        info = build(args.source, first, stop, widths, target, set())
        session = make_session(target, low_memory=True)
        info["target"] = str(target)
        for split in ("calibration", "holdout"):
            feeds, expected = [], []
            for index, case in enumerate(oracle[split]):
                if first == 0:
                    prefix = (calibration if split == "calibration" else holdouts)[index]
                    feed = {name: prefix[:, token:token + 1, :] for token, name in enumerate(PREFIX_INPUTS)}
                    feed.update(masks)
                else:
                    code = case["codes"][first - 1]
                    embeds = np.memmap(args.source.with_name("cp_greedy_embeddings.data"), dtype=np.float32,
                                       mode="r", shape=(STEPS - 1, VOCAB, WIDTH))[first - 1][code]
                    feed = {"previous_embedding": np.asarray(embeds, np.float32).reshape(1, 1, WIDTH),
                            "past_keys": case["states"][first - 1][0], "past_values": case["states"][first - 1][1]}
                feeds.append(feed)
                expected.append({"codes": case["codes"][first:stop],
                                 "logits": case["logits"][first:stop],
                                 "keys": case["states"][stop - 1][0], "values": case["states"][stop - 1][1]})
            np.savez(args.work / f"group_{first + 1:02d}_{stop:02d}_{split}-feeds.npz",
                     **{name: np.stack([feed[name] for feed in feeds]) for name in feeds[0]})
            np.savez(args.work / f"group_{first + 1:02d}_{stop:02d}_{split}-ref.npz",
                     codes=np.stack([np.asarray(row["codes"]) for row in expected]),
                     frame_logits=np.stack([row["logits"][:, None, :] for row in expected]),
                     final_keys=np.stack([row["keys"] for row in expected]),
                     final_values=np.stack([row["values"] for row in expected]))
            actual = [session.run(["codes", "frame_logits", "final_keys", "final_values"], feed) for feed in feeds]
            checks, equal = [], 0
            for row, want in zip(actual, expected):
                got = {"codes": row[0].reshape(-1), "logits": row[1][:, 0, :], "keys": row[2], "values": row[3]}
                check = output_error({"codes": np.asarray(want["codes"]).reshape(1, -1),
                                      "logits": want["logits"][None], "keys": want["keys"][None],
                                      "values": want["values"][None]},
                                     {"codes": got["codes"].reshape(1, -1), "logits": got["logits"][None],
                                      "keys": got["keys"][None], "values": got["values"][None]}, atol=1e-4)
                check["equal_codes"] = int(np.array_equal(got["codes"], want["codes"]))
                equal += check["equal_codes"]
                checks.append(check)
            info[split] = {"cases": len(checks), "equal_codes": equal,
                           **({"checks": checks} if equal != len(checks) else {})}
            print(f"group {first + 1:02d}-{stop:02d} {split}: {equal}/{len(checks)} FP32 code sequences match")
            if equal != len(checks):
                raise SystemExit("Group rewrite changed the FP32 codes")
        report["groups"].append(info)
    atomic_write(args.work / "groups.json", encode(report))
    print(json.dumps([{k: g[k] for k in ("first", "stop", "chunked_norms", "calibration", "holdout")}
                      for g in report["groups"]], indent=1))


if __name__ == "__main__":
    main()
