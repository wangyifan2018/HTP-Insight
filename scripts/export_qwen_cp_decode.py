"""Export one HTP-ready single-token decode step of the Qwen3-TTS Code Predictor."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper

from htp_insight.core import atomic_write, encode
from htp_insight.profiles import make_session, output_error
from scripts.fuse_qwen3_tts_cp import STEPS, VOCAB, WIDTH, build_static, fixed_rotary_tables, init, op, save_graph
from scripts.rewrite_qwen_cp_norm import initializers, reduction_widths, rewrite
from scripts.validate_qwen_cp_step import remove_unused

INVERSE = "cp_norm_inverse_width_"


def adapt_attention(nodes):
    """Drop the all-zero decode mask, the NaN guard and the 1024-wide reductions."""
    producers = {output: node for node in nodes for output in node.output}
    rows, masks, guards, repeats = [], 0, 0, 0
    for node in nodes:
        if node.op_type == "Expand" and "/self_attn/" in node.name:
            # HTP rejects the dynamic head-repeat; repeat the KV head instead.
            rows.append(op("Concat", [node.input[0], node.input[0]], node.output[0], axis=2))
            repeats += 1
        elif node.op_type == "Where" and producers[node.input[0]].op_type == "IsNaN":
            rows.append(op("Identity", [node.input[2]], node.output[0]))
            guards += 1
        elif (node.op_type == "Add" and "/self_attn/" in node.name
              and producers[node.input[1]].op_type == "Where"):
            # One query over an unpadded cache admits every key, so the additive
            # causal mask is exactly zero and can be dropped.
            rows.append(op("Identity", [node.input[0]], node.output[0]))
            masks += 1
        else:
            rows.append(node)
    if (repeats, masks, guards) != (10, 5, 5):
        raise ValueError(f"Expected two head repeats, one mask and one NaN guard per layer, "
                         f"got {repeats}/{masks}/{guards}")
    return rows


def rewrite_norms(nodes, widths):
    rows, scopes = [], []
    for node in nodes:
        if node.op_type != "ReduceMean":
            rows.append(node)
            continue
        scope = node.name.removesuffix("ReduceMean")
        weight = scope.split("//", 1)[1].rstrip("/").replace("/", ".") + ".weight"
        if weight not in widths:
            raise ValueError(f"Unknown RMSNorm weight for {node.name}")
        width = widths[weight]
        rows.extend([op("ReduceSum", [node.input[0], "cp_norm_axes"], scope + "norm_sum", keepdims=1),
                     op("Mul", [scope + "norm_sum", f"{INVERSE}{width}"], node.output[0])])
        scopes.append(scope)
    if len(scopes) != 21:
        raise ValueError(f"Expected 21 RMSNorm sites, rewrote {len(scopes)}")
    return rows, scopes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--step", type=int, default=1, help="Residual step index to export (1..14)")
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--target", type=Path, required=True)
    cli.add_argument("--chunks", type=int, default=8)
    cli.add_argument("--skip-fp32", action="store_true")
    cli.add_argument("--taps", nargs="*", default=[], help="Extra tensors to expose as graph outputs")
    cli.add_argument("--embedding-input", action="store_true",
                     help="Take the previous code's embedding instead of gathering it from an int input")
    args = cli.parse_args()
    if not 1 <= args.step < STEPS:
        cli.error("--step must select a decode step")
    args.work.mkdir(parents=True, exist_ok=True)
    built = build_static(args.source, args.step, args.step + 1, rotary=fixed_rotary_tables(args.source))
    graph = onnx.load(built, load_external_data=False)
    body = graph.graph
    original = onnx.load(args.source, load_external_data=False).graph
    widths = {tensor.name: tensor.dims[-1] for tensor in original.initializer
              if tensor.name.endswith("norm.weight") or tensor.name.endswith("_norm.weight")}
    nodes = adapt_attention(body.node)
    if args.embedding_input:
        embed = f"decode{args.step}/embed"
        survivors = [value for value in body.input if value.name not in ("previous_code",)]
        del body.input[:]
        body.input.extend(survivors)
        body.input.append(helper.make_tensor_value_info("previous_embedding", T.FLOAT, [1, 1, WIDTH]))
        replaced = 0
        for node in nodes:
            for index, name in enumerate(node.input):
                if name == embed:
                    node.input[index] = "previous_embedding"
                    replaced += 1
        if not replaced:
            raise ValueError(f"Nothing consumed {embed}")
    nodes, scopes = rewrite_norms(nodes, widths)
    axes = init("cp_norm_axes", [-1])
    body.initializer.extend([axes, *(init(f"{INVERSE}{w}", 1 / w, np.float32) for w in sorted(set(widths.values())))])
    widths_by_output = reduction_widths(nodes)
    nodes, chunked_scopes = rewrite(nodes, widths_by_output, args.chunks)
    body.initializer.extend(initializers(set(widths_by_output.values()), args.chunks))
    del body.node[:]
    body.node.extend(remove_unused(body, nodes))
    if args.taps:
        # Declare the taps first, let ORT resolve their concrete shapes, then pin
        # them so the ONNX checker and the converter both see static outputs.
        import copy
        for name in args.taps:
            body.output.append(helper.make_tensor_value_info(name, T.FLOAT, None))
        atomic_write(args.target, helper.make_model(copy.deepcopy(body),
                                                    opset_imports=[helper.make_opsetid("", 17)]).SerializeToString())
        shapes = {value.name: value.shape for value in make_session(args.target, low_memory=True).get_outputs()}
        for index, value in enumerate(body.output):
            if value.name in args.taps and shapes.get(value.name):
                body.output[index].CopyFrom(helper.make_tensor_value_info(value.name, T.FLOAT, shapes[value.name]))
    save_graph(body, args.target)

    inputs = np.load(args.work / "decode-inputs.npz", allow_pickle=False)
    tables = np.memmap(args.source.with_name("cp_greedy_embeddings.data"), dtype=np.float32, mode="r",
                       shape=(STEPS - 1, VOCAB, WIDTH))
    if args.embedding_input:
        decoded = [{"previous_embedding": np.array(tables[args.step - 1][int(inputs["previous_code"][i][0])],
                                                   dtype=np.float32).reshape(1, 1, WIDTH),
                    "past_keys": inputs["past_keys"][i], "past_values": inputs["past_values"][i]}
                   for i in range(len(inputs["previous_code"]))]
    else:
        decoded = [{name: inputs[name][i] for name in ("previous_code", "past_keys", "past_values")}
                   for i in range(len(inputs["previous_code"]))]
    outputs = ["codes", "frame_logits", "final_keys", "final_values"]
    session = make_session(args.target, low_memory=True)
    requested = [*outputs, *args.taps]
    results = [session.run(requested, feed) for feed in decoded]
    if args.taps:
        np.savez(args.work / f"decode-fp32-step{args.step}-taps.npz",
                 **{name: np.stack([row[i] for row in results]) for i, name in enumerate(requested)})
    np.savez(args.work / f"decode-fp32-step{args.step}.npz",
             **{name: np.stack([row[i] for row in results]) for i, name in enumerate(outputs)})
    report = {"model": str(args.target), "step": args.step, "chunked_norms": len(chunked_scopes),
              "norm_scopes": scopes, "cases": len(decoded), "taps": args.taps}
    if not args.skip_fp32:
        # The pinned dynamic model is the FP32 oracle for the same decode step.
        reference = make_session(args.source)
        checks = []
        for index, feed in enumerate(decoded):
            embeds = (feed["previous_embedding"] if args.embedding_input else
                      np.asarray(tables[args.step - 1][int(feed["previous_code"][0])]).reshape(1, 1, WIDTH))
            logits, keys, values = reference.run(["logits", "present_keys", "present_values"], {
                "inputs_embeds": embeds, "generation_steps": np.array([args.step], np.int64),
                "past_keys": feed["past_keys"], "past_values": feed["past_values"]})
            expected = [np.argmax(logits[:, -1, :], axis=-1)[:, None], logits[:, -1:, :], keys, values]
            check = output_error(dict(zip(outputs, expected)), dict(zip(outputs, results[index])), atol=1e-4)
            check["equal_codes"] = int(np.array_equal(expected[0], results[index][0]))
            checks.append(check)
        report["validation"] = checks
        report["matched_codes"] = sum(check["equal_codes"] for check in checks)
        print(f"{args.target}: {report['matched_codes']}/{len(checks)} FP32 decode codes match")
        if report["matched_codes"] != len(checks):
            raise SystemExit("Decode-step rewrite changed the FP32 code")
    atomic_write(args.work / "decode.json", encode(report))
    print(f"{args.target} ({len(decoded)} inputs, {len(chunked_scopes)} chunked norms)")


if __name__ == "__main__":
    main()
