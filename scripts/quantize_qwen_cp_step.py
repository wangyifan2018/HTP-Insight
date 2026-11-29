"""Quantize the Qwen3-TTS Code Predictor first step and replay held-out prefixes.

Runs under the local AIMET ONNX environment (runs/aimet-env). The Code Predictor
step graph is quantized as W8A16: int8 per-channel weights and 16-bit unsigned
per-tensor activations, matching the QAIRT DLC compiled from the same encodings.
The Q/DQ model is replayed on CPU with optional intermediate taps so FP32, CPU
Q/DQ and SM6650 results can be compared tensor by tensor.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx

OUTPUTS = ["codes", "frame_logits", "final_keys", "final_values"]
TAP_SUFFIXES = (
    "input_layernorm/Mul_1_output_0",
    "self_attn/q_norm/Mul_1_output_0",
    "self_attn/k_norm/Mul_1_output_0",
    "self_attn/MatMul_output_0",
    "self_attn/Softmax_output_0",
    "self_attn/MatMul_1_output_0",
    "self_attn/Reshape_7_output_0",
    "self_attn/o_proj/MatMul_output_0",
    "Add_output_0/Token0",
    "Add_output_0/Token1",
    "post_attention_layernorm/Token0/Mul_1_output_0",
    "post_attention_layernorm/Token1/Mul_1_output_0",
    "mlp/Token0/down_proj/MatMul_output_0",
    "mlp/Token1/down_proj/MatMul_output_0",
    "Add_1_output_0/Token0",
    "Add_1_output_0/Token1",
)


def encodings_from_1p0(document, shapes=None):
    """Map a 1.0.0 encodings document onto the 2.0.0 rows the loader expects."""
    rows = []
    for row in document['param_encodings'] + document['activation_encodings']:
        bits = row['bw']
        dtype = {4: 'int4', 8: 'int8'}.get(bits, 'int16' if row.get('is_sym') else 'uint16')
        scale = row['scale']
        offset = row['offset']
        entry = {'name': row['name'], 'output_dtype': dtype,
                 'y_scale': scale if len(scale) > 1 else scale[0]}
        if not row.get('is_sym'):
            zero = [-value for value in offset]
            if len(zero) > 1:
                entry['y_zero_point'] = zero
            elif zero[0] != 0:
                entry['y_zero_point'] = zero[0]
        if len(scale) > 1:
            entry['axis'] = 1
            dims = (shapes or {}).get(row['name'])
            if dims:
                matches = [index for index, dim in enumerate(dims) if dim == len(scale)]
                if matches:
                    entry['axis'] = 1 if 1 in matches else matches[0]
        rows.append(entry)
    return rows


def tap_tensors(layers):
    return [f"prefill//model/layers.{layer}/{name}" for layer in layers for name in TAP_SUFFIXES]


def read_feeds(work, prefixes, masks, split):
    feeds = []
    for index, prefix in enumerate(prefixes):
        feed = ({f"prefix_token_{token}": prefix[:, token:token + 1, :] for token in range(2)}
                if split else {"prefix_embeds": prefix})
        feed.update(masks[index] if isinstance(masks, list) else masks)
        feeds.append(feed)
    return feeds


def masks_from(work):
    path = Path(work) / "attention-mask.npy"
    if not path.is_file():
        return {}
    mask = np.load(path, allow_pickle=False)
    if mask.ndim == 4:
        return {"attention_mask": mask}
    return {f"attention_mask_{i}": row for i, row in enumerate(mask)}


def resolve(model, names):
    """Map logical tensor names to the tensor the Q/DQ export actually exposes."""
    produced = {out for node in model.graph.node for out in node.output}
    resolved = {}
    for name in names:
        for candidate in (name + "_updated", name + "_qdq", name):
            if candidate in produced:
                resolved[name] = candidate
                break
        else:
            raise ValueError(f"No Q/DQ tensor for {name}")
    return resolved


def errors(reference, actual):
    error = np.abs(actual.astype(np.float64) - reference)
    return float(error.mean()), float(error.max())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--encodings", type=Path, help="Load saved W8A16 encodings instead of calibrating")
    cli.add_argument("--calibrate", action="store_true", help="Calibrate on calibration.npy")
    cli.add_argument("--save-encodings", type=Path)
    cli.add_argument("--encoding-version", default="2.0.0", help="AIMET encoding schema to export")
    cli.add_argument("--layers", default="", help="Comma separated layer indices to tap")
    cli.add_argument("--tap-names", default="", help="Comma separated full tensor names to tap")
    cli.add_argument("--output", type=Path, required=True, help="Directory for numeric.json and taps.npz")
    cli.add_argument("--limit", type=int)
    cli.add_argument("--feeds", type=Path, help="NPZ of named input arrays instead of the prefill contract")
    cli.add_argument("--calibration-feeds", type=Path, help="Separate NPZ of input arrays for calibration")
    cli.add_argument("--reference", type=Path, help="NPZ of FP32 outputs to compare against")
    cli.add_argument("--fp32-weights", action="store_true",
                     help="Disable weight quantization to separate weight from activation error")
    cli.add_argument("--disable-quant", default="", help="Regex of activation quantizers to leave in FP32")
    cli.add_argument("--weight-bits", type=int, choices=(4, 8), default=8)
    cli.add_argument("--w4-pattern", default="",
                     help="Regex on MatMul node names whose weight stays 4-bit when --weight-bits is 8")
    cli.add_argument("--seqmse-candidates", type=int, default=0,
                     help="Sequential-MSE encoding candidates per weight (0 disables)")
    cli.add_argument("--adascale-iterations", type=int, default=0,
                     help="AdaScale knowledge-distillation iterations per decoder block (0 disables)")
    cli.add_argument("--adascale-model", default="qwen3", help="AdaScale model config key")
    cli.add_argument("--adaround-iterations", type=int, default=0,
                     help="AdaRound weight-rounding iterations per layer (0 disables)")
    cli.add_argument("--adaround-pattern", default="MatMul$", help="Regex on op names to round")
    cli.add_argument("--save-weights", type=Path, help="NPZ of the (rounded) 2-D initializers")
    cli.add_argument("--block-pattern", default="onnx::MatMul", help="Regex on weight names to block-quantize")
    cli.add_argument("--block-size", type=int, default=0,
                     help="Block-wise weight scales (LPBQ) for MatMul weights, e.g. 32")
    cli.add_argument("--activation-bits", type=int, choices=(8, 16), default=16,
                     help="Activation bit width; 8 enables the int8 HTP path")
    cli.add_argument("--quant-scheme", choices=("min_max", "tf_enhanced"), default="min_max",
                     help="AIMET calibration range heuristic")
    cli.add_argument("--fp16-quant", default="", help="Regex of activation quantizers to keep in float16")
    args = cli.parse_args()
    if args.model is None:
        args.model = Path(json.loads((args.work / "fp32.json").read_bytes())["model"])
    if bool(args.encodings) == bool(args.calibrate):
        cli.error("Pass exactly one of --encodings or --calibrate")

    from aimet_onnx.common.defs import QuantScheme
    from aimet_onnx.quantsim import QuantizationSimModel, load_encodings_to_sim

    scheme = {"min_max": QuantScheme.min_max,
              "tf_enhanced": QuantScheme.post_training_tf_enhanced}[args.quant_scheme]

    if args.feeds:
        data = np.load(args.feeds, allow_pickle=False)
        feeds = [{name: data[name][index] for name in data.files} for index in range(len(data[data.files[0]]))]
        if args.limit:
            feeds = feeds[:args.limit]
        inputs = {name: tuple(data[name][0].shape) for name in data.files}
        split, masks = False, {}
    else:
        report = json.loads((args.work / "fp32.json").read_bytes())
        split = bool(report.get("split_prefix_input"))
        inputs = {f"prefix_token_{token}": (1, 1, 1024) for token in range(2)} if split else \
            {"prefix_embeds": (1, 2, 1024)}
        masks = masks_from(args.work)
        inputs.update({name: tuple(mask.shape) for name, mask in masks.items()})
        holdouts = np.load(args.work / "holdouts.npy", allow_pickle=False)
        if args.limit:
            holdouts = holdouts[:args.limit]
        feeds = read_feeds(args.work, holdouts, masks, split)

    activation = "int8" if args.activation_bits == 8 else "int16"
    param = "int4" if args.weight_bits == 4 else "int8"
    sim = QuantizationSimModel(onnx.load(args.model, load_external_data=True), dummy_input=inputs,
                               param_type=param, activation_type=activation, quant_scheme=scheme)
    selective = 0
    if args.w4_pattern:
        import re
        owner = {}
        for node in onnx.load(args.model, load_external_data=False).graph.node:
            if node.op_type == "MatMul" and len(node.input) == 2:
                owner[node.input[1]] = node.name
        pattern = re.compile(args.w4_pattern)
        names = [weight for weight, node in owner.items() if pattern.search(node)]
        if not names:
            raise SystemExit("--w4-pattern matched no MatMul weight")
        for name in names:
            sim.qc_quantize_op_dict[name].set_precision("int4")
            selective += 1
        print(f"selective 4-bit weights: {selective} tensors")

    blocked = 0
    if args.block_size:
        import re
        pattern = re.compile(args.block_pattern)
        for name in sim.param_names:
            if pattern.search(name):
                sim.qc_quantize_op_dict[name]._enable_blockwise_quantization(args.block_size)
                blocked += 1
        if not blocked:
            raise SystemExit("--block-size matched no MatMul weight quantizer")
        print(f"block-wise weights: {blocked} tensors at block {args.block_size}")

    if args.fp16_quant:
        import re
        pattern = re.compile(args.fp16_quant)
        names = [name for name in sim.activation_names if pattern.search(name)]
        if not names:
            raise SystemExit("--fp16-quant matched no activation quantizer")
        sim.set_tensor_precision(names, "float16")
        print(f"float16 activations: {len(names)}")

    mismatches, dropped = [], 0
    if args.encodings:
        # The exported schema also lists tensors the simulator never quantizes
        # (Reshape views); the 2.0.0 loader rejects those names outright.
        document = json.loads(Path(args.encodings).read_bytes())
        if document.get("version") == "1.0.0":
            float_model = onnx.load(args.model, load_external_data=False)
            shapes = {tensor.name: list(tensor.dims) for tensor in float_model.graph.initializer}
            document = {"version": "2.0.0", "encodings": encodings_from_1p0(document, shapes)}
        known = set(sim.qc_quantize_op_dict)
        kept = [row for row in document["encodings"] if row["name"] in known]
        dropped = len(document["encodings"]) - len(kept)
        document["encodings"] = kept
        mismatches = load_encodings_to_sim(sim, document, strict=False)
    else:
        if args.calibration_feeds or args.feeds:
            data = np.load(args.calibration_feeds or args.feeds, allow_pickle=False)
            calibration_feeds = [{name: data[name][index] for name in data.files}
                                 for index in range(len(data[data.files[0]]))]
        else:
            calibration = np.load(args.work / "calibration.npy", allow_pickle=False)
            calibration_feeds = read_feeds(args.work, calibration, masks, split)
        sim.compute_encodings(lambda session, data: [session.run(None, feed) for feed in data],
                              calibration_feeds)
    if args.seqmse_candidates:
        import time
        from aimet_onnx.sequential_mse.seq_mse import apply_seq_mse
        if not args.calibrate:
            raise SystemExit("SeqMSE needs the calibration feeds (--calibrate)")
        started = time.time()
        apply_seq_mse(sim, calibration_feeds, num_candidates=args.seqmse_candidates)
        print(f"seqmse: {args.seqmse_candidates} candidates, {time.time() - started:.0f}s")

    if args.adascale_iterations:
        import time
        from aimet_onnx.adascale.adascale_optimizer import AdaScale, adascale_model_config_dict
        from aimet_onnx.llm_topology import analyze_llm_topology
        if not args.calibrate:
            raise SystemExit("AdaScale needs the calibration feeds (--calibrate)")
        topology = analyze_llm_topology(onnx.load(args.model, load_external_data=True), args.adascale_model)
        blocks = getattr(topology, "decoder_blocks", None)
        print(f"adascale: model {args.adascale_model}, blocks {len(blocks) if blocks else 'unknown'}")
        started = time.time()
        AdaScale.apply_adascale(sim, calibration_feeds, adascale_model_config_dict[args.adascale_model],
                                num_iterations=args.adascale_iterations, topology=topology)
        print(f"adascale: {args.adascale_iterations} iterations, {time.time() - started:.0f}s")

    if args.adaround_iterations:
        import re
        import time
        from aimet_onnx.adaround.adaround_weight import Adaround
        pattern = re.compile(args.adaround_pattern)
        ops = [node.name for node in onnx.load(args.model, load_external_data=False).graph.node
               if pattern.search(node.name)]
        if not ops:
            raise SystemExit("--adaround-pattern matched no op")
        if args.adaround_iterations and not args.calibrate:
            raise SystemExit("AdaRound needs the calibration feeds (--calibrate)")
        started = time.time()
        Adaround.apply_adaround(sim, calibration_feeds, num_iterations=args.adaround_iterations,
                                nodes_to_include=ops)
        print(f"adaround: {len(ops)} ops, {args.adaround_iterations} iterations, {time.time() - started:.0f}s")

    if args.save_weights:
        from onnx import numpy_helper
        dumped = {tensor.name: numpy_helper.to_array(tensor)
                  for tensor in sim.model.model.graph.initializer if len(tensor.dims) == 2}
        np.savez(args.save_weights, **{name: np.asarray(value, np.float32) for name, value in dumped.items()})
        print(f"dumped {len(dumped)} weight tensors to {args.save_weights}")

    if args.save_encodings:
        args.save_encodings.parent.mkdir(parents=True, exist_ok=True)
        sim.export(str(args.save_encodings.parent), args.save_encodings.stem, export_model=False,
                   encoding_version=args.encoding_version)
    if args.fp32_weights:
        for name in sim.param_names:
            sim.qc_quantize_op_dict[name].enabled = False
    disabled = 0
    if args.disable_quant:
        import re
        pattern = re.compile(args.disable_quant)
        for name in sim.activation_names:
            if pattern.search(name):
                sim.qc_quantize_op_dict[name].enabled = False
                disabled += 1
        if not disabled:
            raise SystemExit("--disable-quant matched no activation quantizer")
    qdq = sim.to_onnx_qdq()
    layers = [int(value) for value in args.layers.split(",") if value != ""]
    explicit = [name for name in args.tap_names.split(",") if name]
    if explicit:
        tap_names = resolve(qdq, [*OUTPUTS, *explicit])
    else:
        tap_names = resolve(qdq, [*OUTPUTS, *tap_tensors(layers)] if layers else OUTPUTS)
    taps = {name: tensor for name, tensor in tap_names.items() if name not in OUTPUTS}
    graph = qdq.graph
    declared = {value.name for value in graph.output}
    # AIMET leaves a Q/DQ chain dangling when the ONNX graph output still points
    # at the pre-quantization tensor. Expose the dequantized tensor explicitly so
    # the replay reports what the compiled DLC actually produces.
    for name, tensor in tap_names.items():
        if tensor not in declared:
            graph.output.append(onnx.helper.make_tensor_value_info(tensor, onnx.TensorProto.FLOAT, None))
            declared.add(tensor)
            if name in OUTPUTS:
                print(f"added quantized output {tensor}")

    import onnxruntime as ort
    session = ort.InferenceSession(qdq.SerializeToString(), providers=["CPUExecutionProvider"])
    outputs = [tap_names[name] for name in OUTPUTS] + [tap_names[name] for name in taps]
    reference = np.load(args.reference or (args.work / "reference.npz"), allow_pickle=False)
    cases, collected = [], {}
    for index, feed in enumerate(feeds):
        result = session.run(outputs, feed)
        actual = dict(zip([*OUTPUTS, *taps], result))
        expected = {name: reference[name][index] for name in OUTPUTS}
        want_codes = np.asarray(expected["codes"]).reshape(-1)
        got_codes = np.asarray(actual["codes"]).reshape(-1)
        case = {"reference_codes": want_codes.tolist(), "codes": got_codes.tolist(),
                "code_matches": int(np.sum(want_codes == got_codes)), "code_count": int(want_codes.size),
                "equal_codes": int(np.array_equal(want_codes, got_codes))}
        case["logits_mean_abs"], case["logits_max_abs"] = errors(expected["frame_logits"], actual["frame_logits"])
        logits = np.asarray(actual["frame_logits"]).reshape(-1, 2048)
        top = np.partition(logits, -2, axis=-1)[:, -2:]
        case["replay_top2_margin"] = float(np.min(top[:, 1] - top[:, 0]))
        for name in OUTPUTS[2:]:
            tokens = np.mean(np.abs(actual[name].astype(np.float64) - expected[name]), axis=(1, 2, 4))
            case[f"{name}_token_mae"] = tokens.tolist()
            case[f"{name}_mae"] = float(np.mean(tokens))
        cases.append(case)
        for name in taps:
            collected.setdefault(name, []).append(actual[name])
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "taps.npz", **{name: np.stack(rows) for name, rows in collected.items()})
    document = {
        "platform": "AIMET Q/DQ CPU", "model": str(args.model), "encodings": str(args.encodings or "calibrated"),
        "case_count": len(cases), "matched_codes": sum(case["equal_codes"] for case in cases),
        "code_matches": sum(case["code_matches"] for case in cases),
        "code_count": sum(case["code_count"] for case in cases),
        "setting_mismatches": len(mismatches), "unquantized_rows_dropped": dropped,
        "disabled_quantizers": disabled, "block_size": args.block_size, "selective_w4": selective,
        "layers_tapped": layers, "cases": cases,
    }
    (args.output / "numeric.json").write_text(json.dumps(document, indent=2))
    print(f"{document['matched_codes']}/{len(cases)} codes; {len(mismatches)} setting mismatches; {args.output}")


if __name__ == "__main__":
    main()
