"""Specialize and verify the Qwen3-TTS Code Predictor's first greedy step."""

import argparse
import json
from math import ceil, log
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import onnx
from onnx import helper

from htp_insight.core import Core, atomic_write, encode
from htp_insight.profiles import make_session
from scripts.fuse_qwen3_tts_cp import OUTPUTS, WIDTH, build_static, cache_shape, fixed_rotary_tables, init, op, save_graph, validate
from scripts.profile_qwen3_tts import FILES, fetch
from scripts.probe_qwen_cp_rmsnorm import CALIBRATION_SCALES, HOLDOUT_SCALES

PREFIX_SHAPE = (1, 2, WIDTH)
MASK_INPUT = "attention_mask"
MASK_SHAPE = (1, 1, 2, 2)
MASK_LAYERS = 5
MASK_PENALTIES = (8, 16, 32, 64, 128)
MASK_LEAKAGE_LIMIT = 1e-7
RESIDUAL_PREFIX = "prefill//model/"
TOKEN_INDICES = ("cp_residual_token_0", "cp_residual_token_1")
PREFIX_INPUTS = ("prefix_token_0", "prefix_token_1")


def integer_attention_nodes(nodes, *, finite_softmax=False, external_names=()):
    producers = {output: node for node in nodes for output in node.output}
    expansions = guards = masks = 0
    attention = []
    for node in nodes:
        if "/self_attn/" in node.name and node.op_type == "Expand":
            # Fixed GQA topology: 16 query heads, 8 key/value heads. Repeat
            # each KV head twice along its singleton repetition axis.
            source = producers[node.input[0]]
            axes = producers[source.input[1]]
            tensor, = (helper.get_attribute_value(a) for a in axes.attribute if a.name == "value")
            if source.op_type != "Unsqueeze" or onnx.numpy_helper.to_array(tensor).tolist() != [2]:
                raise ValueError(f"Unexpected KV head expansion {node.name}")
            attention.append(onnx.helper.make_node(
                "Concat", [node.input[0], node.input[0]], node.output, name=node.name + "/RepeatHeads", axis=2,
            ))
            expansions += 1
        elif (finite_softmax or external_names) and "/self_attn/" in node.name and node.op_type == "Softmax":
            # The fixed unpadded two-token mask admits only key 0 in row 0
            # and both keys in row 1. Avoid quantizing logits with -infinity.
            masked = producers[node.input[0]]
            mask = producers[masked.input[1]]
            if masked.op_type != "Add" or mask.op_type != "Where":
                raise ValueError(f"Unexpected causal attention mask {node.name}")
            if external_names:
                scores = node.name + "/MaskedScores"
                mask_name = external_names[masks] if len(external_names) > 1 else external_names[0]
                attention.extend([op("Add", [masked.input[0], mask_name], scores),
                                  op("Softmax", [scores], node.output[0], axis=-1)])
            else:
                row = node.name + "/SecondQuery"
                probabilities = node.name + "/SecondProbabilities"
                attention.extend([
                    op("Gather", [masked.input[0], "cp_second_query_index"], row, axis=2),
                    op("Softmax", [row], probabilities, axis=-1),
                    op("Concat", ["cp_first_query_probabilities", probabilities], node.output[0], axis=2),
                ])
            masks += 1
        elif "/self_attn/" in node.name and node.op_type == "Where" and producers[node.input[0]].op_type == "IsNaN":
            # Every unpadded prefill row attends to itself. Sample inputs must
            # be finite and valid for the calibrated model range.
            nan = producers[node.input[0]]
            if list(nan.input) != [node.input[2]] or producers[node.input[2]].op_type != "Softmax":
                raise ValueError(f"Unexpected attention NaN guard {node.name}")
            attention.append(op("Identity", [node.input[2]], node.output[0]))
            guards += 1
        else:
            attention.append(node)
    if (expansions, guards, masks) != (10, 5, MASK_LAYERS if finite_softmax or external_names else 0):
        raise ValueError("Expected two KV repetitions and one Softmax guard per layer")
    return attention


def remove_unused(graph, nodes):
    needed = {value.name for value in graph.output}
    active = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            active.append(node)
            needed.update(node.input)
    weights = [tensor for tensor in graph.initializer if tensor.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(weights)
    return list(reversed(active))


def split_residual_tokens(nodes, weights, norm_scopes, *, from_input=False):
    layers = [f"{RESIDUAL_PREFIX}layers.{layer}/" for layer in range(0 if from_input else 2, 5)]
    split_norms = {RESIDUAL_PREFIX + "norm/"}
    split_norms.update(layer + name for layer in layers for name in ("input_layernorm/", "post_attention_layernorm/"))
    norms = [scope for scope in norm_scopes if scope in split_norms]
    token_scopes = [*norms, *(layer + "mlp/" for layer in layers)]
    residual_names = {layer + name for layer in layers for name in ("Add", "Add_1")}
    static = {weight.name for weight in weights}
    static.update(name for node in nodes if node.op_type == "Constant" for name in node.output)
    supported = {"Add", "Cast", "Div", "MatMul", "Mul", "Pow", "ReduceSum", "Sigmoid", "Sqrt"}
    pairs = {"prefix_embeds": PREFIX_INPUTS} if from_input else {}
    joined, rewritten, found = set(), [], set()

    def split(name):
        if name not in pairs:
            rows = tuple(f"{name}/GatherToken{token}" for token in range(2))
            rewritten.extend(op("Gather", [name, index], row, axis=1) for index, row in zip(TOKEN_INDICES, rows))
            pairs[name] = rows
            joined.add(name)
        return pairs[name]

    def join(name):
        if name in pairs and name not in joined:
            rewritten.append(op("Concat", pairs[name], name, axis=1))
            joined.add(name)

    for node in nodes:
        scope = next((prefix for prefix in token_scopes if node.name.startswith(prefix)), None)
        residual = node.name in residual_names
        if node.op_type == "Constant" or (scope is None and not residual):
            for name in node.input:
                join(name)
            rewritten.append(node)
            continue
        if node.op_type not in supported or len(node.output) != 1 or (residual and node.op_type != "Add"):
            raise ValueError(f"Unexpected tokenwise node {node.name}")
        if residual:
            found.add(node.name)
        outgoing = []
        for token in range(2):
            clone = onnx.NodeProto()
            clone.CopyFrom(node)
            if scope:
                token_scope = f"{scope}Token{token}/"
                clone.name = token_scope + node.name.removeprefix(scope)
                if not node.output[0].startswith(scope):
                    raise ValueError(f"Unexpected tokenwise output {node.output[0]}")
                clone.output[0] = token_scope + node.output[0].removeprefix(scope)
            else:
                clone.name = f"{node.name}/Token{token}"
                clone.output[0] = f"{node.output[0]}/Token{token}"
            for i, name in enumerate(node.input):
                if name and name not in static:
                    clone.input[i] = split(name)[token]
            outgoing.append(clone.output[0])
            rewritten.append(clone)
        pairs[node.output[0]] = tuple(outgoing)
    if found != residual_names or len(norms) != 2 * len(layers) + 1:
        raise ValueError("Unexpected number of residual additions or normalization scopes to split")
    guarded_scopes = [scope for scope in norm_scopes if scope not in norms]
    guarded_scopes.extend(f"{scope}Token{token}/" for scope in norms for token in range(2))
    return rewritten, guarded_scopes


def external_mask_names(per_layer):
    return tuple(f"{MASK_INPUT}_{i}" for i in range(MASK_LAYERS)) if per_layer else (MASK_INPUT,)


def prepare_model(source: Path, *, integer_attention=False, finite_softmax=False, external_mask=False,
                  per_layer_mask=False, split_residual=False, split_input=False):
    specialized = build_static(source, 0, 1, rotary=fixed_rotary_tables(source))
    graph = onnx.load(specialized, load_external_data=False).graph
    original = onnx.load(source, load_external_data=False).graph
    widths = {tensor.name: tensor.dims[-1] for tensor in original.initializer if tensor.name.endswith("_norm.weight")
              or tensor.name.endswith("layernorm.weight") or tensor.name == "model.norm.weight"}
    axes = init("cp_norm_axes", [-1])
    weights = [axes]
    nodes, scopes = [], []
    reciprocals = {}
    for node in graph.node:
        if node.op_type != "ReduceMean":
            nodes.append(node)
            continue
        scope = node.name.removesuffix("ReduceMean")
        weight = scope.removeprefix("prefill//").rstrip("/").replace("/", ".") + ".weight"
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if weight not in widths or attributes != {"axes": [-1], "keepdims": 1}:
            raise ValueError(f"Unexpected RMSNorm reduction {node.name}")
        width = widths[weight]
        if width not in reciprocals:
            reciprocal = init(f"cp_norm_inverse_width_{width}", 1 / width, np.float32)
            reciprocals[width] = reciprocal.name
            weights.append(reciprocal)
        total = scope + "norm_sum"
        nodes.extend([op("ReduceSum", [node.input[0], axes.name], total, keepdims=1),
                      op("Mul", [total, reciprocals[width]], node.output[0])])
        scopes.append(scope)
    if len(scopes) != 21 or set(reciprocals) != {128, WIDTH}:
        raise ValueError("Expected 21 RMSNorm sites with two known widths")
    external_names = external_mask_names(per_layer_mask) if external_mask else ()
    if integer_attention:
        nodes = integer_attention_nodes(nodes, finite_softmax=finite_softmax, external_names=external_names)
    if finite_softmax:
        first_row = np.broadcast_to(np.array([1, 0], np.float32), (1, 16, 1, 2)).copy()
        weights.extend([init("cp_second_query_index", [1]), init("cp_first_query_probabilities", first_row, np.float32)])
    if split_residual:
        weights.extend(init(name, [i]) for i, name in enumerate(TOKEN_INDICES))
        nodes, scopes = split_residual_tokens(nodes, [*graph.initializer, *weights], scopes, from_input=split_input)
    if split_input:
        if [tensor.name for tensor in graph.input] != ["prefix_embeds"]:
            raise ValueError("Expected the fixed two-token prefix input")
        del graph.input[:]
        graph.input.extend(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 1, WIDTH])
                           for name in PREFIX_INPUTS)
    graph.initializer.extend(weights)
    active = remove_unused(graph, nodes)
    del graph.node[:]
    graph.node.extend(active)
    filename = "cp_step01_integer_attention.onnx" if integer_attention else "cp_step01_rope_integer_norm.onnx"
    if finite_softmax:
        filename = "cp_step01_finite_softmax.onnx"
    if external_mask:
        graph.input.extend(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, MASK_SHAPE) for name in external_names)
        filename = "cp_step01_layer_masks.onnx" if per_layer_mask else "cp_step01_external_mask.onnx"
    if split_residual:
        filename = "cp_step01_split_input.onnx" if split_input else "cp_step01_split_residual.onnx"
    return save_graph(graph, source.with_name(filename)), scopes


def synthetic_prefixes(scales, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.normal(0, scale, PREFIX_SHAPE).astype(np.float32) for scale in scales])


def read_prefixes(path):
    values = np.load(path, allow_pickle=False)
    if values.ndim != 4 or values.shape[1:] != PREFIX_SHAPE or values.dtype != np.float32 or not len(values):
        raise ValueError("Expected a nonempty FP32 prefix array with shape [N,1,2,1024]")
    if not np.isfinite(values).all():
        raise ValueError("Prefix inputs must be finite")
    return values


def reference_outputs(session, prefix):
    empty = np.empty(cache_shape(0), np.float32)
    logits, keys, values = session.run(None, {
        "inputs_embeds": prefix, "generation_steps": np.array([0], np.int64),
        "past_keys": empty, "past_values": empty,
    })
    last = logits[:, -1, :]
    return [np.argmax(last, axis=-1)[:, None], last[None, :, :], keys, values]


def causal_mask(penalty):
    return np.array([[[[0, -penalty], [0, 0]]]], dtype=np.float32)


def make_mask(penalty):
    if isinstance(penalty, list):
        return np.stack([causal_mask(value) for value in penalty])
    return causal_mask(penalty)


def mask_feeds(mask):
    if mask.shape == MASK_SHAPE:
        return {MASK_INPUT: mask}
    if mask.shape == (MASK_LAYERS, *MASK_SHAPE):
        return dict(zip(external_mask_names(True), mask))
    raise ValueError("Expected one additive mask or one per Code Predictor layer")


def prefix_feeds(prefix, split_input):
    if split_input:
        return {name: prefix[:, i:i + 1, :] for i, name in enumerate(PREFIX_INPUTS)}
    return {"prefix_embeds": prefix}


def compare_external_masks(model, calibration, holdouts, oracle, *, per_layer=False, split_input=False, atol=1e-5):
    debug = onnx.load(model, load_external_data=False)
    producers = {output: node for node in debug.graph.node for output in node.output}
    softmax = [node for node in debug.graph.node if node.op_type == "Softmax"]
    taps = [node.output[0] for node in softmax]
    raw_scores = [producers[node.input[0]].input[0] for node in softmax]
    if len(taps) != MASK_LAYERS:
        raise ValueError("Expected one Softmax probe per Code Predictor layer")
    debug.graph.output.extend(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 16, 2, 2])
                              for name in dict.fromkeys(taps + raw_scores))
    selected, sweep = None, []
    # The debug file needs the same directory as the external weight file.
    with NamedTemporaryFile(dir=model.parent, suffix=".onnx") as probe:
        probe.write(debug.SerializeToString())
        probe.flush()
        session = make_session(Path(probe.name), low_memory=True)
        # Measure the largest score advantage of the masked key with the
        # exact FP32 mask, then bound exp(masked_score - allowed_score).
        exact_mask = make_mask([np.inf] * MASK_LAYERS if per_layer else np.inf)
        calibration_gaps = np.max([
            [np.max(layer[..., 0, 1] - layer[..., 0, 0])
             for layer in session.run(raw_scores, {**prefix_feeds(prefix, split_input), **mask_feeds(exact_mask)})]
            for prefix in calibration
        ], axis=0)
        if not np.isfinite(calibration_gaps).all():
            raise ValueError("Nonfinite score gap in mask calibration")
        # Reserve 25% headroom beyond the threshold derived from calibration.
        calibrated = [8 * ceil(1.25 * (max(0., gap) - log(MASK_LEAKAGE_LIMIT)) / 8) for gap in calibration_gaps]
        calibrated_penalty = calibrated if per_layer else max(calibrated)
        candidates = [calibrated] if per_layer else sorted({*MASK_PENALTIES, calibrated_penalty})
        for penalty in candidates:
            feeds = mask_feeds(make_mask(penalty))
            leakage = max(float(np.max(layer[..., 0, 1])) for prefix in calibration
                          for layer in session.run(taps, {**prefix_feeds(prefix, split_input), **feeds}))
            if selected is None and leakage <= MASK_LEAKAGE_LIMIT:
                selected = penalty
            checks, holdout_leakage = [], 0.
            for expected, prefix in zip(oracle, holdouts):
                result = session.run(OUTPUTS + taps, {**prefix_feeds(prefix, split_input), **feeds})
                checks.append(validate(expected, result[:len(OUTPUTS)], atol=atol))
                holdout_leakage = max(holdout_leakage, max(float(np.max(layer[..., 0, 1])) for layer in result[len(OUTPUTS):]))
            sweep.append({"penalty": penalty, "calibration_masked_probability_max": leakage,
                          "holdout_masked_probability_max": holdout_leakage, "validation": checks})
    if selected is None:
        raise ValueError("No external mask met the calibration leakage threshold")
    return {"selected_penalty": selected, "calibrated_penalty": calibrated_penalty,
            "calibration_max_gap_per_layer": calibration_gaps.tolist(), "leakage_limit": MASK_LEAKAGE_LIMIT,
            "sweep": sweep}


def widen_encodings(path, report_path):
    report = json.loads(report_path.read_bytes())
    encodings = json.loads(path.read_bytes())
    inputs = PREFIX_INPUTS if report.get("split_prefix_input") else ("prefix_embeds",)
    factors = dict.fromkeys(inputs, 1.25)
    for scope in report["norm_scopes"]:
        for suffix, factor in (("Cast_output_0", 1.25), ("Pow_output_0", 1.25 ** 2),
                               ("Mul_output_0", 1.5), ("Cast_1_output_0", 1.5)):
            factors[scope + suffix] = factor
    guarded = []
    for row in encodings["encodings"]:
        factor = factors.get(row["name"])
        if factor and row["output_dtype"] == "uint16" and isinstance(row["y_scale"], (int, float)):
            row["y_scale"] *= factor
            guarded.append(row["name"])
    if not all(name in guarded for name in inputs) or not all(scope + "Mul_output_0" in guarded for scope in report["norm_scopes"]):
        raise ValueError("AIMET is missing a required uint16 normalization activation encoding")
    target = path.with_name(path.stem + "-tails" + path.suffix)
    atomic_write(target, encode(encodings))
    print(f"{target} ({len(guarded)} activation ranges)")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefixes", type=Path, help="Independent FP32 [N,1,2,1024] holdouts")
    cli.add_argument("--calibration-prefixes", type=Path, help="Separate FP32 [N,1,2,1024] calibration prefixes")
    cli.add_argument("--integer-attention", action="store_true", help="Specialize the fixed unpadded attention for HTP")
    mask = cli.add_mutually_exclusive_group()
    mask.add_argument("--finite-softmax", action="store_true", help="Use exact two-token causal rows without an infinity mask")
    mask.add_argument("--external-mask", action="store_true", help="Calibrate a finite host-generated additive mask")
    cli.add_argument("--per-layer-mask", action="store_true", help="Give each layer its own host mask and encoding")
    cli.add_argument("--split-residual", action="store_true", help="Isolate tokenwise late-layer residual and MLP activations")
    cli.add_argument("--split-input", action="store_true", help="Split the prefix and isolate tokenwise activations from layer 1")
    cli.add_argument("--guard-encodings", type=Path, help="Widen W8A16 activation ranges after AIMET calibration")
    cli.add_argument("--mirror", action="store_true", help="Use hf-mirror.com for missing pinned files")
    args = cli.parse_args()
    if (args.finite_softmax or args.external_mask) and not args.integer_attention:
        cli.error("Mask alternatives require --integer-attention")
    if args.per_layer_mask and not args.external_mask:
        cli.error("--per-layer-mask requires --external-mask")
    if args.split_residual and not args.per_layer_mask:
        cli.error("--split-residual requires --per-layer-mask")
    if args.split_input and not args.split_residual:
        cli.error("--split-input requires --split-residual")
    if args.guard_encodings:
        widen_encodings(args.guard_encodings, args.guard_encodings.with_name("fp32.json"))
        return
    core = Core()
    experiment = "htp-single-step-attention" if args.integer_attention else "htp-single-step"
    if args.finite_softmax:
        experiment = "htp-single-step-finite"
    if args.external_mask:
        experiment = "htp-single-step-layer-mask" if args.per_layer_mask else "htp-single-step-external-mask"
    if args.split_residual:
        experiment = "htp-single-step-split-input" if args.split_input else "htp-single-step-split-residual"
    if args.prefixes or args.calibration_prefixes:
        experiment += "-custom"
    work = core.root / "qwen3-tts-0.6b" / experiment
    report_path = work / "fp32.json"
    folder = core.inbox / "qwen3-tts-0.6b"
    fetch(folder, "hf-mirror.com" if args.mirror else "huggingface.co")
    source = folder / "code_predictor.onnx"
    target, scopes = prepare_model(source, integer_attention=args.integer_attention,
                                   finite_softmax=args.finite_softmax, external_mask=args.external_mask,
                                   per_layer_mask=args.per_layer_mask, split_residual=args.split_residual,
                                   split_input=args.split_input)
    calibration = read_prefixes(args.calibration_prefixes) if args.calibration_prefixes else synthetic_prefixes(CALIBRATION_SCALES * 3, seed=241)
    holdouts = read_prefixes(args.prefixes) if args.prefixes else synthetic_prefixes(HOLDOUT_SCALES, seed=307)
    if {x.tobytes() for x in calibration}.intersection(x.tobytes() for x in holdouts):
        cli.error("Calibration and holdout sets must be disjoint")
    work.mkdir(parents=True, exist_ok=True)
    np.save(work / "calibration.npy", calibration, allow_pickle=False)
    np.save(work / "holdouts.npy", holdouts, allow_pickle=False)
    session = make_session(source, low_memory=True)
    oracle = [reference_outputs(session, prefix) for prefix in holdouts]
    del session
    mask_report, mask_passed = None, True
    if args.external_mask:
        # Token splitting changes the MatMul row count. Keep exact greedy
        # equality and allow FP32 rounding differences in logits and KV.
        atol = 1e-4 if args.split_residual else 1e-5
        mask_report = compare_external_masks(target, calibration, holdouts, oracle,
                                             per_layer=args.per_layer_mask, split_input=args.split_input, atol=atol)
        np.save(work / "attention-mask.npy", make_mask(mask_report["selected_penalty"]), allow_pickle=False)
        selected = next(row for row in mask_report["sweep"] if row["penalty"] == mask_report["selected_penalty"])
        checks = selected["validation"]
        mask_passed = selected["holdout_masked_probability_max"] <= MASK_LEAKAGE_LIMIT
        print(f"Selected mask penalties {selected['penalty']} (maximum held-out masked probability {selected['holdout_masked_probability_max']:.3g})")
    else:
        session = make_session(target, low_memory=True)
        checks = [validate(expected, session.run(OUTPUTS, {"prefix_embeds": prefix}))
                  for expected, prefix in zip(oracle, holdouts)]
    np.savez(work / "reference.npz", **{name: np.stack([row[i] for row in oracle])
                                      for i, name in enumerate(OUTPUTS)})
    atomic_write(report_path, encode({
        "source_sha256": FILES, "model": str(target), "norm_scopes": scopes, "calibration_count": len(calibration),
        "split_prefix_input": args.split_input,
        "calibration_origin": str(args.calibration_prefixes) if args.calibration_prefixes else "Deterministic synthetic prefixes",
        "holdout_origin": str(args.prefixes) if args.prefixes else "Independent deterministic synthetic prefixes",
        "validation": checks,
        **({"external_mask": mask_report} if mask_report else {}),
    }))
    print(target, sum(check["passed"] for check in checks), "/", len(checks), "FP32 cases")
    if not mask_passed or not all(check["passed"] for check in checks):
        raise SystemExit("Single-step FP32 verification failed")


if __name__ == "__main__":
    main()
