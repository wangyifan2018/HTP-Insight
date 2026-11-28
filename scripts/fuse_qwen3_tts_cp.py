"""Build and benchmark greedy Qwen3-TTS Code Predictor frame graphs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper

from htp_insight.core import Core, atomic_write, encode
from htp_insight.profiles import make_session, output_error
from scripts.profile_qwen3_tts import FILES, fetch

STEPS, VOCAB, WIDTH = 15, 2048, 1024
GROUP_SIZE = 5
CACHE = [5, 1, 8, None, 128]
EMBEDDING_HASHES = (
    "2cf4b5d6f6fca977657bc82634eea275cd072036a6a16484febd41b5445abff1",
    "c8655ecd642f17d04a85ea37c2665205a8666843925227b25dc8c8bceb8015f5",
    "5436624853b3091bc1b88cf37a4d60af46346c508237d72e597bed561a5b2138",
    "1041b78ea5158c96cda4aae45bd21707a6fe8c92e6831715075d70d7b5b8e77a",
    "17af8770454ab26ca82f092d0d5a634680e4d14412d327fb8b6f94a57b256800",
    "b9abbf163b50ba0207e2196772c67b2e1025cf7f4fbe378c6a44123869253ad9",
    "1fb06414cb7d4edcd73142e79cbb4bd46f918517e5812b73345ade9535c6eafb",
    "08b8d7bd125d75ffa42f515153e66ade42cb16c2eea6ebe1935a2ac2509cbad0",
    "a2cf331bb3e2f2c0d44c91c55af045b9c975199331e4566a373b883ce04e9964",
    "389422edef8c0b6dbf6cdb48359a0274b11984c04668c004810866784dab2942",
    "bf17275629b464a4a38826beeb79b99e0e58cc02c530da2e572b9b7d9972fb2d",
    "dee4af40f34626a4951fba2b894120c8cf8293024ae068d1f2579f356c6e2284",
    "e307b70fbaddc6e7e48259b4e8c9417f24b155be9281205f38bbf40c64359951",
    "cc15bfc4290be77523f8f14c78b9b1710042b5d078291ee87038dfb7ecb3f185",
)
EMBEDDING_FILES = {f"embeddings/cp_codec_embedding_{i}.npy": sha for i, sha in enumerate(EMBEDDING_HASHES)}
OUTPUTS = ["codes", "frame_logits", "final_keys", "final_values"]
ROTARY = "/model/rotary_emb/"
ROTARY_OUTPUTS = (ROTARY + "Cast_4_output_0", ROTARY + "Cast_5_output_0")


def init(name, value, dtype=np.int64):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name)


def op(kind, inputs, output, **attrs):
    return h.make_node(kind, inputs, [output], name=output, **attrs)


def value(name, dtype, shape):
    return h.make_tensor_value_info(name, dtype, shape)


def external(name, shape, location, offset, length):
    tensor = onnx.TensorProto(name=name, data_type=T.FLOAT, dims=shape, data_location=T.EXTERNAL)
    for key, val in (("location", location), ("offset", offset), ("length", length)):
        tensor.external_data.add(key=key, value=str(val))
    return tensor


def step_model(source):
    graph = onnx.load(source, load_external_data=False).graph
    # The pinned export selects one LM head through Gather, Shape and If.
    # Every frame invocation supplies exactly one index, so the squeezed head
    # can be wired directly into the unchanged final projection.
    body = list(graph.node)
    first = next(i for i, node in enumerate(body) if node.name == "/Constant_5")
    transpose = body[first + 9]
    if ([node.op_type for node in body[first:first + 9]] !=
            ["Constant", "Reshape", "Gather", "Constant", "Shape", "Gather", "Constant", "Equal", "If"]
            or transpose.op_type != "Transpose" or transpose.input[0] != body[first + 8].output[0]
            or list(body[first + 2].input) != ["lm_head_weights", body[first + 1].output[0]]):
        raise ValueError("Unexpected head-selection pattern in the pinned Code Predictor")
    transpose.input[0] = "selected_head"
    return body[:first] + body[first + 9:], list(graph.initializer)


def emit_step(body, weights, scope, embeds, keys, values, head, rotary=None):
    shared = {weight.name: weight.name for weight in weights}
    shared.update(inputs_embeds=embeds, past_keys=keys, past_values=values, selected_head=head)
    if rotary is not None:
        shared.update(zip(ROTARY_OUTPUTS, (tensor.name for tensor in rotary)))
    nodes = []
    for original in body:
        node = onnx.NodeProto()
        node.CopyFrom(original)
        node.name = scope + original.name
        for index, name in enumerate(node.input):
            node.input[index] = shared.get(name, scope + name) if name else ""
        for index, name in enumerate(node.output):
            node.output[index] = scope + name
        nodes.append(node)
    logits, code = scope + "last_logits", scope + "code"
    nodes.extend([op("Gather", [scope + "logits", "last_token"], logits, axis=1),
                  op("ArgMax", [logits], code, axis=-1, keepdims=0, select_last_index=0)])
    return nodes, (scope + "present_keys", scope + "present_values", logits, code)


def cache_shape(length):
    return [5, 1, 8, length, 128]


def save_graph(graph, target):
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    atomic_write(target, model.SerializeToString())
    onnx.checker.check_model(str(target))
    return target


def fixed_heads(packed_head, steps):
    head_data = {row.key: row.value for row in packed_head.external_data}
    size = VOCAB * WIDTH * 4
    if list(packed_head.dims) != [STEPS, VOCAB, WIDTH] or int(head_data["length"]) != STEPS * size:
        raise ValueError("Unexpected LM head weights")
    return [external(f"head_{step}", [VOCAB, WIDTH], head_data["location"],
                     int(head_data["offset"]) + step * size, size) for step in steps]


def fixed_rotary_tables(source):
    body, weights = step_model(source)
    producers = {name: node for node in body for name in node.output}
    needed = set()
    pending = list(ROTARY_OUTPUTS)
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            if name in producers:
                pending.extend(inp for inp in producers[name].input if inp)
    constants = [weight for weight in weights if weight.name in needed]
    roots = needed.difference(producers, (tensor.name for tensor in constants))
    if roots != {"inputs_embeds", "past_keys"} or constants:
        raise ValueError("Unexpected dependencies in the pinned RoPE subgraph")
    graph = h.make_graph([node for node in body if needed.intersection(node.output)], "FixedCodebookRoPE", [
        value("inputs_embeds", T.FLOAT, [1, None, WIDTH]), value("past_keys", T.FLOAT, CACHE),
    ], [value(name, T.FLOAT, [1, None, 128]) for name in ROTARY_OUTPUTS])
    tables = []
    with TemporaryDirectory() as temp:
        path = save_graph(graph, Path(temp) / "rotary.onnx")
        session = make_session(path)
        for step in range(STEPS):
            cache_len, tokens = (0, 2) if step == 0 else (step + 1, 1)
            feed = {"inputs_embeds": np.zeros([1, tokens, WIDTH], np.float32),
                    "past_keys": np.zeros(cache_shape(cache_len), np.float32)}
            tables.append([numpy_helper.from_array(array, f"rope_{step}_{index}")
                           for index, array in enumerate(session.run(list(ROTARY_OUTPUTS), feed))])
    return tables


def build_static(source: Path, first: int, stop: int, *, rotary=None) -> Path:
    if not 0 <= first < stop <= STEPS:
        raise ValueError("Invalid residual codebook interval")
    body, weights = step_model(source)
    if rotary is not None:
        body = [node for node in body if not node.name.startswith(ROTARY) and "onnx::Expand_145" not in node.output]
    packed_head = next(weight for weight in weights if weight.name == "lm_head_weights")
    weights.remove(packed_head)
    constants = [init("last_token", -1), init("axis0", [0]), init("axis1", [1])]
    if first == 0:
        inputs = [value("prefix_embeds", T.FLOAT, [1, 2, WIDTH])]
        constants.append(init("empty_cache", np.empty(cache_shape(0), dtype=np.float32), np.float32))
        keys = values = "empty_cache"
        code = None
    else:
        inputs = [value("previous_code", T.INT64, [1]),
                  value("past_keys", T.FLOAT, cache_shape(first + 1)),
                  value("past_values", T.FLOAT, cache_shape(first + 1))]
        code, keys, values = "previous_code", "past_keys", "past_values"
    nodes, code_rows, logits_rows = [], [], []
    for step in range(first, stop):
        scope = "prefill/" if step == 0 else f"decode{step}/"
        if step == 0:
            embeds = "prefix_embeds"
        else:
            size = VOCAB * WIDTH * 4
            table = external(f"embed_{step - 1}", [VOCAB, WIDTH], "cp_greedy_embeddings.data",
                             (step - 1) * size, size)
            constants.append(table)
            embeds = scope + "embed"
            nodes.extend([op("Gather", [table.name, code], scope + "row"),
                          op("Unsqueeze", [scope + "row", "axis1"], embeds)])
        rotary_inputs = rotary[step] if rotary is not None else None
        if rotary_inputs:
            constants.extend(rotary_inputs)
        stage, (keys, values, logits, code) = emit_step(
            body, weights, scope, embeds, keys, values, f"head_{step}", rotary_inputs,
        )
        nodes.extend(stage)
        code_rows.append(scope + "scan_code")
        logits_rows.append(scope + "scan_logits")
        nodes.extend([op("Unsqueeze", [logits, "axis0"], logits_rows[-1]),
                      op("Unsqueeze", [code, "axis0"], code_rows[-1])])
    nodes.extend(frame_outputs(code_rows, logits_rows, keys, values))
    count = stop - first
    graph = h.make_graph(nodes, "Qwen3TTSGreedyStatic", inputs, [
        value("codes", T.INT64, [1, count]), value("frame_logits", T.FLOAT, [count, 1, VOCAB]),
        value("final_keys", T.FLOAT, cache_shape(stop + 1)), value("final_values", T.FLOAT, cache_shape(stop + 1)),
    ], initializer=constants + fixed_heads(packed_head, range(first, stop)) + weights)
    name = "cp_greedy_unrolled" if (first, stop) == (0, STEPS) else f"cp_greedy_steps_{first + 1:02d}_{stop:02d}"
    if rotary is not None:
        name += "_rope"
    return save_graph(graph, source.with_name(name + ".onnx"))


def frame_outputs(code_rows, logits_rows, keys, values):
    return [op("Concat", code_rows, "time_major_codes", axis=0),
            op("Transpose", ["time_major_codes"], "codes", perm=[1, 0]),
            op("Concat", logits_rows, "frame_logits", axis=0),
            op("Identity", [keys], "final_keys"), op("Identity", [values], "final_values")]


def build_loop(source: Path, embeddings: np.ndarray) -> Path:
    body, weights = step_model(source)
    packed_head = next(weight for weight in weights if weight.name == "lm_head_weights")
    empty = np.empty([5, 1, 8, 0, 128], dtype=np.float32)
    constants = [init("empty_cache", empty, np.float32), init("last_token", -1),
                 init("axis0", [0]), init("axis1", [1])]
    tables = [external("embed_tables", list(embeddings.shape), "cp_greedy_embeddings.data", 0, embeddings.nbytes)]
    nodes, (keys, values, logits, code) = emit_step(
        body, weights, "prefill/", "prefix_embeds", "empty_cache", "empty_cache", "head_0",
    )
    logits_rows, code_rows = ["first_logits"], ["first_code"]
    nodes += [op("Unsqueeze", [logits, "axis0"], "first_logits"), op("Unsqueeze", [code, "axis0"], "first_code")]

    constants += [init("decode_count", STEPS - 1), init("loop_true", True, np.bool_), init("one", 1)]
    prelude = [
        op("Unsqueeze", ["iteration", "axis0"], "embed_index"),
        op("Concat", ["embed_index", "last_code"], "pair", axis=0),
        op("Unsqueeze", ["pair", "axis0"], "lookup"),
        op("GatherND", ["embed_tables", "lookup"], "embed_row"),
        op("Unsqueeze", ["embed_row", "axis1"], "decode_embed"),
        op("Add", ["iteration", "one"], "head_index"),
        op("Gather", ["lm_head_weights", "head_index"], "loop_head"),
    ]
    steps, (new_keys, new_values, new_logits, new_code) = emit_step(
        body, weights, "loop/", "decode_embed", "loop_keys", "loop_values", "loop_head",
    )
    steps += [op("Identity", ["continue"], "next_condition"), op("Identity", [new_code], "scanned_code")]
    loop_body = h.make_graph(prelude + steps, "GreedyDecodeBody", [
        value("iteration", T.INT64, []), value("continue", T.BOOL, []), value("last_code", T.INT64, [1]),
        value("loop_keys", T.FLOAT, CACHE), value("loop_values", T.FLOAT, CACHE),
    ], [
        value("next_condition", T.BOOL, []), value(new_code, T.INT64, [1]),
        value(new_keys, T.FLOAT, CACHE), value(new_values, T.FLOAT, CACHE),
        value("scanned_code", T.INT64, [1]), value(new_logits, T.FLOAT, [1, VOCAB]),
    ])
    keys, values = "loop_final_keys", "loop_final_values"
    nodes.append(h.make_node("Loop", ["decode_count", "loop_true", code, "prefill/present_keys", "prefill/present_values"],
                             ["loop_final_code", keys, values, "remaining_codes", "remaining_logits"],
                             name="GreedyDecode", body=loop_body))
    logits_rows.append("remaining_logits")
    code_rows.append("remaining_codes")
    nodes += frame_outputs(code_rows, logits_rows, keys, values)
    graph = h.make_graph(nodes, "Qwen3TTSGreedyFrame", [value("prefix_embeds", T.FLOAT, [1, 2, WIDTH])], [
        value("codes", T.INT64, [1, STEPS]), value("frame_logits", T.FLOAT, [STEPS, 1, VOCAB]),
        value("final_keys", T.FLOAT, [5, 1, 8, 16, 128]), value("final_values", T.FLOAT, [5, 1, 8, 16, 128]),
    ], initializer=constants + tables + fixed_heads(packed_head, [0]) + weights)
    return save_graph(graph, source.with_name("cp_greedy_loop.onnx"))


def host_frame(session, prefix, embeddings):
    keys = values = np.empty((5, 1, 8, 0, 128), dtype=np.float32)
    logits_rows, codes = [], []
    embeds = prefix
    runtime_ns = 0
    for step in range(STEPS):
        feed = {"inputs_embeds": embeds, "generation_steps": np.array([step], dtype=np.int64),
                "past_keys": keys, "past_values": values}
        start = time.perf_counter_ns()
        logits, keys, values = session.run(None, feed)
        runtime_ns += time.perf_counter_ns() - start
        logits = logits[:, -1, :]
        code = np.argmax(logits, axis=-1)
        logits_rows.append(logits)
        codes.append(code)
        if step < STEPS - 1:
            embeds = embeddings[step, code][:, None, :]
    return [np.stack(codes, axis=1), np.stack(logits_rows), keys, values], runtime_ns


def grouped_frame(sessions, prefix):
    feed = {"prefix_embeds": prefix}
    codes, logits = [], []
    for session in sessions:
        group_codes, group_logits, keys, values = session.run(OUTPUTS, feed)
        codes.append(group_codes)
        logits.append(group_logits)
        feed = {"previous_code": group_codes[:, -1], "past_keys": keys, "past_values": values}
    return [np.concatenate(codes, axis=1), np.concatenate(logits), keys, values]


def open_variant(variant, paths, embeddings):
    sessions = [make_session(path, low_memory=True) for path in paths]
    if variant == "host":
        return lambda prefix: host_frame(sessions[0], prefix, embeddings)
    if len(sessions) > 1:
        return lambda prefix: (grouped_frame(sessions, prefix), None)
    return lambda prefix: (sessions[0].run(OUTPUTS, {"prefix_embeds": prefix}), None)


def validate(reference, actual, *, atol=1e-5):
    result = output_error(dict(zip(OUTPUTS, reference)), dict(zip(OUTPUTS, actual)), atol=atol)
    logits = reference[1]
    top = np.partition(logits, -2, axis=-1)[..., -2:]
    result.update(equal_codes=int(np.count_nonzero(reference[0] == actual[0])),
                  min_top2_margin=float(np.min(top[..., 1] - top[..., 0])))
    return result


def summary(samples):
    p50, p95 = np.percentile(samples, [50, 95])
    return {"p50_ms": float(p50), "p95_ms": float(p95), "samples_ms": samples}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mirror", action="store_true")
    cli.add_argument("--prefixes", type=Path, help="FP32 Talker hidden/codec-0 prefixes in a [N,1,2,1024] .npy")
    cli.add_argument("--cases", type=int, default=12)
    cli.add_argument("--repeats", type=int, default=20)
    cli.add_argument("--layouts", nargs="+", choices=("loop", "unrolled", "grouped", "grouped-rope"),
                     default=("loop", "unrolled"))
    args = cli.parse_args()
    if not (2 <= args.cases <= 128 and 2 <= args.repeats <= 200):
        cli.error("Expected 2–128 validation cases and 2–200 timing repeats")
    core = Core()
    folder = core.inbox / "qwen3-tts-0.6b"
    host = "hf-mirror.com" if args.mirror else "huggingface.co"
    fetch(folder, host)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: fetch(folder, host, dict([item])), EMBEDDING_FILES.items()))
    embeddings = np.stack([np.load(folder / name, allow_pickle=False) for name in EMBEDDING_FILES])
    if embeddings.shape != (STEPS - 1, VOCAB, WIDTH) or embeddings.dtype != np.float32:
        raise ValueError("Unexpected codec embedding shape or dtype")
    source = folder / "code_predictor.onnx"
    atomic_write(source.with_name("cp_greedy_embeddings.data"), embeddings.tobytes())
    models = {}
    for layout in dict.fromkeys(args.layouts):
        if layout == "loop":
            models[layout] = [build_loop(source, embeddings)]
        elif layout == "unrolled":
            models[layout] = [build_static(source, 0, STEPS)]
        else:
            rotary = fixed_rotary_tables(source) if layout == "grouped-rope" else None
            models[layout] = [build_static(source, first, first + GROUP_SIZE, rotary=rotary)
                              for first in range(0, STEPS, GROUP_SIZE)]
    print("Built", ", ".join(models), flush=True)
    if args.prefixes:
        prefixes = np.load(args.prefixes, allow_pickle=False)
        if (prefixes.ndim != 4 or prefixes.shape[1:] != (1, 2, WIDTH) or not 1 <= len(prefixes) <= 128
                or prefixes.dtype != np.float32 or not np.isfinite(prefixes).all()):
            cli.error("--prefixes expects 1–128 finite FP32 prefixes of shape [N,1,2,1024]")
        input_origin = "Locally supplied two-vector prefixes"
    else:
        rng = np.random.default_rng(47)
        prefixes = np.stack([rng.normal(0, scale, [1, 2, WIDTH]).astype(np.float32)
                             for scale in np.resize([.04, .1, .25, .5], args.cases)])
        input_origin = "Deterministic synthetic two-vector prefixes; real pinned predictor weights and codec embeddings"
    validation, references = {}, []
    timing = {variant: [] for variant in ("host", "host_calls", "host_glue", *models)}
    variants = {"host": [source], **models}
    # Keep only the sessions for the active variant resident.
    for block, schedule in enumerate((variants, reversed(variants))):
        for variant in schedule:
            run = open_variant(variant, variants[variant], embeddings)
            if block == 0:
                if variant == "host":
                    references = [run(prefix)[0] for prefix in prefixes]
                else:
                    validation[variant] = [
                        validate(expected, run(prefix)[0])
                        for expected, prefix in zip(references, prefixes)
                    ]
            sample_indices = range(args.repeats // 2 * block, args.repeats // 2 if block == 0 else args.repeats)
            for index in [*range(-3, 0), *sample_indices]:
                prefix = prefixes[index % len(prefixes)]
                start = time.perf_counter_ns()
                _, call_ns = run(prefix)
                elapsed = time.perf_counter_ns() - start
                if index >= 0:
                    timing[variant].append(elapsed / 1e6)
                    if variant == "host":
                        timing["host_calls"].append(call_ns / 1e6)
                        timing["host_glue"].append((elapsed - call_ns) / 1e6)
            del run
            print(f"Block {block + 1}: {variant}", flush=True)
    print(f"Compared {len(prefixes)} frames × {STEPS} codes", flush=True)
    experiment = "greedy-rope" if "grouped-rope" in models else "greedy-grouped" if "grouped" in models else "greedy-frame"
    work = core.root / "qwen3-tts-0.6b" / experiment
    work.mkdir(parents=True, exist_ok=True)
    np.save(work / "prefixes.npy", prefixes)
    results = {"source_sha256": FILES, "embedding_sha256": EMBEDDING_FILES,
               "paths": {name: [str(path) for path in paths] if len(paths) > 1 else str(paths[0])
                         for name, paths in models.items()},
               "calls_per_frame": {"host": STEPS, **{name: len(paths) for name, paths in models.items()}},
               "input_origin": input_origin,
               "provider": "CPUExecutionProvider", "threads": 1, "optimization": "ORT_DISABLE_ALL",
               "cpu_prepacking": False, "cpu_mem_arena": False, "mem_pattern": False,
               "measurement": "Forward and reverse blocks, sessions resident per variant, three warmup frames per variant/block",
               "oracle_codes": [expected[0][0].tolist() for expected in references],
               "validation": validation, "timing": {name: summary(samples) for name, samples in timing.items()}}
    atomic_write(work / "results.json", encode(results))
    print(work / "results.json")
    if not all(row["passed"] for rows in validation.values() for row in rows):
        raise SystemExit("Greedy graph failed numerical validation; inspect results.json")


if __name__ == "__main__":
    main()
