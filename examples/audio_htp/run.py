"""Compare resident Android ONNX CPU and HTP Context graphs on the same audio."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess

import numpy as np

from htp_insight.android import AndroidRunner, TEMP_PATH
from htp_insight.core import atomic_write, digest_file, encode

from .features import read_audio, smart_turn_features, zipformer_features
from .zipformer import detect, htp_feed, htp_outputs, keywords_from_file


class DeviceGraph:
    def __init__(self, command, log, stack):
        error = stack.enter_context(log.open("wb"))
        self.process = stack.enter_context(subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error))
        stack.callback(self.close)
        self.log = log
        self.inputs = self.metadata()
        self.outputs = self.metadata()
        self.samples = []

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)

    def metadata(self):
        header = self.process.stdout.readline().decode()
        if not header:
            raise RuntimeError(f"Could not load device graph. See {self.log}")
        tensors = {}
        for _ in range(int(header)):
            name, kind, *dimensions = self.process.stdout.readline().decode().split()
            tensors[name] = (np.dtype("<i8" if kind == "i" else "<f4"), tuple(map(int, dimensions)))
        return tensors

    def run(self, inputs):
        if set(inputs) != set(self.inputs):
            raise ValueError(f"Inputs {sorted(inputs)} do not match graph inputs {sorted(self.inputs)}")
        payload = bytearray(b"\x01")
        for name, (dtype, shape) in self.inputs.items():
            data = np.asarray(inputs[name], dtype=dtype, order="C")
            if data.shape != shape:
                raise ValueError(f"{name} shape {data.shape}, expected {shape}")
            payload.extend(data.tobytes())
        self.process.stdin.write(payload)
        self.process.stdin.flush()
        self.samples.append(struct.unpack("<d", self.read(8))[0])
        return {name: np.frombuffer(self.read(int(np.prod(shape)) * dtype.itemsize), dtype).reshape(shape)
                for name, (dtype, shape) in self.outputs.items()}

    def read(self, n):
        data = self.process.stdout.read(n)
        if len(data) != n:
            raise RuntimeError(f"Device graph returned {len(data)} of {n} bytes. See {self.log}")
        return data


@contextmanager
def device_graphs(runner, executable, ort_lib, work, files, threads):
    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise RuntimeError("Unexpected device directory")

    def upload(source, filename):
        runner.adb(["push", str(source), f"{remote}/{filename}"])

    try:
        upload(executable, "android_graph")
        upload(ort_lib, "libonnxruntime.so")
        for path in runner.tools("basic", False)[2:]:
            upload(path, path.name)
        runner.shell(["chmod", "755", f"{remote}/android_graph"])
        env = ["env", f"LD_LIBRARY_PATH={remote}:/vendor/lib64",
               f"ADSP_LIBRARY_PATH={remote};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"]
        with ExitStack() as stack:
            sessions = {}
            for (backend, name), path in files.items():
                filename = f"{backend}-{name}{path.suffix}"
                upload(path, filename)
                runtime = "htp" if backend == "htp" else "cpu"
                command = [*runner.command, "shell", "-T", shlex.join([
                    *env, f"{remote}/android_graph", runtime, f"{remote}/{filename}", str(threads)])]
                sessions[(backend, name)] = DeviceGraph(command, work / f"{backend}-{name}.log", stack)
            yield sessions
    finally:
        runner.shell(["rm", "-rf", remote])


def timing(values):
    return {"count": len(values), "p50_us": float(np.median(values)),
            "p95_us": float(np.quantile(values, 0.95)), "samples_us": values} if values else None


def smart_turn(sessions, directory, repeats, labels, wavs):
    samples = json.loads(labels.read_text()) if labels else [{"file": wav} for wav in wavs]
    features = [smart_turn_features(read_audio(directory / sample["file"])) for sample in samples]
    first = {"input_features": features[0]}
    for graph in sessions.values():
        for _ in range(10):
            graph.run(first)
        graph.samples.clear()
    backends = [name for name, _ in sessions]
    probabilities = {name: [] for name in backends}
    for round_index in range(repeats):
        for features_one in features:
            offset = round_index % len(backends)
            for backend in backends[offset:] + backends[:offset]:
                outputs = sessions[(backend, "model")].run({"input_features": features_one})
                if round_index == 0:
                    probabilities[backend].append(float(outputs["logits"].item()))
    cpu, htp = (np.asarray(probabilities[backend]) for backend in ("cpu", "htp"))
    error = abs(cpu - htp)
    result = {"cases": [{**sample, **{k: v[index] for k, v in probabilities.items()}}
                        for index, sample in enumerate(samples)],
              "mae": float(error.mean()), "max_abs": float(error.max()),
              "prediction_agreement": int(np.count_nonzero((cpu > 0.5) == (htp > 0.5)))}
    if labels:
        truth = np.asarray([sample["endpoint_bool"] for sample in samples])
        for backend, values in probabilities.items():
            result[backend + "_correct"] = int(np.count_nonzero((np.asarray(values) > 0.5) == truth))
    if "cpu_int8" in probabilities:
        int8 = np.asarray(probabilities["cpu_int8"])
        result["int8_mae"] = float(abs(cpu - int8).mean())
        result["int8_max_abs"] = float(abs(cpu - int8).max())
        result["int8_prediction_agreement"] = int(np.count_nonzero((cpu > 0.5) == (int8 > 0.5)))
    return result


def zipformer(sessions, directory, repeats, samples, tokens, keywords, labels, joiner_batch=1):
    cases = []
    vocabulary, unknown = keywords_from_file(tokens, keywords)
    shapes = {name: shape for name, (_, shape) in sessions[("cpu", "encoder")].inputs.items()}
    features = [(path, zipformer_features(read_audio(directory / path))) for path in samples]
    matching = {}
    paired_times = {}
    argmax_matches = 0
    argmax_count = 0

    def execute(backend, graph, feed):
        session = sessions[(backend, graph)]
        if backend == "cpu":
            return session.run(feed)
        inputs = htp_feed(graph, feed)
        padded = graph == "joiner" and joiner_batch > 1 and inputs["encoder_out"].shape[0] == 1
        if padded:
            inputs = {name: np.repeat(value, joiner_batch, axis=0) for name, value in inputs.items()}
        outputs = htp_outputs(graph, feed, session.run(inputs))
        return {name: value[:1] for name, value in outputs.items()} if padded else outputs

    for round_index in range(repeats + 1):
        for filename, frames in features:
            row = {"file": filename}
            for backend in (("cpu", "htp") if round_index % 2 == 0 else ("htp", "cpu")):
                batch = joiner_batch if backend == "htp" else 1
                row[backend] = detect(lambda graph, feed: execute(backend, graph, feed),
                                      shapes, frames, vocabulary, unknown, joiner_batch=batch)
            if round_index == 0:
                for session in sessions.values():
                    session.samples.clear()
            elif round_index == 1:
                cases.append(row)
    # Use identical CPU-generated inputs to compare numerical errors per graph.
    def replay(graph, feed):
        nonlocal argmax_matches, argmax_count
        cpu = sessions[("cpu", graph)]
        htp = sessions[("htp", graph)]
        reference = cpu.run(feed)
        candidate = execute("htp", graph, feed)
        paired_times.setdefault(f"cpu/{graph}", []).append(cpu.samples.pop())
        paired_times.setdefault(f"htp/{graph}", []).append(htp.samples.pop())
        if graph == "joiner":
            equal = reference["logit"].argmax(axis=-1) == candidate["logit"].argmax(axis=-1)
            argmax_count += equal.size
            argmax_matches += int(equal.sum())
        for name, result in reference.items():
            if result.shape != candidate[name].shape:
                raise ValueError(f"{graph}/{name} shape differs between CPU and HTP")
            error = np.abs(result.astype(np.float64) - candidate[name])
            summary = matching.setdefault(graph, {}).setdefault(name, {"max_abs": 0.0, "sum_abs": 0.0, "count": 0})
            summary["max_abs"] = max(summary["max_abs"], float(error.max()))
            summary["sum_abs"] += float(error.sum())
            summary["count"] += error.size
        return reference

    detect(replay, shapes, features[0][1], vocabulary, unknown)
    for outputs in matching.values():
        for result in outputs.values():
            result["mae"] = result.pop("sum_abs") / result["count"]
    summary = {"cases": cases, "sequence_agreement": sum(c["cpu"] == c["htp"] for c in cases),
               "matched_input_clip": samples[0], "matched_input_errors": matching,
               "matched_input_timing": {name: timing(samples) for name, samples in paired_times.items()},
               "joiner_argmax_agreement": {"matched": argmax_matches, "total": argmax_count},
               "joiner_batch": joiner_batch}
    if labels:
        expected = json.loads(labels.read_text())
        for case in cases:
            case["expected"] = expected[case["file"]]
        for backend in ("cpu", "htp"):
            summary[backend + "_exact_clips"] = sum(c[backend] == c["expected"] for c in cases)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("smart_turn", "zipformer"))
    parser.add_argument("work", type=Path, help="Prepared model directory")
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--ort-lib", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--cpu-int8", type=Path, help="Optional fixed-batch Smart Turn CPU INT8 ONNX")
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--keywords", type=Path)
    parser.add_argument("--wav", action="append", default=[])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--variant", help="Context subdirectory, defaults to aimet for Smart Turn and htp for Zipformer")
    parser.add_argument("--adb", default=os.getenv("ADB_BIN") or shutil.which("adb")
                        or str(Path.home() / "Library/Android/sdk/platform-tools/adb"))
    parser.add_argument("--serial", default=os.getenv("HTP_INSIGHT_ADB_SERIAL"))
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("Expected positive --repeats and --threads")
    if args.example == "smart_turn" and not (args.labels or args.wav):
        parser.error("Smart Turn needs --labels or at least one --wav")
    if args.cpu_int8 and args.example != "smart_turn":
        parser.error("--cpu-int8 is for Smart Turn")
    if args.example == "zipformer" and not (args.tokens and args.keywords and args.wav):
        parser.error("Zipformer needs --tokens, --keywords and at least one --wav")
    runner = AndroidRunner(args.adb, args.serial, args.sdk, "v73", 300)
    if runner.adb(["get-state"]) != "device" or runner.shell(["getprop", "ro.soc.model"]) != "SM6650":
        parser.error("Expected an authorized SM6650 Android device")
    args.output.mkdir(parents=True, exist_ok=True)
    variant = args.variant or ("aimet" if args.example == "smart_turn" else "htp")
    graph_names = ("model",) if args.example == "smart_turn" else ("encoder", "decoder", "joiner")
    files = {}
    for graph in graph_names:
        path = args.work if graph == "model" else args.work / graph
        files[("cpu", graph)] = path / "model.onnx"
        files[("htp", graph)] = path / variant / "context.bin"
    if args.cpu_int8:
        files[("cpu_int8", "model")] = args.cpu_int8
    artifacts = {f"{backend}/{name}": digest_file(path) for (backend, name), path in files.items()}
    joiner_batch = 1
    with device_graphs(runner, args.executable, args.ort_lib, args.output, files, args.threads) as sessions:
        if args.example == "zipformer":
            shape = sessions[("htp", "joiner")].inputs["encoder_out"][1]
            joiner_batch = int(shape[0]) if len(shape) == 2 else 1
        comparison = (smart_turn(sessions, args.audio, args.repeats, args.labels, args.wav) if args.example == "smart_turn"
                      else zipformer(sessions, args.audio, args.repeats, args.wav, args.tokens, args.keywords, args.labels,
                                     joiner_batch=joiner_batch))
        times = {f"{backend}/{name}": timing(session.samples) for (backend, name), session in sessions.items()}
    result = {"soc": "SM6650", "hexagon": "v73", "cpu_threads": args.threads, "graph_sha256": artifacts,
              "joiner_batch": joiner_batch,
              "timing_scope": "resident Android graph execute, preallocated I/O, no transfers or feature extraction",
              "timing": times, "accuracy": comparison}
    atomic_write(args.output / "report.json", encode(result))


if __name__ == "__main__":
    main()
