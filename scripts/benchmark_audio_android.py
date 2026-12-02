"""Run the audio examples end-to-end on an Android device and collect timings."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from htp_insight.android import AndroidRunner, TEMP_PATH
from htp_insight.core import atomic_write, digest_file, encode
from examples.audio_htp.features import read_audio, smart_turn_features, zipformer_features


def stats(values):
    values = sorted(float(value) for value in values)
    if not values:
        return None
    return {"count": len(values), "p50_us": values[len(values) // 2],
            "p95_us": values[min(len(values) - 1, int(len(values) * 0.95))],
            "mean_us": mean(values)}


def build(args):
    ndk = args.ndk or os.getenv("ANDROID_NDK_ROOT")
    if not ndk:
        raise SystemExit("Set --ndk or ANDROID_NDK_ROOT to build the benchmark")
    compiler = Path(ndk) / "toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android24-clang++"
    if not compiler.exists():
        compiler = Path(ndk) / "toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++"
    args.output.mkdir(parents=True, exist_ok=True)
    command = [
        str(compiler), "-O2", "-std=c++17", "-static-libstdc++",
        f"-I{args.sdk / 'include/QNN'}", f"-I{args.ort_lib.parent.parent / 'headers'}",
        str(ROOT / "examples/audio_htp/android_audio_bench.cpp"),
        f"-L{args.sdk / 'lib/aarch64-android'}", f"-L{args.ort_lib.parent}",
        "-lQnnSystem", "-lonnxruntime", "-ldl", "-o", str(args.executable),
    ]
    subprocess.run(command, check=True)


def prepare(args):
    work = args.output / "staging"
    features = work / "features"
    features.mkdir(parents=True, exist_ok=True)
    manifest = []
    feature_us = {}
    audio_s = {}
    if args.example == "smart_turn":
        samples = json.loads(args.labels.read_text()) if args.labels else [
            {"file": wav, "id": wav, "endpoint_bool": None} for wav in args.wav]
        if not samples:
            raise SystemExit("Smart Turn needs --labels or --wav")
        for index, sample in enumerate(samples):
            audio = read_audio(args.audio / sample["file"])
            start = perf_counter()
            values = smart_turn_features(audio)
            feature_us[sample["file"]] = (perf_counter() - start) * 1e6
            audio_s[sample["file"]] = len(audio) / 16000
            name = f"{index:03d}.f32"
            values.astype("<f4").tofile(features / name)
            manifest.append(f"{sample['file']}\t{name}\t{audio_s[sample['file']]:.6f}")
        expected = {sample["file"]: sample.get("endpoint_bool") for sample in samples}
    else:
        if not args.wav:
            raise SystemExit("Zipformer needs --wav")
        for index, filename in enumerate(args.wav):
            audio = read_audio(args.audio / filename)
            start = perf_counter()
            values = zipformer_features(audio)
            feature_us[filename] = (perf_counter() - start) * 1e6
            audio_s[filename] = len(audio) / 16000
            name = f"{index:03d}.f32"
            values.astype("<f4").tofile(features / name)
            manifest.append(f"{filename}\t{name}\t{audio_s[filename]:.6f}")
        expected = json.loads(args.labels.read_text()) if args.labels else {}
    (work / "manifest.tsv").write_text("\n".join(manifest) + "\n")
    return work, manifest, feature_us, audio_s, expected


def upload(runner, source, remote):
    runner.shell(["mkdir", "-p", str(Path(remote).parent)])
    runner.adb(["push", str(source), str(remote)])


def run_device(args, work):
    runner = AndroidRunner(args.adb, args.serial, args.sdk, "v73", 300)
    if runner.adb(["get-state"]) != "device" or runner.shell(["getprop", "ro.soc.model"]) != "SM6650":
        raise SystemExit("Expected an authorized SM6650 Android device")
    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise RuntimeError("Unexpected device directory")
    try:
        upload(runner, args.executable, f"{remote}/android_audio_bench")
        upload(runner, work / "manifest.tsv", f"{remote}/manifest.tsv")
        for feature in sorted((work / "features").iterdir()):
            upload(runner, feature, f"{remote}/features/{feature.name}")
        for path in runner.tools("basic", False)[2:]:
            upload(runner, path, f"{remote}/{path.name}")
        upload(runner, args.ort_lib, f"{remote}/libonnxruntime.so")
        if args.example == "smart_turn":
            upload(runner, args.work / "model.onnx", f"{remote}/model.onnx")
            upload(runner, args.work / "aimet/context.bin", f"{remote}/context.bin")
            if args.cpu_int8:
                upload(runner, args.cpu_int8, f"{remote}/cpu_int8.onnx")
            model_args = ["--cpu", "model.onnx", "--htp", "context.bin"]
            if args.cpu_int8:
                model_args.extend(["--cpu-int8", "cpu_int8.onnx"])
            mode_args = ["smart_turn", *model_args]
        else:
            for graph in ("encoder", "decoder", "joiner"):
                upload(runner, args.work / graph / "model.onnx", f"{remote}/model/{graph}/model.onnx")
                upload(runner, args.work / graph / args.variant / "context.bin",
                       f"{remote}/model/{graph}/{args.variant}/context.bin")
            upload(runner, args.tokens, f"{remote}/tokens.txt")
            upload(runner, args.keywords, f"{remote}/keywords.txt")
            mode_args = ["zipformer", "--work", "model", "--variant", args.variant,
                         "--tokens", "tokens.txt", "--keywords", "keywords.txt"]
        runner.shell(["chmod", "755", f"{remote}/android_audio_bench"])
        command = [
            "env", "LD_LIBRARY_PATH=.:/vendor/lib64",
            "ADSP_LIBRARY_PATH=.:/vendor/lib/rfsa/adsp:/vendor/dsp/cdsp",
            f"./android_audio_bench", *mode_args,
            "--features", "features", "--manifest", "manifest.tsv",
            "--out", "out.tsv", "--repeats", str(args.repeats),
        ]
        runner.adb(["shell", f"cd {shlex.quote(remote)} && {shlex.join(command)}"])
        output = runner.adb(["shell", f"cat {shlex.quote(remote)}/out.tsv"])
        rows = []
        for line in output.splitlines():
            if not line or line.startswith("mode\t"):
                continue
            fields = line.split("\t")
            if len(fields) == 6:
                fields.append("")  # adb strips the trailing tab on an empty result
            if len(fields) != 7:
                print(f"skip malformed device row: {line!r}", file=sys.stderr)
                continue
            mode, filename, repeat, backend, device_us, graph_us, result = fields
            rows.append({"mode": mode, "file": filename, "repeat": int(repeat), "backend": backend,
                         "device_us": float(device_us), "graph_us": float(graph_us), "result": result})
        return rows, runner
    finally:
        runner.shell(["rm", "-rf", remote])


def report(args, rows, work, feature_us, audio_s, expected, runner):
    cases = []
    for row in rows:
        filename = row["file"]
        feature = feature_us[filename]
        cases.append({"file": filename, "repeat": row["repeat"], "backend": row["backend"],
                      "audio_s": audio_s[filename], "feature_us": feature,
                      "device_us": row["device_us"], "graph_us": row["graph_us"],
                      "pipeline_us": feature + row["device_us"], "result": row["result"]})
    backends = {}
    for backend in sorted({case["backend"] for case in cases}):
        selected = [case for case in cases if case["backend"] == backend]
        item = {
            "device_us": stats([case["device_us"] for case in selected]),
            "graph_us": stats([case["graph_us"] for case in selected]),
            "feature_us": stats([case["feature_us"] for case in selected]),
            "pipeline_us": stats([case["pipeline_us"] for case in selected]),
        }
        if args.example == "smart_turn":
            item["rtf"] = stats([case["pipeline_us"] / 8e6 for case in selected])
            item["correct"] = sum((float(case["result"]) > 0.5) == bool(expected[case["file"]])
                                  for case in selected if expected[case["file"]] is not None)
        else:
            item["rtf"] = stats([case["pipeline_us"] / (case["audio_s"] * 1e6) for case in selected])
            item["correct"] = sum((case["result"].split(";") if case["result"] else []) ==
                                  expected.get(case["file"], []) for case in selected)
            item["decode_us"] = stats([case["device_us"] - case["graph_us"] for case in selected])
        backends[backend] = item
    return {"example": args.example, "repeats": args.repeats, "audio_files": len(audio_s),
            "device": {"model": runner.shell(["getprop", "ro.product.model"]),
                       "soc": runner.shell(["getprop", "ro.soc.model"]),
                       "android": runner.shell(["getprop", "ro.build.version.release"]),
                       "hexagon": "v73"},
            "scope": "device_us is the full on-device loop for one audio file; graph_us is device graph execute; "
                     "feature_us is host extraction; pipeline_us = feature_us + device_us; RTF uses 8 s for Smart Turn "
                     "and the audio duration for Zipformer",
            "cases": cases, "backends": backends}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("smart_turn", "zipformer"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--ort-lib", type=Path, required=True)
    parser.add_argument("--executable", type=Path, default=ROOT / "runs/audio-htp/android_audio_bench")
    parser.add_argument("--ndk", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--cpu-int8", type=Path)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--keywords", type=Path)
    parser.add_argument("--wav", action="append", default=[])
    parser.add_argument("--variant", default="optimized")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--adb", default=os.getenv("ADB_BIN") or
                        str(Path.home() / "Library/Android/sdk/platform-tools/adb"))
    parser.add_argument("--serial", default=os.getenv("HTP_INSIGHT_ADB_SERIAL"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected positive --repeats")
    if args.build:
        build(args)
    if not args.executable.is_file():
        parser.error(f"Missing benchmark executable: {args.executable}")
    args.output.mkdir(parents=True, exist_ok=True)
    work, manifest, feature_us, audio_s, expected = prepare(args)
    rows, runner = run_device(args, work)
    result = report(args, rows, work, feature_us, audio_s, expected, runner)
    result["artifacts"] = {"executable": digest_file(args.executable)}
    hashes = {}
    if args.example == "smart_turn":
        hashes["cpu/model"] = digest_file(args.work / "model.onnx")
        hashes["htp/model"] = digest_file(args.work / "aimet/context.bin")
        if args.cpu_int8:
            hashes["cpu_int8/model"] = digest_file(args.cpu_int8)
    else:
        for graph in ("encoder", "decoder", "joiner"):
            hashes[f"cpu/{graph}"] = digest_file(args.work / graph / "model.onnx")
            hashes[f"htp/{graph}"] = digest_file(args.work / graph / args.variant / "context.bin")
    result["graph_sha256"] = hashes
    atomic_write(args.output / "report.json", encode(result))
    print(f"{args.example}: {result['audio_files']} audio files, {len(rows)} measurements")
    for backend, item in result["backends"].items():
        print(f"  {backend}: device p50 {item['device_us']['p50_us'] / 1000:.3f} ms, "
              f"pipeline p50 {item['pipeline_us']['p50_us'] / 1000:.3f} ms, "
              f"RTF {item['rtf']['p50_us']:.4f}")


if __name__ == "__main__":
    main()
