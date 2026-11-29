"""Compile and run the resident QNN Code Predictor benchmark on SM6650."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

import numpy as np

from htp_insight.android import AndroidRunner, TEMP_PATH
from htp_insight.core import atomic_write, encode
from scripts.fuse_qwen3_tts_cp import STEPS, VOCAB, WIDTH

PAIRS = {"paired": ("float_a", "lookup", "float_b"), "fused": ("lookup_a", "fused", "lookup_b"),
         "chain": ("lookup_a", "candidate_chain", "lookup_b")}
ADB_INTERRUPTED = ("failed to read copy response: EOF", "no devices/emulators found", "device offline")
MIN_P50_REDUCTION = 0.05


def transfer(runner, command, log=None):
    for attempt in range(4):
        try:
            return runner.adb(command, log)
        except RuntimeError as error:
            if attempt == 3 or not any(message in str(error) for message in ADB_INTERRUPTED):
                raise
            subprocess.run([*runner.command, "wait-for-device"], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, timeout=min(runner.timeout, 30), check=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compile_runner(compiler, sdk, native):
    source = Path(__file__).with_name("qwen_cp_frame_runner.cpp")
    subprocess.run([str(compiler), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-static-libstdc++",
                    "-I", str(sdk / "include/QNN"), str(source), "-L", str(sdk / "lib/aarch64-android"),
                    "-lQnnSystem", "-ldl", "-o", str(native)], check=True)


def sm6650_runner(adb, serial, sdk, timeout):
    runner = AndroidRunner(adb, serial, sdk, "v73", timeout)
    if runner.adb(["get-state"]) != "device" or runner.shell(["getprop", "ro.soc.model"]) != "SM6650":
        raise SystemExit("Expected the authorized SM6650 device")
    return runner


def frame_environment(remote):
    return ["env", f"LD_LIBRARY_PATH={remote}:/vendor/lib64",
            f"ADSP_LIBRARY_PATH={remote};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"]


def pack_inputs(args):
    prefixes = np.load(args.prefixes, allow_pickle=False)
    masks = np.load(args.masks, allow_pickle=False)
    if (prefixes.ndim != 4 or prefixes.shape[1:] != (1, 2, WIDTH) or len(prefixes) == 0
            or masks.shape != (5, 1, 1, 2, 2)):
        raise ValueError("Expected [N,1,2,1024] prefixes and [5,1,1,2,2] masks")
    if args.embeddings.stat().st_size != (STEPS - 1) * VOCAB * WIDTH * 4:
        raise ValueError("Unexpected residual embedding table size")
    for name, value in (("prefixes", prefixes), ("masks", masks)):
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {name}")
        atomic_write(args.output / f"{name}.raw", np.asarray(value, dtype="<f4").tobytes())
    return len(prefixes)


def read_frames(path, case_count, repeats, steps, mode):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    arms = PAIRS.get(mode, (mode,))
    by_arm = {arm: [row for row in rows if row["arm"] == arm] for arm in arms}
    expected = [(cycle, i) for cycle in range(repeats) for i in range(case_count)]
    if len(rows) != len(arms) * len(expected):
        raise ValueError("Incorrect measured frame count")
    for arm, measured in by_arm.items():
        if [(int(row["cycle"]), int(row["case"])) for row in measured] != expected:
            raise ValueError(f"Missing or out-of-order measured frames for {arm}")
    for row in rows:
        submissions = 1 if row["arm"] == "fused" else len(steps)
        if (len(row["codes"].split()) != sum(steps)
                or len(row["step_execute_us"].split()) != submissions):
            raise ValueError("Incorrect code or execution count")
        samples = [float(row[key]) for key in ("wall_us", "execute_us", "host_us")]
        if not np.isfinite(samples).all() or min(samples[:2]) <= 0 or samples[2] < 0:
            raise ValueError("Invalid frame timing")
    timing = {arm: {key: {f"p{p}": float(np.percentile([float(row[key]) for row in measured], p))
                          for p in (50, 95)} for key in ("wall_us", "execute_us", "host_us")}
              for arm, measured in by_arm.items()}
    agreement = None
    if mode in PAIRS:
        first, candidate, second = arms
        reference = [row["codes"] for row in by_arm[first]]
        agreement = {arm: sum(row["codes"] == code for row, code in zip(by_arm[arm], reference))
                     for arm in (candidate, second)}
    return timing, agreement


def acceptance(timing, agreement, frame_count, mode="paired"):
    if agreement is None:
        return None
    first_arm, candidate_arm, second_arm = PAIRS[mode]
    first = timing[first_arm]["wall_us"]
    second = timing[second_arm]["wall_us"]
    candidate = timing[candidate_arm]["wall_us"]
    speedup = 1 - candidate["p50"] / first["p50"]
    aa = abs(first["p50"] - second["p50"]) / first["p50"]
    p95_delta = candidate["p95"] - min(first["p95"], second["p95"])
    baseline_exact = agreement[second_arm] == frame_count
    precision_passed = baseline_exact and agreement[candidate_arm] == frame_count
    performance_passed = speedup >= MIN_P50_REDUCTION and speedup > aa and p95_delta <= 0
    return {"p50_reduction": speedup, "aa_p50_relative_delta": aa, "p95_delta_us": p95_delta,
            "min_p50_reduction": MIN_P50_REDUCTION, "baseline_exact": baseline_exact,
            "performance_passed": performance_passed, "precision_passed": precision_passed,
            "exact_codes": precision_passed, "passed": precision_passed and performance_passed}


def compare_codes(path, mode):
    reference, candidate, _ = PAIRS[mode]
    codes = {arm: [] for arm in (reference, candidate)}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] in codes:
                codes[row["arm"]].append([int(code) for code in row["codes"].split()])
    matches = np.asarray(codes[reference]) == np.asarray(codes[candidate])
    mismatched = []
    for index, row in enumerate(matches):
        bad = np.flatnonzero(~row)
        if len(bad):
            mismatched.append({"frame_index": index, "first_codebook": int(bad[0]) + 1, "codes_matching": int(row.sum())})
    return {"codes_matching": int(matches.sum()), "codes_total": matches.size,
            "matched_by_codebook": matches.sum(axis=0).tolist(), "mismatched_frames": mismatched}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sdk", type=Path, required=True)
    cli.add_argument("--compiler", type=Path, required=True, help="Android NDK aarch64 clang++ driver")
    cli.add_argument("--adb", default=os.environ.get("ADB_BIN", str(Path.home() / "Library/Android/sdk/platform-tools/adb")))
    cli.add_argument("--serial", default=os.environ.get("HTP_INSIGHT_ADB_SERIAL"))
    cli.add_argument("--prefixes", type=Path, required=True)
    cli.add_argument("--input-origin", required=True, help="Description of the Talker prefix source")
    cli.add_argument("--masks", type=Path, required=True)
    cli.add_argument("--embeddings", type=Path, required=True, help="Raw residual embedding tables")
    cli.add_argument("--dlcs", type=Path, nargs="+", required=True, help="DLCs or context binaries in execution order")
    cli.add_argument("--steps", type=int, nargs="+", required=True, help="Number of residual steps in each DLC")
    cli.add_argument("--kv-handoff", choices=("float", "lookup", "paired"), default="float",
                     help="Paired runs rotate reference A/A and lookup A/B on the same resident graphs")
    candidates = cli.add_mutually_exclusive_group()
    candidates.add_argument("--candidate", type=Path, help="One fused DLC or prepared context binary")
    candidates.add_argument("--candidate-dlcs", type=Path, nargs="+",
                            help="A second chain of DLCs or contexts matching --steps")
    cli.add_argument("--candidate-opt", type=int, choices=(2, 3), help="Override HTP graph finalization for the candidate")
    cli.add_argument("--baseline-opt", type=int, choices=(2, 3), help="Override HTP graph finalization for baseline graphs")
    cli.add_argument("--candidate-vtcm-mb", type=int, help="Request this many MiB of VTCM for the candidate")
    cli.add_argument("--candidate-hvx-threads", type=int, help="Request this many HVX threads for the candidate")
    cli.add_argument("--candidate-pin-weights", action="store_true", help="Enable candidate HTP weight pinning")
    cli.add_argument("--dump-buffers", action="store_true", help="Capture dequantized I/O in a separate untimed pass")
    cli.add_argument("--warmup", type=int, default=1, help="Unmeasured passes over the prefix set")
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--timeout", type=int, default=900)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if (len(args.steps) != len(args.dlcs) or any(step < 1 for step in args.steps)
            or sum(args.steps) > STEPS or args.warmup < 0 or args.repeats < 1 or args.timeout < 1):
        cli.error("Provide positive graph lengths totaling up to 15 steps and valid repetition counts")
    candidate_paths = args.candidate_dlcs or ([args.candidate] if args.candidate else [])
    if args.candidate_dlcs and len(args.candidate_dlcs) != len(args.steps):
        cli.error("Provide one candidate artifact per entry in --steps")
    if not all(path.is_file() for path in [*args.dlcs, *candidate_paths]):
        cli.error("All graph artifacts must exist")
    if any(path.suffix.lower() not in {".dlc", ".bin"} for path in [*args.dlcs, *candidate_paths]):
        cli.error("Graph artifacts must be .dlc or .bin")
    if args.baseline_opt and any(path.suffix.lower() == ".bin" for path in args.dlcs):
        cli.error("--baseline-opt applies to DLCs")
    parameters = {
        "BASELINE_OPT": args.baseline_opt, "CANDIDATE_VTCM_MB": args.candidate_vtcm_mb,
        "CANDIDATE_HVX_THREADS": args.candidate_hvx_threads, "CANDIDATE_PIN_WEIGHTS": int(args.candidate_pin_weights),
    }
    candidate_settings = args.candidate_opt or any(value for name, value in parameters.items() if name.startswith("CANDIDATE"))
    if not candidate_paths and candidate_settings:
        cli.error("Candidate settings require a candidate")
    if any(path.suffix.lower() == ".bin" for path in candidate_paths) and candidate_settings:
        cli.error("Candidate preparation flags apply to DLCs")
    if any(value is not None and value < 1 for value in (args.candidate_vtcm_mb, args.candidate_hvx_threads)):
        cli.error("VTCM size and HVX thread count must be positive")
    mode = args.kv_handoff
    if candidate_paths:
        mode = "chain" if args.candidate_dlcs else "fused"
    args.output.mkdir(parents=True, exist_ok=True)
    case_count = pack_inputs(args)
    native = args.output / "cp-frame-runner"
    compile_runner(args.compiler, args.sdk, native)
    runner = sm6650_runner(args.adb, args.serial, args.sdk, args.timeout)
    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise SystemExit("ADB returned an unexpected directory")
    graphs = [f"graph-{i:02d}{path.suffix.lower()}" for i, path in enumerate(args.dlcs)]
    candidate_names = [f"candidate-{i:02d}{path.suffix.lower()}" for i, path in enumerate(candidate_paths)]
    if args.candidate:
        candidate_names = [f"candidate{args.candidate.suffix.lower()}"]
    elif args.candidate_dlcs:
        uploaded = {path.resolve(): name for path, name in zip(args.dlcs, graphs)}
        candidate_names = [uploaded.get(path.resolve(), name) for path, name in zip(candidate_paths, candidate_names)]
    manifest = args.output / "graphs.txt"
    atomic_write(manifest, "".join(f"{steps} {graph}\n" for steps, graph in zip(args.steps, graphs)).encode())
    try:
        for path in [*runner.tools("basic", True)[2:], native, manifest,
                     args.output / "prefixes.raw", args.output / "masks.raw"]:
            transfer(runner, ["push", str(path), f"{remote}/{path.name}"])
        transfer(runner, ["push", str(args.embeddings), f"{remote}/embedding.raw"])
        for path, name in zip(args.dlcs, graphs):
            transfer(runner, ["push", str(path), f"{remote}/{name}"])
        for path, name in zip(candidate_paths, candidate_names):
            if name not in graphs:
                transfer(runner, ["push", str(path), f"{remote}/{name}"])
        if args.candidate_dlcs:
            candidate_manifest = args.output / "candidate-graphs.txt"
            atomic_write(candidate_manifest, "".join(f"{steps} {name}\n" for steps, name in zip(args.steps, candidate_names)).encode())
            transfer(runner, ["push", str(candidate_manifest), f"{remote}/{candidate_manifest.name}"])
        runner.shell(["chmod", "755", f"{remote}/{native.name}"])
        command = frame_environment(remote)
        command.extend(f"HTP_INSIGHT_CP_{name}={value}" for name, value in parameters.items() if value)
        if args.dump_buffers:
            runner.shell(["mkdir", f"{remote}/buffers"])
            command.append("HTP_INSIGHT_CP_DUMP_BUFFERS=1")
        command.extend([f"./{native.name}", manifest.name, "prefixes.raw", "masks.raw", "embedding.raw",
                        str(args.warmup), str(args.repeats), "frames.csv", mode])
        if candidate_paths:
            command.append("candidate-graphs.txt" if args.candidate_dlcs else candidate_names[0])
            if args.candidate_opt:
                command.append(str(args.candidate_opt))
        runner.shell(["sh", "-c", f"cd {shlex.quote(remote)} && {shlex.join(command)}"],
                     args.output / "device.log")
        transfer(runner, ["pull", f"{remote}/frames.csv", str(args.output / "frames.csv")], args.output / "pull.log")
        if args.dump_buffers:
            (args.output / "buffers").mkdir(exist_ok=True)
            transfer(runner, ["pull", f"{remote}/buffers/.", str(args.output / "buffers")], args.output / "buffers-pull.log")
    finally:
        try:
            runner.shell(["rm", "-rf", remote])
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            atomic_write(args.output / "cleanup.log", f"{error}\n".encode())
    timing, agreement = read_frames(args.output / "frames.csv", case_count, args.repeats, args.steps, mode)
    summary = {
        "device": "SM6650", "arch": "v73", "sdk": args.sdk.resolve().name,
        "inputs": {"origin": args.input_origin, "prefixes_sha256": digest(args.prefixes),
                   "masks_sha256": digest(args.masks), "embeddings_sha256": digest(args.embeddings)},
        "graphs": [{"path": str(path), "sha256": digest(path), "steps": steps}
                   for path, steps in zip(args.dlcs, args.steps)],
        "cases": case_count, "repeats": args.repeats, "warmup": args.warmup,
        "kv_handoff": "lookup" if candidate_paths else mode, "timing": timing,
        "baseline_htp_optimization": args.baseline_opt,
        "acceptance": acceptance(timing, agreement, case_count * args.repeats, mode),
    }
    if candidate_paths:
        config = {"htp_optimization": args.candidate_opt, "vtcm_mb": args.candidate_vtcm_mb,
                  "hvx_threads": args.candidate_hvx_threads, "pin_weights": args.candidate_pin_weights}
        if args.candidate_dlcs:
            summary["candidate_chain"] = {**config, "graphs": [
                {"path": str(path), "sha256": digest(path), "steps": steps}
                for path, steps in zip(candidate_paths, args.steps)
            ]}
        else:
            summary["candidate"] = {**config, "path": str(args.candidate), "sha256": digest(args.candidate), "steps": sum(args.steps)}
        summary["exact_frames_vs_lookup_a"] = agreement
        summary["numeric"] = compare_codes(args.output / "frames.csv", mode)
    else:
        summary["exact_frames_vs_float_a"] = agreement
    atomic_write(args.output / "summary.json", encode(summary))
    print(json.dumps(summary["timing"], indent=2))


if __name__ == "__main__":
    main()
