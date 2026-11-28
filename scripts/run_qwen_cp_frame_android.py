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


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
    arms = ("float_a", "lookup", "float_b") if mode == "paired" else (mode,)
    by_arm = {arm: [row for row in rows if row["arm"] == arm] for arm in arms}
    expected = [(cycle, i) for cycle in range(repeats) for i in range(case_count)]
    if len(rows) != len(arms) * len(expected):
        raise ValueError("Incorrect measured frame count")
    for arm, measured in by_arm.items():
        if [(int(row["cycle"]), int(row["case"])) for row in measured] != expected:
            raise ValueError(f"Missing or out-of-order measured frames for {arm}")
    for row in rows:
        if (len(row["codes"].split()) != sum(steps)
                or len(row["step_execute_us"].split()) != len(steps)):
            raise ValueError("Incorrect code or execution count")
        samples = [float(row[key]) for key in ("wall_us", "execute_us", "host_us")]
        if not np.isfinite(samples).all() or min(samples) < 0:
            raise ValueError("Invalid frame timing")
    timing = {arm: {key: {f"p{p}": float(np.percentile([float(row[key]) for row in measured], p))
                          for p in (50, 95)} for key in ("wall_us", "execute_us", "host_us")}
              for arm, measured in by_arm.items()}
    agreement = None
    if mode == "paired":
        reference = [row["codes"] for row in by_arm["float_a"]]
        agreement = {arm: sum(row["codes"] == code for row, code in zip(by_arm[arm], reference))
                     for arm in ("lookup", "float_b")}
    return timing, agreement


def acceptance(timing, agreement, frame_count):
    if agreement is None:
        return None
    first = timing["float_a"]["wall_us"]
    second = timing["float_b"]["wall_us"]
    lookup = timing["lookup"]["wall_us"]
    speedup = 1 - lookup["p50"] / first["p50"]
    aa = abs(first["p50"] - second["p50"]) / first["p50"]
    p95_delta = lookup["p95"] - min(first["p95"], second["p95"])
    exact = all(count == frame_count for count in agreement.values())
    return {"p50_reduction": speedup, "aa_p50_relative_delta": aa, "p95_delta_us": p95_delta,
            "exact_codes": exact, "passed": exact and speedup >= 0.05 and speedup > aa and p95_delta <= 0}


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
    cli.add_argument("--dlcs", type=Path, nargs="+", required=True, help="DLCs in execution order")
    cli.add_argument("--steps", type=int, nargs="+", required=True, help="Number of residual steps in each DLC")
    cli.add_argument("--kv-handoff", choices=("float", "lookup", "paired"), default="float",
                     help="Paired runs rotate reference A/A and lookup A/B on the same resident graphs")
    cli.add_argument("--warmup", type=int, default=1, help="Unmeasured passes over the prefix set")
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--timeout", type=int, default=900)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if (len(args.steps) != len(args.dlcs) or any(step < 1 for step in args.steps)
            or sum(args.steps) > STEPS or args.warmup < 0 or args.repeats < 1 or args.timeout < 1):
        cli.error("Provide positive graph lengths totaling up to 15 steps and valid repetition counts")
    if not all(path.is_file() for path in args.dlcs):
        cli.error("All DLCs must exist")
    args.output.mkdir(parents=True, exist_ok=True)
    case_count = pack_inputs(args)
    native = args.output / "cp-frame-runner"
    source = Path(__file__).with_name("qwen_cp_frame_runner.cpp")
    subprocess.run([str(args.compiler), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-static-libstdc++",
                    "-I", str(args.sdk / "include/QNN"), str(source), "-L", str(args.sdk / "lib/aarch64-android"),
                    "-lQnnSystem", "-ldl", "-o", str(native)], check=True)
    runner = AndroidRunner(args.adb, args.serial, args.sdk, "v73", args.timeout)
    if runner.adb(["get-state"]) != "device" or runner.shell(["getprop", "ro.soc.model"]) != "SM6650":
        raise SystemExit("Expected the authorized SM6650 device")
    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise SystemExit("ADB returned an unexpected directory")
    graphs = [f"graph-{i:02d}.dlc" for i in range(len(args.dlcs))]
    manifest = args.output / "graphs.txt"
    atomic_write(manifest, "".join(f"{steps} {graph}\n" for steps, graph in zip(args.steps, graphs)).encode())
    try:
        for path in [*runner.tools("basic", True)[2:], native, manifest,
                     args.output / "prefixes.raw", args.output / "masks.raw"]:
            runner.adb(["push", str(path), f"{remote}/{path.name}"])
        runner.adb(["push", str(args.embeddings), f"{remote}/embedding.raw"])
        for path, name in zip(args.dlcs, graphs):
            runner.adb(["push", str(path), f"{remote}/{name}"])
        runner.shell(["chmod", "755", f"{remote}/{native.name}"])
        command = ["env", f"LD_LIBRARY_PATH={remote}:/vendor/lib64",
                   f"ADSP_LIBRARY_PATH={remote};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp",
                   f"./{native.name}", manifest.name, "prefixes.raw", "masks.raw", "embedding.raw",
                   str(args.warmup), str(args.repeats), "frames.csv", args.kv_handoff]
        runner.shell(["sh", "-c", f"cd {shlex.quote(remote)} && {shlex.join(command)}"],
                     args.output / "device.log")
        runner.adb(["pull", f"{remote}/frames.csv", str(args.output / "frames.csv")], args.output / "pull.log")
    finally:
        runner.shell(["rm", "-rf", remote])
    timing, agreement = read_frames(args.output / "frames.csv", case_count, args.repeats, args.steps, args.kv_handoff)
    summary = {
        "device": "SM6650", "arch": "v73", "sdk": args.sdk.resolve().name,
        "inputs": {"origin": args.input_origin, "prefixes_sha256": digest(args.prefixes),
                   "masks_sha256": digest(args.masks), "embeddings_sha256": digest(args.embeddings)},
        "graphs": [{"path": str(path), "sha256": digest(path), "steps": steps}
                   for path, steps in zip(args.dlcs, args.steps)],
        "cases": case_count, "repeats": args.repeats, "warmup": args.warmup, "kv_handoff": args.kv_handoff,
        "timing": timing, "exact_frames_vs_float_a": agreement,
        "acceptance": acceptance(timing, agreement, case_count * args.repeats),
    }
    atomic_write(args.output / "summary.json", encode(summary))
    print(json.dumps(summary["timing"], indent=2))


if __name__ == "__main__":
    main()
