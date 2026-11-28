"""Time a compiled DLC on SM6650 and report per-inference host and accelerator cost."""

import argparse
import csv
import shlex
from pathlib import Path

from htp_insight.android import AndroidRunner, TEMP_PATH
import numpy as np

from htp_insight.core import atomic_write, encode


def parse_profile(path):
    """Collect NETRUN execute spans and the backend breakdown from profile.csv."""
    lines = path.read_text().splitlines()
    header = next(index for index, line in enumerate(lines) if line.startswith("Msg Timestamp"))
    rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(lines[header:])]
    totals, backend = [], {}
    for row in rows:
        if row.get("Message") != "EXECUTE":
            continue
        value = int(row["Time"])
        if row.get("Event Level") == "ROOT" and row.get("Timing Source") == "NETRUN":
            totals.append(value)
        elif row.get("Event Level") == "ROOT":
            backend.setdefault(row.get("Event Identifier"), []).append(value)
    return totals, {name: values for name, values in backend.items()}


def summarise(samples):
    ordered = sorted(samples)
    return {"count": len(ordered), "min_us": ordered[0], "p50_us": ordered[len(ordered) // 2],
            "p95_us": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], "max_us": ordered[-1],
            "samples_us": ordered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--adb", default=str(Path.home() / "Library/Android/sdk/platform-tools/adb"))
    parser.add_argument("--serial")
    parser.add_argument("--dlc", type=Path, required=True)
    parser.add_argument("--inputs", nargs="+", required=True, help="name=path raw tensors")
    parser.add_argument("--input-list", type=Path, help="Repeat this input file for every inference")
    parser.add_argument("--inferences", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outputs", nargs="*", default=[], help="Output tensors to read back and check")
    parser.add_argument("--expect", type=Path, help="NPZ of expected outputs for the first sample")
    args = parser.parse_args()
    if not 2 <= args.inferences <= 200:
        parser.error("--inferences must be 2..200")
    files = {}
    for item in args.inputs:
        name, path = item.split("=", 1)
        files[name] = Path(path)
    runner = AndroidRunner(args.adb, args.serial, args.sdk, "v73", 180)
    if runner.adb(["get-state"]) != "device" or runner.shell(["getprop", "rocm.soc.model"] if False else ["getprop", "ro.soc.model"]) != "SM6650":
        raise SystemExit("Expected the authorized SM6650 device")
    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise SystemExit("ADB returned an unexpected directory")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        line = " ".join(f"{name}:={remote}/{path.name}" for name, path in files.items())
        atomic_write(args.output / "input-list.txt", ((line + "\n") * args.inferences).encode())
        for file in [*runner.tools("basic", True), args.dlc, args.output / "input-list.txt", *files.values()]:
            runner.adb(["push", str(file), f"{remote}/{file.name}"])
        runner.shell(["chmod", "755", f"{remote}/qnn-net-run", f"{remote}/qnn-profile-viewer"])
        env = ["env", f"LD_LIBRARY_PATH={remote}:/vendor/lib64",
               f"ADSP_LIBRARY_PATH={remote};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"]
        prefix = f"cd {shlex.quote(remote)} && "
        command = [*env, "./qnn-net-run", "--model", "./libQnnModelDlc.so", "--dlc_path", args.dlc.name,
                   "--backend", "./libQnnHtp.so", "--input_list", "input-list.txt", "--output_dir", "result",
                   "--num_inferences", str(args.inferences), "--keep_num_outputs", "1",
                   "--output_data_type", "float_only", "--profiling_level", "basic",
                   "--log_level", "error"]
        runner.adb(["shell", prefix + shlex.join(command)], args.output / "device.log")
        viewer = [*env, "./qnn-profile-viewer", "--input_log", "./result/qnn-profiling-data_0.log",
                  "--output", "./result/profile.csv"]
        runner.adb(["shell", prefix + shlex.join(viewer)], args.output / "viewer.log")
        runner.adb(["pull", f"{remote}/result/profile.csv", str(args.output / "profile.csv")], args.output / "pull.log")
        if args.outputs:
            runner.adb(["pull", f"{remote}/result/.", str(args.output)], args.output / "pull.log")
    finally:
        runner.shell(["rm", "-rf", remote])
    checked = {}
    if args.outputs:
        folder = args.output / "Result_0"
        expected = np.load(args.expect, allow_pickle=False) if args.expect else None
        for name in args.outputs:
            values = np.fromfile(folder / f"{name}.raw", dtype="<f4")
            entry = {"values": values.tolist() if values.size <= 8 else None, "size": int(values.size)}
            if expected is not None and name in expected.files:
                want = np.asarray(expected[name]).reshape((len(expected[name]), -1))[0]
                entry["expected"] = want.tolist() if values.size <= 8 else None
                entry["equal"] = bool(values.size == want.size and np.array_equal(values, want.astype(np.float32)))
                if values.size > 8:
                    entry["mean_abs"] = float(np.mean(np.abs(values.astype(np.float64) - want)))
            checked[name] = entry
    totals, backend = parse_profile(args.output / "profile.csv")
    if not totals:
        raise SystemExit("The device log holds no execute spans")
    summary = {"dlc": str(args.dlc), "inferences": args.inferences, "execute": summarise(totals),
               "backend": {name: summarise(values) for name, values in backend.items()},
               **({"outputs": checked} if checked else {})}
    atomic_write(args.output / "timing.json", encode(summary))
    print(f"{args.dlc.name}: {summary['execute']['p50_us']} us p50, {summary['execute']['p95_us']} us p95 "
          f"({args.inferences} inferences)")
    for name, values in summary["backend"].items():
        print(f"  {name}: {values['p50_us']} us p50")


if __name__ == "__main__":
    main()
