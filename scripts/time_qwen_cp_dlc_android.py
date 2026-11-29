"""Run a compiled Code Predictor DLC on SM6650 with per-inference inputs and timing."""

import argparse
import csv
import shlex
from pathlib import Path

import numpy as np

from htp_insight.android import AndroidRunner, TEMP_PATH
from htp_insight.core import atomic_write, encode


def parse_profile(path):
    lines = path.read_text().splitlines()
    header = next(index for index, line in enumerate(lines) if line.startswith("Msg Timestamp"))
    rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(lines[header:])]
    totals, backend = [], {}
    for row in rows:
        if row.get("Message") != "EXECUTE" or row.get("Unit of Measurement") != "US":
            continue
        value = int(row["Time"])
        if row.get("Timing Source") == "NETRUN" and row.get("Event Level") == "ROOT":
            totals.append(value)
        elif row.get("Event Level") == "ROOT":
            backend.setdefault(row["Event Identifier"], []).append(value)
    return totals, backend


def summarise(samples):
    ordered = sorted(samples)
    return {"count": len(ordered), "min_us": ordered[0], "p50_us": ordered[len(ordered) // 2],
            "p95_us": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], "max_us": ordered[-1],
            "samples_us": samples}


def read_outputs(folder, names, shapes):
    values = {}
    for name in names:
        flat = name.replace("//", "__").replace("/", "_").replace(".", "_")
        path = folder / f"{flat}.raw"
        if not path.is_file():
            path = folder / f"{name}.raw"
        data = np.fromfile(path, dtype="<f4")
        values[name] = data.reshape(shapes[name]) if shapes and name in shapes else data
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--adb", default=str(Path.home() / "Library/Android/sdk/platform-tools/adb"))
    parser.add_argument("--serial")
    parser.add_argument("--dlc", type=Path, required=True)
    parser.add_argument("--inputs", nargs="*", default=[], help="name=path raw tensors, repeated per inference")
    parser.add_argument("--feeds", type=Path, help="NPZ of named inputs, one inference per leading index")
    parser.add_argument("--inferences", type=int, default=20)
    parser.add_argument("--outputs", nargs="*", default=[], help="Output tensors to read back")
    parser.add_argument("--expect", type=Path, help="NPZ of expected outputs, indexed per inference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--perf", help="qnn-net-run --perf_profile value")
    parser.add_argument("--timeout", type=int, default=180, help="Seconds allowed for the on-device run")
    args = parser.parse_args()
    if bool(args.feeds) == bool(args.inputs):
        parser.error("Pass either --feeds or --inputs")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.feeds:
        data = np.load(args.feeds, allow_pickle=False)
        names = list(data.files)
        samples = len(data[names[0]])
        args.inferences = samples
        raws = {}
        for name in names:
            for index in range(samples):
                path = args.output / f"{name}-{index:03d}.raw"
                atomic_write(path, np.ascontiguousarray(data[name][index]).tobytes())
                raws[(name, index)] = path
    else:
        files = {}
        for item in args.inputs:
            name, path = item.split("=", 1)
            files[name] = Path(path)
        if not 2 <= args.inferences <= 200:
            parser.error("--inferences must be 2..200")
    runner = AndroidRunner(args.adb, args.serial, args.sdk, "v73", args.timeout)
    if runner.adb(["get-state"]) != "device" or runner.shell(["getprop", "ro.soc.model"]) != "SM6650":
        raise SystemExit("Expected the authorized SM6650 device")
    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise SystemExit("ADB returned an unexpected directory")
    try:
        if args.feeds:
            lines = [" ".join(f"{name}:={remote}/{raws[(name, index)].name}" for name in names)
                     for index in range(samples)]
        else:
            line = " ".join(f"{name}:={remote}/{path.name}" for name, path in files.items())
            lines = [line] * args.inferences
        atomic_write(args.output / "input-list.txt", ("\n".join(lines) + "\n").encode())
        uploads = [*runner.tools("basic", True), args.dlc, args.output / "input-list.txt"]
        uploads += list(raws.values()) if args.feeds else list(files.values())
        for file in uploads:
            runner.adb(["push", str(file), f"{remote}/{file.name}"])
        runner.shell(["chmod", "755", f"{remote}/qnn-net-run", f"{remote}/qnn-profile-viewer"])
        env = ["env", f"LD_LIBRARY_PATH={remote}:/vendor/lib64",
               f"ADSP_LIBRARY_PATH={remote};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"]
        prefix = f"cd {shlex.quote(remote)} && "
        command = [*env, "./qnn-net-run", "--model", "./libQnnModelDlc.so", "--dlc_path", args.dlc.name,
                   "--backend", "./libQnnHtp.so", "--input_list", "input-list.txt", "--output_dir", "result",
                   *(["--perf_profile", args.perf] if args.perf else []),
                   "--num_inferences", str(len(lines)), "--keep_num_outputs", str(len(lines)),
                   "--output_data_type", "float_only", "--profiling_level", "basic", "--log_level", "error"]
        runner.adb(["shell", prefix + shlex.join(command)], args.output / "device.log")
        viewer = [*env, "./qnn-profile-viewer", "--input_log", "./result/qnn-profiling-data_0.log",
                  "--output", "./result/profile.csv"]
        runner.adb(["shell", prefix + shlex.join(viewer)], args.output / "viewer.log")
        runner.adb(["pull", f"{remote}/result/.", str(args.output)], args.output / "pull.log")
    finally:
        runner.shell(["rm", "-rf", remote])
    totals, backend = parse_profile(args.output / "profile.csv")
    if not totals:
        raise SystemExit("The device log holds no execute spans")
    summary = {"dlc": str(args.dlc), "inferences": len(lines), "execute": summarise(totals),
               "backend": {name: summarise(values) for name, values in backend.items()}}
    if args.outputs:
        expected = np.load(args.expect, allow_pickle=False) if args.expect else None
        shapes = ({name: np.asarray(expected[name][0]).shape for name in expected.files}
                  if expected is not None else {})
        rows = []
        for index in range(len(lines)):
            folder = args.output / f"Result_{index}"
            actual = read_outputs(folder, args.outputs, {name: np.asarray(expected[name][index]).shape
                                                         for name in expected.files} if expected is not None else {})
            row = {}
            for name in args.outputs:
                value = actual[name]
                entry = {"shape": list(value.shape) if value.ndim else [value.size]}
                if expected is not None and name in expected.files:
                    want = np.asarray(expected[name][index]).astype(np.float64)
                    error = np.abs(value.astype(np.float64) - want)
                    entry.update(mean_abs=float(error.mean()), max_abs=float(error.max()))
                    if value.size == 1:
                        entry.update(value=int(value.reshape(-1)[0]) if np.isfinite(value).all() else None,
                                     expected=int(want.reshape(-1)[0]))
                row[name] = entry
            rows.append(row)
        summary["cases"] = rows
    atomic_write(args.output / "timing.json", encode(summary))
    print(f"{args.dlc.name}: {summary['execute']['p50_us']} us p50, {summary['execute']['p95_us']} us p95 "
          f"({len(lines)} inferences)")
    for name, values in summary["backend"].items():
        print(f"  {name}: {values['p50_us']} us p50")
    if args.outputs:
        for name in args.outputs:
            entries = [row[name] for row in summary["cases"]]
            if "mean_abs" in entries[0]:
                mean = float(np.mean([entry["mean_abs"] for entry in entries]))
                print(f"  {name}: mean abs {mean:.5f}")


if __name__ == "__main__":
    main()
