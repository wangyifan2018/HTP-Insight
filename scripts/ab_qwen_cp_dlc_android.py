"""Run two compiled DLCs alternately on SM6650 and compare their per-inference cost."""

import argparse
import csv
import shlex
from pathlib import Path

import numpy as np

from htp_insight.android import AndroidRunner, TEMP_PATH
from htp_insight.core import atomic_write, digest_file, encode


def parse_profile(path):
    lines = path.read_text().splitlines()
    header = next(index for index, line in enumerate(lines) if line.startswith("Msg Timestamp"))
    rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(lines[header:])]
    samples = [int(row["Time"]) for row in rows
               if row.get("Message") == "EXECUTE" and row.get("Timing Source") == "NETRUN"]
    if not samples or min(samples) <= 0:
        raise ValueError(f"Expected positive NETRUN execution samples in {path}")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--adb", default=str(Path.home() / "Library/Android/sdk/platform-tools/adb"))
    parser.add_argument("--serial")
    parser.add_argument("--dlc", type=Path, required=True)
    parser.add_argument("--dlc-b", type=Path, required=True)
    parser.add_argument("--feeds", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--inferences", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--perf-a", help="qnn-net-run --perf_profile value for arm a")
    parser.add_argument("--perf-b", help="qnn-net-run --perf_profile value for arm b")
    parser.add_argument("--htp-a", type=Path, help="HTP graph config JSON for arm a (vtcm_mb, O level)")
    parser.add_argument("--htp-b", type=Path, help="HTP graph config JSON for arm b")
    args = parser.parse_args()
    if min(args.rounds, args.inferences, args.timeout) < 1:
        parser.error("Rounds, inferences, and timeout must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.feeds, allow_pickle=False) as archive:
        data = dict(archive)
    names = list(data)
    lengths = {len(value) for value in data.values() if value.ndim}
    if (len(lengths) != 1 or any(not value.ndim for value in data.values()) or not next(iter(lengths))):
        parser.error("Expected nonempty feed tensors with a shared sample axis")
    if any(not name or ":=" in name or any(char.isspace() for char in name) for name in names):
        parser.error("Expected input tensor names supported by the QNN input list")
    samples = min(lengths.pop(), args.inferences)
    raws = {}
    for tensor_index, name in enumerate(names):
        for index in range(samples):
            path = args.output / f"input-{tensor_index}-{index:03d}.raw"
            atomic_write(path, np.ascontiguousarray(data[name][index]).tobytes())
            raws[(name, index)] = path
    runner = AndroidRunner(args.adb, args.serial, args.sdk, "v73", args.timeout)
    if runner.adb(["get-state"]) != "device" or runner.shell(["getprop", "ro.soc.model"]) != "SM6650":
        raise SystemExit("Expected the authorized SM6650 device")
    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise SystemExit("ADB returned an unexpected directory")
    lines = [" ".join(f"{name}:={remote}/{raws[(name, index)].name}" for name in names)
             for index in range(samples)]
    atomic_write(args.output / "input-list.txt", ("\n".join(lines) + "\n").encode())
    try:
        tools = runner.tools("linting" if (args.htp_a or args.htp_b) else "basic", True)
        arm_files = {"a": args.dlc, "b": args.dlc_b}
        for label, path in arm_files.items():
            runner.adb(["push", str(path), f"{remote}/arm-{label}.dlc"])
        uploads = [*tools, args.output / "input-list.txt", *raws.values()]
        configs = {}
        for label, path in (("a", args.htp_a), ("b", args.htp_b)):
            if path is None:
                continue
            htp = args.output / f"htp_{label}.json"
            atomic_write(htp, path.read_text().replace("{remote}", remote).encode())
            backend = args.output / f"backend_{label}.json"
            atomic_write(backend, encode({"backend_extensions": {
                "shared_library_path": f"{remote}/libQnnHtpNetRunExtensions.so",
                "config_file_path": f"{remote}/{htp.name}"}}))
            configs[label] = backend.name
            uploads.extend([htp, backend])
        for file in uploads:
            runner.adb(["push", str(file), f"{remote}/{file.name}"])
        runner.shell(["chmod", "755", f"{remote}/qnn-net-run", f"{remote}/qnn-profile-viewer"])
        env = ["env", f"LD_LIBRARY_PATH={remote}:/vendor/lib64",
               f"ADSP_LIBRARY_PATH={remote};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"]
        arms = [(label, f"arm-{label}.dlc") for label in arm_files]
        steps = []
        for round_index in range(args.rounds):
            # Alternate the order every round so a monotonic thermal drift hits both arms.
            order = arms if round_index % 2 == 0 else list(reversed(arms))
            perf = {"a": args.perf_a, "b": args.perf_b}
        for label, dlc in order:
                out = f"r{round_index}{label}"
                extra = f"--config_file {configs[label]} " if label in configs else ""
                if perf.get(label):
                    extra += f"--perf_profile {perf[label]} "
                steps.append(
                    f"mkdir -p {out} && ./qnn-net-run --model ./libQnnModelDlc.so --dlc_path {shlex.quote(dlc)} {extra}"
                    f"--backend ./libQnnHtp.so --input_list input-list.txt --output_dir {out} "
                    f"--num_inferences {samples} --keep_num_outputs 1 --output_data_type float_only "
                    f"--profiling_level basic --log_level error && "
                    f"./qnn-profile-viewer --input_log {out}/qnn-profiling-data_0.log --output {out}/profile.csv")
        command = [*env, "sh", "-c", shlex.join(["cd", remote]) + " && " + " && ".join(steps)]
        runner.adb(["shell", shlex.join(command)], args.output / "device.log")
        for round_index in range(args.rounds):
            for label, _ in arms:
                runner.adb(["pull", f"{remote}/r{round_index}{label}/profile.csv",
                            str(args.output / f"r{round_index}{label}.csv")], args.output / "pull.log")
    finally:
        runner.shell(["rm", "-rf", remote])
    report = {"a": str(args.dlc), "b": str(args.dlc_b), "samples_per_run": samples, "rounds": args.rounds,
              "method": "Interleaved, separate qnn-net-run processes",
              "sha256": {label: digest_file(path) for label, path in arm_files.items()}, "runs": {}}
    for round_index in range(args.rounds):
        for label in ("a", "b"):
            values = parse_profile(args.output / f"r{round_index}{label}.csv")
            if len(values) != samples:
                raise ValueError(f"Expected {samples} NETRUN samples for round {round_index}, arm {label}")
            steady = values[1:] or values
            report["runs"][f"r{round_index}{label}"] = {
                "samples_us": values, "steady_p50_us": float(np.median(steady)),
                "steady_mean_us": float(np.mean(steady))}
    a = [row["steady_p50_us"] for key, row in report["runs"].items() if key.endswith("a")]
    b = [row["steady_p50_us"] for key, row in report["runs"].items() if key.endswith("b")]
    report["a_median_us"] = float(np.median(a))
    report["b_median_us"] = float(np.median(b))
    report["delta_b_vs_a_pct"] = float(100 * (report["b_median_us"] / report["a_median_us"] - 1))
    atomic_write(args.output / "ab.json", encode(report))
    print(f"a {report['a_median_us']/1000:.2f} ms vs b {report['b_median_us']/1000:.2f} ms "
          f"({report['delta_b_vs_a_pct']:+.1f}%) over {args.rounds} rounds")


if __name__ == "__main__":
    main()
