"""Compare FP32, AIMET Q/DQ and SM6650 activations for the Code Predictor step."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from htp_insight.android import AndroidRunner
from htp_insight.core import atomic_write, encode
from scripts.run_qwen_cp_step_android import run
from scripts.validate_qwen_cp_step import mask_feeds, read_prefixes

OUTPUTS = ["codes", "frame_logits", "final_keys", "final_values"]


def load_taps(root):
    with np.load(root, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def output_path(folder, name):
    direct = folder / f"{name}.raw"
    if direct.is_file():
        return direct
    # qnn-net-run flattens tensor names into a file name: "//" becomes "__",
    # while "/" and "." become "_".
    flat = name.replace("//", "__").replace("/", "_").replace(".", "_")
    return folder / f"{flat}.raw"


def read(folder, name, shape):
    path = output_path(folder, name)
    values = np.fromfile(path, dtype="<f4")
    if values.size != int(np.prod(shape)):
        raise ValueError(f"{path} holds {values.size} values, expected {np.prod(shape)}")
    return values.reshape(shape)


def token_errors(reference, actual):
    error = np.abs(actual.astype(np.float64) - reference)
    return {"mean_abs": float(error.mean()), "max_abs": float(error.max()),
            "token_mean_abs": np.mean(error, axis=tuple(i for i in range(error.ndim) if i != 1)).tolist()
            if error.ndim >= 2 and error.shape[1] == 2 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--adb", default=str(Path.home() / "Library/Android/sdk/platform-tools/adb"))
    parser.add_argument("--serial")
    parser.add_argument("--dlc", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--fp32-taps", type=Path, required=True)
    parser.add_argument("--sim-taps", type=Path)
    parser.add_argument("--capture", type=Path, help="Reuse an existing capture instead of running the device")
    args = parser.parse_args()
    prefixes = read_prefixes(args.work / "holdouts.npy")
    mask = np.load(args.work / "attention-mask.npy", allow_pickle=False)
    masks = mask_feeds(mask)
    split = bool(json.loads((args.work / "fp32.json").read_bytes()).get("split_prefix_input"))
    if args.capture:
        capture = args.capture
    else:
        capture = Path(mkdtemp(prefix=args.dlc.stem + "-", dir=args.work))
        runner = AndroidRunner(args.adb, args.serial, args.sdk, "v73", 180)
        run(runner, capture, args.dlc, prefixes, masks, split_input=split)
    fp32 = load_taps(args.fp32_taps)
    sim = load_taps(args.sim_taps) if args.sim_taps else {}
    names = [name for name in fp32 if name not in OUTPUTS]
    reference = np.load(args.work / "reference.npz", allow_pickle=False)
    rows = []
    for index in range(len(prefixes)):
        folder = capture / f"Result_{index}"
        actual = {name: read(folder, name, fp32[name][index].shape) for name in names}
        row = {"index": index, "taps": {}}
        for name in names:
            device = token_errors(fp32[name][index], actual[name])
            entry = {"device_mean_abs": device["mean_abs"], "device_max_abs": device["max_abs"],
                     "device_token_mean_abs": device["token_mean_abs"]}
            if name in sim:
                simulation = token_errors(fp32[name][index], sim[name][index])
                entry.update(sim_mean_abs=simulation["mean_abs"], sim_max_abs=simulation["max_abs"],
                             sim_token_mean_abs=simulation["token_mean_abs"])
                entry["device_over_sim"] = (device["mean_abs"] / simulation["mean_abs"]
                                            if simulation["mean_abs"] else None)
            row["taps"][name] = entry
        row["codes"] = read(folder, "codes", (1, 1)).astype(np.int64)
        row["code"] = int(row.pop("codes").item())
        row["reference_code"] = int(reference["codes"][index].item())
        rows.append(row)
    summary = {}
    for name in names:
        entry = {"device_mean_abs": float(np.mean([row["taps"][name]["device_mean_abs"] for row in rows]))}
        if name in sim:
            entry["sim_mean_abs"] = float(np.mean([row["taps"][name]["sim_mean_abs"] for row in rows]))
            entry["device_over_sim"] = (entry["device_mean_abs"] / entry["sim_mean_abs"]
                                        if entry["sim_mean_abs"] else None)
            tokens = [row["taps"][name]["device_token_mean_abs"] for row in rows]
            if tokens[0] is not None:
                entry["device_token_mean_abs"] = np.mean(tokens, axis=0).tolist()
                entry["sim_token_mean_abs"] = np.mean(
                    [row["taps"][name]["sim_token_mean_abs"] for row in rows], axis=0).tolist()
        summary[name] = entry
    matched = sum(row["code"] == row["reference_code"] for row in rows)
    atomic_write(capture / "taps-report.json", encode({
        "platform": "SM6650", "dlc": str(args.dlc), "case_count": len(rows), "matched_codes": matched,
        "summary": summary, "cases": rows,
    }))
    print(f"{matched}/{len(rows)} codes; {capture}")
    for name, entry in summary.items():
        short = name.split("prefill//model/")[-1]
        ratio = entry.get("device_over_sim")
        print(f"  {short:56s} sim {entry.get('sim_mean_abs', float('nan')):9.5f} "
              f"device {entry['device_mean_abs']:9.5f} ratio {ratio if ratio is None else round(ratio, 2)}")


if __name__ == "__main__":
    main()
