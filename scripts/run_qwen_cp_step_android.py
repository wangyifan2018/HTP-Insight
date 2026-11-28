"""Check a compiled single-step Code Predictor against saved host references on SM6650."""

import argparse
import json
from pathlib import Path
import re
import shlex
from tempfile import mkdtemp

import numpy as np

from htp_insight.android import AndroidRunner, TEMP_PATH
from htp_insight.core import atomic_write, encode
from scripts.fuse_qwen3_tts_cp import OUTPUTS, VOCAB, validate
from scripts.validate_qwen_cp_step import causal_mask, mask_feeds, prefix_feeds, read_prefixes


def read_code(file):
    # qnn-net-run's float-only output path converts integer outputs as well.
    code = np.fromfile(file, dtype="<f4")
    if code.shape != (1,) or not 0 <= code[0] < VOCAB or code[0] != np.trunc(code[0]):
        raise ValueError(f"QAIRT returned an invalid code {code}")
    return code.astype(np.int64).reshape(1, 1)


def run(runner, work, dlc, prefixes, masks, *, split_input=False):
    if runner.adb(["get-state"]) != "device" or runner.shell(["getprop", "ro.soc.model"]) != "SM6650":
        raise ValueError("The current preflight targets an authorized SM6650 device")
    raw = []
    input_list = work / "input-list.txt"
    for index, sample in enumerate(prefixes):
        files = {}
        for name, tensor in prefix_feeds(sample, split_input).items():
            path = work / f"{name}-{index:03}.raw"
            atomic_write(path, tensor.tobytes())
            files[name] = path
        raw.append(files)
    extra = {}
    for name, mask in masks.items():
        path = work / f"{name}.raw"
        atomic_write(path, mask.tobytes())
        extra[name] = path
    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise RuntimeError("ADB returned an unexpected directory")
    try:
        input_list.write_text("".join(
            " ".join(f"{name}:={remote}/{path.name}" for name, path in {**files, **extra}.items()) + "\n"
            for files in raw
        ))
        for file in [*runner.tools("basic", True), dlc, input_list,
                     *(path for files in raw for path in files.values()), *extra.values()]:
            runner.adb(["push", str(file), f"{remote}/{file.name}"])
        runner.shell(["chmod", "755", f"{remote}/qnn-net-run", f"{remote}/qnn-profile-viewer"])
        env = ["env", f"LD_LIBRARY_PATH={remote}:/vendor/lib64",
               f"ADSP_LIBRARY_PATH={remote};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"]
        prefix = f"cd {shlex.quote(remote)} && "
        command = [*env, "./qnn-net-run", "--model", "./libQnnModelDlc.so", "--dlc_path", dlc.name,
                   "--backend", "./libQnnHtp.so", "--input_list", input_list.name, "--output_dir", "result",
                   "--num_inferences", str(len(prefixes)), "--keep_num_outputs", str(len(prefixes)),
                   "--output_data_type", "float_only", "--profiling_level", "basic", "--log_level", "debug"]
        log = work / "device.log"
        try:
            runner.adb(["shell", prefix + shlex.join(command)], log)
        except RuntimeError:
            pid = re.search(r"qnn-net-run pid: ?(\d+)", log.read_text(errors="replace"))
            if pid:
                runner.shell(["logcat", "-d", f"--pid={pid[1]}", "-s", "QNN"], work / "qnn-logcat.log")
            raise
        viewer = [*env, "./qnn-profile-viewer", "--input_log", "./result/qnn-profiling-data_0.log",
                  "--output", "./result/profile.csv"]
        runner.adb(["shell", prefix + shlex.join(viewer)], work / "viewer.log")
        runner.adb(["pull", f"{remote}/result/.", str(work)], work / "pull.log")
    finally:
        runner.shell(["rm", "-rf", remote])


def verify(work, oracle, count):
    checks = []
    for i in range(count):
        folder = work / f"Result_{i}"
        actual = [read_code(folder / "codes.raw")]
        for name in OUTPUTS[1:]:
            actual.append(np.fromfile(folder / f"{name}.raw", dtype="<f4").reshape(oracle[name][i].shape))
        expected = [oracle[name][i] for name in OUTPUTS]
        # Logits and KV error is diagnostic. Only the greedy code is the gate.
        check = validate(expected, actual)
        cache_error, cache_token_error = {}, {}
        for index, name in enumerate(OUTPUTS[2:], start=2):
            err = np.abs(actual[index].astype(np.float64) - expected[index])
            token_means = np.mean(err, axis=(1, 2, 4))
            cache_token_error[name] = token_means.tolist()
            cache_error[name] = np.mean(token_means, axis=1).tolist()
        check.update(reference_code=int(expected[0].item()), device_code=int(actual[0].item()),
                     device_logits_argmax=int(np.argmax(actual[1])), cache_layer_mean_abs=cache_error,
                     cache_layer_token_mean_abs=cache_token_error)
        checks.append(check)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--adb", default=str(Path.home() / "Library/Android/sdk/platform-tools/adb"))
    parser.add_argument("--serial", help="Select the connected SM6650 by ADB serial")
    parser.add_argument("--dlc", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="Workspace with holdouts.npy and reference.npz")
    args = parser.parse_args()
    prefixes = read_prefixes(args.work / "holdouts.npy")
    if len(prefixes) > 128:
        parser.error("The device preflight accepts at most 128 holdouts")
    if not args.dlc.is_file() or args.dlc.suffix != ".dlc":
        parser.error("--dlc must point to a compiled local DLC")
    capture = Path(mkdtemp(prefix=args.dlc.stem + "-", dir=args.work))
    runner = AndroidRunner(args.adb, args.serial, args.sdk, "v73", 180)
    mask_path = args.work / "attention-mask.npy"
    masks, penalties = {}, {}
    if mask_path.is_file():
        mask = np.load(mask_path, allow_pickle=False)
        if mask.dtype != np.float32 or not np.isfinite(mask).all():
            parser.error("Expected finite FP32 attention masks")
        masks = mask_feeds(mask)
        for name, value in masks.items():
            penalty = -float(value[0, 0, 0, 1])
            if penalty <= 0 or not np.array_equal(value, causal_mask(penalty)):
                parser.error("Expected a two-token causal mask with one negative entry")
            penalties[name] = penalty
    report = args.work / "fp32.json"
    split_input = report.is_file() and bool(json.loads(report.read_bytes()).get("split_prefix_input"))
    run(runner, capture, args.dlc, prefixes, masks, split_input=split_input)
    with np.load(args.work / "reference.npz", allow_pickle=False) as oracle:
        checks = verify(capture, oracle, len(prefixes))
    match = sum(row["equal_codes"] for row in checks)
    atomic_write(capture / "numeric.json", encode({
        "platform": "SM6650", "matched_codes": match, "case_count": len(checks), "validation": checks,
        **({"external_mask_penalties": penalties} if penalties else {}),
    }))
    print(f"{match}/{len(checks)} matched greedy codes; {capture}")
    if match != len(checks):
        raise SystemExit("Device greedy gate failed")


if __name__ == "__main__":
    main()
