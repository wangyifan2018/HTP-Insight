"""Synthesize with the Talker and vocoder on the host and all 15 CP steps on Android HTP."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import selectors
import shlex
import subprocess

import numpy as np

from htp_insight.android import TEMP_PATH
from htp_insight.core import atomic_write
from scripts.fuse_qwen3_tts_cp import STEPS, VOCAB, WIDTH
from scripts.run_qwen_cp_frame_android import compile_runner, frame_environment, sm6650_runner, transfer
from scripts.sample_qwen3_tts_audio import main as synthesize


@contextmanager
def resident_predictor(args):
    output = args.out.parent
    output.mkdir(parents=True, exist_ok=True)
    stem = args.out.stem
    masks = np.load(args.masks, allow_pickle=False)
    if masks.shape != (5, 1, 1, 2, 2) or not np.isfinite(masks).all():
        raise ValueError("Expected finite [5,1,1,2,2] masks")
    if args.embeddings.stat().st_size != (STEPS - 1) * VOCAB * WIDTH * 4:
        raise ValueError("Unexpected residual embedding table size")
    if any(path.suffix != ".bin" or not path.is_file() for path in args.contexts):
        raise ValueError("Expected 15 prepared Context Binaries")
    runner = sm6650_runner(args.adb, args.serial, args.sdk, args.timeout)
    native = output / f"{stem}-runner"
    compile_runner(args.compiler, args.sdk, native)
    masks_path = output / f"{stem}-masks.raw"
    atomic_write(masks_path, masks.astype("<f4").tobytes())
    names = [f"graph-{step:02d}.bin" for step in range(1, STEPS + 1)]
    manifest = output / f"{stem}-graphs.txt"
    atomic_write(manifest, "".join(f"1 {name}\n" for name in names).encode())

    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise RuntimeError("ADB returned an unexpected directory")
    log_path = output / f"{stem}-device.log"
    try:
        uploads = [(path, path.name) for path in [*runner.tools("basic", False)[2:], native, masks_path, manifest]]
        uploads.extend(zip(args.contexts, names))
        uploads.append((args.embeddings, "embedding.raw"))
        for path, name in uploads:
            transfer(runner, ["push", str(path), f"{remote}/{name}"])
        runner.shell(["chmod", "755", f"{remote}/{native.name}"])
        command = [*frame_environment(remote), f"./{native.name}", manifest.name, "-", masks_path.name,
                   "embedding.raw", "0", "1", "-", "stream"]
        shell = f"cd {shlex.quote(remote)} && {shlex.join(command)}"
        with log_path.open("wb") as log, subprocess.Popen(
            [*runner.command, "shell", "-T", shell], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log
        ) as process, selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)

            def read_line():
                if not selector.select(args.timeout):
                    raise TimeoutError(f"Timed out waiting for Android CP. See {log_path}")
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError(f"Android CP ended unexpectedly. See {log_path}")
                return line.strip()

            def predict(prefix):
                if prefix.shape != (1, 2, WIDTH) or not np.isfinite(prefix).all():
                    raise ValueError("Expected a finite [1,2,1024] prefix")
                process.stdin.write(np.asarray(prefix, dtype="<f4").tobytes())
                process.stdin.flush()
                codes = [int(word) for word in read_line().split()]
                if len(codes) != STEPS or any(code < 0 or code >= VOCAB for code in codes):
                    raise RuntimeError(f"Unexpected Android CP output. See {log_path}")
                return codes

            try:
                if read_line() != b"READY":
                    raise RuntimeError(f"Android CP did not signal readiness. See {log_path}")
                yield predict
                process.stdin.close()
                if process.wait(timeout=args.timeout):
                    raise RuntimeError(f"Android CP exited with {process.returncode}. See {log_path}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    finally:
        try:
            runner.shell(["rm", "-rf", remote])
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            atomic_write(output / f"{stem}-cleanup.log", f"{error}\n".encode())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "compiler", "masks", "embeddings", "model-dir", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--contexts", type=Path, nargs=STEPS, required=True)
    cli.add_argument("--adb", default=os.environ.get("ADB_BIN", str(Path.home() / "Library/Android/sdk/platform-tools/adb")))
    cli.add_argument("--serial", default=os.environ.get("HTP_INSIGHT_ADB_SERIAL"))
    cli.add_argument("--timeout", type=int, default=120)
    cli.add_argument("--text", required=True)
    cli.add_argument("--frames", type=int, default=48)
    cli.add_argument("--dump-codes", type=Path)
    cli.add_argument("--check-prefix", type=Path, help="Run the first prefix once and print the 15 codes before synthesis")
    args = cli.parse_args()
    if args.timeout < 1 or args.frames < 1:
        cli.error("Timeout and frame limit must be positive")
    flags = ["--model-dir", str(args.model_dir), "--text", args.text, "--frames", str(args.frames), "--out", str(args.out)]
    if args.dump_codes:
        flags.extend(["--dump-codes", str(args.dump_codes)])
    with resident_predictor(args) as predict:
        if args.check_prefix:
            prefixes = np.load(args.check_prefix, allow_pickle=False)
            print("Android CP prefix check:", predict(prefixes[0]), flush=True)
        synthesize(flags, predict_cp=predict)


if __name__ == "__main__":
    main()
