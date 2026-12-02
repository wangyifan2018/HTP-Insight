"""Compile one QAIRT DLC into an HTP Context Binary on an Android target."""
import argparse
import os
from pathlib import Path
import shlex
import shutil

from htp_insight.android import AndroidRunner, TEMP_PATH
from htp_insight.core import atomic_write, digest_file, encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dlc", type=Path)
    parser.add_argument("output", type=Path, help="Directory for the Context and prepare log")
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--adb", default=os.getenv("ADB_BIN") or shutil.which("adb")
                        or str(Path.home() / "Library/Android/sdk/platform-tools/adb"))
    parser.add_argument("--serial", default=os.getenv("HTP_INSIGHT_ADB_SERIAL"))
    parser.add_argument("--htp-arch", default="v73", choices=["v73"])
    args = parser.parse_args()
    runner = AndroidRunner(args.adb, args.serial, args.sdk, args.htp_arch, 300)
    if runner.adb(["get-state"]) != "device" or runner.shell(["getprop", "ro.soc.model"]) != "SM6650":
        parser.error("Expected an authorized SM6650 Android device")
    args.output.mkdir(parents=True, exist_ok=True)
    generator = runner.sdk / "bin/aarch64-android/qnn-context-binary-generator"
    remote = runner.shell(["mktemp", "-d", "/data/local/tmp/htp-insight.XXXXXX"])
    if not TEMP_PATH.fullmatch(remote):
        raise RuntimeError("Unexpected device directory")
    try:
        for path in [generator, *runner.tools("basic", True)[2:]]:
            runner.adb(["push", str(path), f"{remote}/{path.name}"])
        runner.adb(["push", str(args.dlc), f"{remote}/model.dlc"])
        runner.shell(["chmod", "755", f"{remote}/{generator.name}"])
        version = runner.shell([f"{remote}/{generator.name}", "--version"])
        command = [
            "env", f"LD_LIBRARY_PATH={remote}:/vendor/lib64",
            f"ADSP_LIBRARY_PATH={remote};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp",
            f"./{generator.name}", "--backend", "./libQnnHtp.so", "--model", "./libQnnModelDlc.so",
            "--dlc_path", "./model.dlc", "--output_dir", ".", "--binary_file", "context", "--log_level", "info",
        ]
        runner.adb(["shell", f"cd {shlex.quote(remote)} && {shlex.join(command)}"], args.output / "prepare.log")
        binary = args.output / "context.bin"
        runner.adb(["pull", f"{remote}/context.bin", str(binary)])
        atomic_write(args.output / "prepare.json", encode({"sdk": version, "soc": "SM6650", "arch": args.htp_arch,
                     "dlc_sha256": digest_file(args.dlc), "context_sha256": digest_file(binary)}))
    finally:
        runner.shell(["rm", "-rf", remote])


if __name__ == "__main__":
    main()
