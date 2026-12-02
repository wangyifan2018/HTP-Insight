"""Generate and build a QAIRT QNN custom operator package from OpDef XML."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from xml.etree import ElementTree


def generate(sdk: Path, configs: list[Path], output: Path, converter: bool):
    generator = sdk / "lib/python/qti/aisw/op_package_generator/qnn-op-package-generator"
    if not generator.is_file():
        raise FileNotFoundError(f"Missing QAIRT package generator at {generator}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["QNN_SDK_ROOT"] = str(sdk)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(sdk / "lib/python"), env.get("PYTHONPATH"))))
    with tempfile.TemporaryDirectory(prefix=".qnn-op-", dir=output.parent) as temporary:
        staging = Path(temporary) / "packages"
        command = [sys.executable, str(generator), "-o", str(staging)]
        for config in configs:
            command.extend(("-p", str(config.resolve(strict=True))))
        if converter:
            command.append("--converter_op_package")
        subprocess.run(command, env=env, check=True)
        if not any(staging.glob("*/Makefile")):
            raise RuntimeError("QAIRT did not generate a package with a Makefile")
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scaffold = commands.add_parser("generate", help="Generate editable QAIRT source skeletons")
    scaffold.add_argument("--sdk", required=True, type=Path)
    scaffold.add_argument("--config", type=Path, action="append", required=True)
    scaffold.add_argument("--output", type=Path, required=True)
    scaffold.add_argument("--converter", action="store_true", help="Also generate converter shape-inference skeleton")
    build = commands.add_parser("build", help="Build one generated HTP package with QAIRT's Makefile")
    build.add_argument("--sdk", required=True, type=Path)
    build.add_argument("--package", required=True, type=Path)
    build.add_argument("--target", action="append", required=True, help="htp_x86, htp_aarch64 or e.g. htp_v73")
    build.add_argument("--make", default="make", help="GNU Make executable")
    build.add_argument("--rebuild", action="store_true", help="Recompile even when only compiler flags changed")
    build.add_argument("--define", action="append", default=[], metavar="NAME=VALUE",
                       help="Override a variable in the generated Makefile")
    args = parser.parse_args()
    try:
        if args.command == "generate":
            for config in args.config:
                ElementTree.parse(config)
            generate(args.sdk.resolve(), args.config, args.output.resolve(), args.converter)
        else:
            if not (args.package / "Makefile").is_file():
                raise ValueError(f"Missing package Makefile under {args.package}")
            if any(not re.fullmatch(r"htp_(?:x86|aarch64|v[0-9]+)", target) for target in args.target):
                raise ValueError("Expected htp_x86, htp_aarch64, or htp_v<architecture>")
            if any(not re.match(r"^[A-Za-z_][A-Za-z0-9_-]*=", value) for value in args.define):
                raise ValueError("Use --define NAME=VALUE for Makefile variables")
            env = os.environ.copy()
            env.update(QNN_SDK_ROOT=str(args.sdk.resolve()), QNN_INCLUDE=str(args.sdk.resolve() / "include/QNN"),
                       QNN_TARGET=str(args.sdk.resolve() / "lib"))
            make = [args.make, *(["-B"] if args.rebuild else [])]
            for target in args.target:
                subprocess.run([*make, target, *args.define], cwd=args.package, env=env, check=True)
    except (OSError, ValueError, ElementTree.ParseError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
