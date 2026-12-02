"""Compare a single HTP operation across variants using interleaved Optrace captures."""
import argparse
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess

from pydantic import BaseModel, Field

from htp_insight.android import AndroidRunner
from htp_insight.core import Core, atomic_write, encode


class OpPackage(BaseModel):
    library: Path
    provider: str


class Variant(BaseModel):
    name: str = Field(min_length=1)
    model_id: str
    context: Path
    schematic: Path
    dlc: Path
    framework_csv: Path
    htp_op: str = Field(min_length=1)
    op_packages: list[OpPackage] = Field(default_factory=list)


class Benchmark(BaseModel):
    inputs: dict[str, Path] = Field(min_length=1)
    expected_outputs: dict[str, Path] = Field(min_length=1)
    variants: list[Variant] = Field(min_length=2)


def benchmark(core: Core, runner: AndroidRunner, spec: Benchmark, directory: Path, rounds: int, perf_profile: str):
    samples = {variant.name: [] for variant in spec.variants}
    if len(samples) != len(spec.variants):
        raise ValueError("Variant names must be unique")
    expected = {}
    for name, file in spec.expected_outputs.items():
        if Path(name).name != name or not name.endswith(".raw"):
            raise ValueError("Expected native output filenames such as output_native.raw")
        expected[name] = (directory / file).read_bytes()
    inputs = [f"{name}={directory / path}" for name, path in spec.inputs.items()]
    conditions = None

    for round_index in range(rounds):
        offset = round_index % len(spec.variants)
        for variant in spec.variants[offset:] + spec.variants[:offset]:
            args = argparse.Namespace(
                model_id=variant.model_id, model=directory / variant.context,
                schematic=directory / variant.schematic, trace_dlc=directory / variant.dlc,
                framework_csv=directory / variant.framework_csv, input=inputs,
                native_io=True, mode="optrace", perf_profile=perf_profile,
                runs=1, warmup=0, keep_device_files=False,
                op_package=[f"{directory / package.library}:{package.provider}:HTP" for package in variant.op_packages],
            )
            capture = runner.capture(core, args)
            receipt = Path(capture["capture"]) / "capture.json"
            outputs = receipt.parent / "Result_0"
            if set(expected) != {path.name for path in outputs.glob("*.raw")} or any(
                (outputs / name).read_bytes() != data for name, data in expected.items()
            ):
                raise ValueError(f"{variant.name} did not match all native output references. Capture receipt {receipt}")

            profile = core.session(capture["profile"]["id"])
            current = {"device": profile.device, "sdk_version": profile.profiler_version,
                       "input_sha256": profile.conditions["input_sha256"]}
            if conditions is not None and current != conditions:
                raise ValueError(f"Device, SDK or input changed during the benchmark. Capture receipt {receipt}")
            conditions = current
            events = [event for event in profile.events
                      if event.kind == "node" and event.name == variant.htp_op and event.unit == "cycles"
                      and event.duration > 0]
            if len(events) != 1:
                raise ValueError(f"{variant.name} has {len(events)} matching operations. Capture receipt {receipt}")

            event = events[0]
            if not any(event.operation in mapping.operation_ids and mapping.node_ids for mapping in profile.mappings):
                raise ValueError(f"{variant.name} operation has no framework attribution. Capture receipt {receipt}")
            samples[variant.name].append({
                "round": round_index + 1, "cycles": event.duration, "resource": event.resource,
                "profile_id": profile.id, "event_id": event.id, "receipt": str(receipt),
            })

    variants = []
    baseline = spec.variants[0].name
    baseline_cycles = [sample["cycles"] for sample in samples[baseline]]
    for name, captures in samples.items():
        cycles = [sample["cycles"] for sample in captures]
        variants.append({"name": name, "median_cycles": median(cycles), "min_cycles": min(cycles),
                         "max_cycles": max(cycles),
                         "median_paired_ratio": median(value / reference for value, reference
                                                       in zip(cycles, baseline_cycles, strict=True)),
                         "samples": captures})
    return {"protocol": "One traced inference per process, rotated variant order", "rounds": rounds,
            "baseline": baseline, "perf_profile": perf_profile, "conditions": conditions, "variants": variants}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fallback = Path.home() / "Library/Android/sdk/platform-tools/adb"
    parser.add_argument("spec", type=Path, help="JSON experiment definition with paths relative to this file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, default=os.getenv("QAIRT_SDK_ROOT"),
                        required=not bool(os.getenv("QAIRT_SDK_ROOT")))
    parser.add_argument("--adb", default=os.getenv("ADB_BIN") or shutil.which("adb") or str(fallback))
    parser.add_argument("--serial", default=os.getenv("HTP_INSIGHT_ADB_SERIAL"))
    parser.add_argument("--htp-arch", required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--perf-profile", default="default")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    try:
        spec = Benchmark.model_validate_json(args.spec.read_bytes())
        runner = AndroidRunner(args.adb, args.serial, args.sdk, args.htp_arch, 120)
        report = benchmark(Core(), runner, spec, args.spec.resolve().parent, args.rounds, args.perf_profile)
        atomic_write(args.output, encode(report))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
