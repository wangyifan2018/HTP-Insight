"""Summarize real split CP code agreement, latency, and local WAV metadata."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import wave

import numpy as np

from htp_insight.core import atomic_write, encode
from scripts.run_qwen_cp_frame_android import PAIRS, STEPS, digest, read_frames


def agreement(expected, actual):
    if expected.shape != actual.shape or expected.ndim != 2 or expected.shape[1] != STEPS:
        raise ValueError("Expected paired arrays of 15 residual codes per prefix")
    same = expected == actual
    exact_frames = same.all(axis=1)
    first = np.argmax(~same[~exact_frames], axis=1) + 1
    return {
        "codes_matching": int(same.sum()),
        "codes_total": same.size,
        "exact_frames": int(exact_frames.sum()),
        "frame_count": len(same),
        "matching_by_codebook": same.sum(axis=0).tolist(),
        "first_divergence": dict(sorted(Counter(map(int, first)).items())),
    }


def summarize(device, cpu_reference, synthetic_cases, audio):
    result = json.loads((device / "summary.json").read_bytes())
    cases, repeats = result["cases"], result["repeats"]
    if not 0 < synthetic_cases < cases:
        raise ValueError("Expected the synthetic count to precede the natural-text stratum")
    read_frames(device / "frames.csv", cases, repeats, [1] * STEPS, "chain")
    samples = {arm: [] for arm in PAIRS["chain"]}
    with (device / "frames.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            samples[row["arm"]].append(list(map(int, row["codes"].split())))
    a, candidate, b = (np.asarray(samples[arm]).reshape(repeats, cases, STEPS) for arm in PAIRS["chain"])

    def compare(reference, run):
        values = {}
        for name, subset in (("all", slice(None)), ("synthetic", slice(0, synthetic_cases)),
                             ("natural_text", slice(synthetic_cases, None))):
            values[name] = agreement(reference[subset], run[subset])
        return values

    with np.load(cpu_reference, allow_pickle=False) as cpu:
        fp32, seqmse = cpu["fp32"], cpu["seqmse_rounded"]
    artifacts = {}
    for label, graphs in (("htp_w8", result["graphs"]),
                          ("htp_seqmse", result["candidate_chain"]["graphs"])):
        artifacts[label] = {
            "context_bytes": sum(Path(graph["path"]).stat().st_size for graph in graphs),
            "context_sha256": [graph["sha256"] for graph in graphs],
        }
    waves = {}
    for path in audio:
        with wave.open(str(path), "rb") as stream:
            waves[path.stem] = {
                "sha256": digest(path), "sample_rate_hz": stream.getframerate(),
                "channels": stream.getnchannels(), "samples_per_channel": stream.getnframes(),
                "seconds": stream.getnframes() / stream.getframerate(),
            }
    return {
        "device": result["device"], "hexagon": result["arch"], "sdk": result["sdk"],
        "inputs": result["inputs"], "prefix_count": cases, "synthetic_prefix_count": synthetic_cases,
        "repeats": repeats, "warmup": result["warmup"], "kv_handoff": result["kv_handoff"],
        "artifacts": artifacts, "timing_us": result["timing"], "paired_acceptance": result["acceptance"],
        "exact_frames_in_all_repeats": result["exact_frames_vs_lookup_a"],
        "htp_seqmse_exact_vs_first_repeat": [agreement(candidate[0], row)["exact_frames"] for row in candidate],
        "comparison_first_repeat_unique_prefixes": {
            "htp_seqmse_vs_htp_w8": compare(a[0], candidate[0]),
            "htp_seqmse_vs_cpu_seqmse": compare(seqmse, candidate[0]),
            "htp_seqmse_vs_cpu_fp32": compare(fp32, candidate[0]),
            "htp_w8_vs_cpu_fp32": compare(fp32, a[0]),
            "cpu_seqmse_vs_cpu_fp32": compare(fp32, seqmse),
        },
        "audio": waves,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("device", "cpu-reference", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--synthetic-prefix-count", type=int, required=True)
    cli.add_argument("--audio", type=Path, nargs="+", default=[])
    args = cli.parse_args()
    report = summarize(args.device, args.cpu_reference, args.synthetic_prefix_count, args.audio)
    atomic_write(args.output, encode(report))


if __name__ == "__main__":
    main()
