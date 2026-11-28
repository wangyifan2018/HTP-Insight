"""Record FP32 activations at the Code Predictor step boundaries for comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx

from htp_insight.core import atomic_write, encode
from htp_insight.profiles import make_session
from scripts.quantize_qwen_cp_step import OUTPUTS, TAP_SUFFIXES, masks_from, read_feeds, tap_tensors


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--layers", default="", help="Comma separated layer indices to tap")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--calibration", action="store_true", help="Tap calibration prefixes instead of holdouts")
    cli.add_argument("--export-model", type=Path, help="Write a DLC-ready model that exposes the taps as outputs")
    cli.add_argument("--container-model-dir", default="/model")
    cli.add_argument("--extra-taps", default="", help="Comma separated full tensor names to tap as well")
    args = cli.parse_args()
    report = json.loads((args.work / "fp32.json").read_bytes())
    if args.model is None:
        args.model = Path(report["model"])
    split = bool(report.get("split_prefix_input"))
    masks = masks_from(args.work)
    prefixes = np.load(args.work / ("calibration.npy" if args.calibration else "holdouts.npy"),
                       allow_pickle=False)
    layers = [int(value) for value in args.layers.split(",") if value != ""]
    taps = tap_tensors(layers) + [name for name in args.extra_taps.split(",") if name]
    model = onnx.load(args.model, load_external_data=False)
    # The probe lives in the experiment directory while the pinned weights stay
    # in the inbox, so point external tensors at their absolute location.
    for tensor in model.graph.initializer:
        for entry in tensor.external_data:
            if entry.key == "location":
                entry.value = str((Path(args.model).parent / entry.value).resolve())
    declared = {value.name for value in model.graph.output}
    for name in taps:
        if name not in declared:
            model.graph.output.append(onnx.helper.make_tensor_value_info(
                name, onnx.TensorProto.FLOAT, None))
    probe = args.output.with_suffix(".onnx")
    probe.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(probe, model.SerializeToString())
    session = make_session(probe, low_memory=True)
    feeds = read_feeds(args.work, prefixes, masks, split)
    results = {name: [] for name in [*OUTPUTS, *taps]}
    cases = []
    for feed in feeds:
        values = session.run([*OUTPUTS, *taps], feed)
        for name, value in zip([*OUTPUTS, *taps], values):
            results[name].append(value)
        if not args.calibration:
            logits = values[1][:, -1, :]
            top = np.partition(logits, -2, axis=-1)[..., -2:]
            cases.append({"code": int(values[0].item()), "top2_margin": float((top[..., 1] - top[..., 0]).item())})
    ranges = {name: float(np.max(np.abs(np.concatenate(rows)))) for name, rows in results.items()}
    np.savez(args.output.with_suffix(".npz"), **{name: np.stack(rows) for name, rows in results.items()})
    if args.export_model:
        export = onnx.load(args.model, load_external_data=False)
        shapes = {value.name: value.shape for value in session.get_outputs()}
        for tensor in export.graph.initializer:
            for entry in tensor.external_data:
                if entry.key == "location":
                    entry.value = f"{args.container_model_dir}/{entry.value}"
        declared = {value.name for value in export.graph.output}
        for name in taps:
            if name not in declared:
                export.graph.output.append(onnx.helper.make_tensor_value_info(
                    name, onnx.TensorProto.FLOAT, shapes[name]))
        # The container resolves weights through /model, so the checker's
        # relative-path rule for external tensors does not apply here.
        atomic_write(args.export_model, export.SerializeToString())
        print(f"{args.export_model} ({len(taps)} tap outputs)")
    atomic_write(args.output.with_suffix(".json"), encode({
        "model": str(args.model), "count": len(feeds), "layers_tapped": layers,
        "max_abs": ranges, "cases": cases,
    }))
    print(f"{args.output.with_suffix('.npz')} ({len(feeds)} inputs, {len(taps)} taps)")
    for name in TAP_SUFFIXES:
        rows = [ranges[f"prefill//model/layers.{layer}/{name}"] for layer in layers]
        print(f"  {name:48s} {['%.4g' % value for value in rows]}")


if __name__ == "__main__":
    main()
