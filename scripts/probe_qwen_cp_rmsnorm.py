"""Export the first Code Predictor RMSNorm and a ReduceSum-based equivalent."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper

from htp_insight.core import Core, atomic_write, encode
from htp_insight.profiles import make_session, output_error
from scripts.fuse_qwen3_tts_cp import save_graph

SCOPE = "/model/layers.0/input_layernorm/"
INPUT = "inputs_embeds"
SHAPE = (1, 2, 1024)
CALIBRATION_SCALES = (.02, .04, .07, .10, .15, .25, .35, .50, .65)
HOLDOUT_SCALES = (.04, .10, .25, .50) * 3


def export_probes(source: Path, folder: Path):
    source_graph = onnx.load(source, load_external_data=False).graph
    nodes = [node for node in source_graph.node if node.name.startswith(SCOPE)]
    weights = [tensor for tensor in source_graph.initializer if tensor.name == "model.layers.0.input_layernorm.weight"]
    if len(weights) != 1 or not nodes:
        raise ValueError("Expected the pinned first-layer Code Predictor RMSNorm")
    inputs = [h.make_tensor_value_info(INPUT, T.FLOAT, SHAPE)]
    outputs = [h.make_tensor_value_info(nodes[-1].output[0], T.FLOAT, SHAPE)]
    baseline = save_graph(h.make_graph(nodes, "FirstRMSNorm", inputs, outputs, initializer=weights), folder / "original.onnx")
    index, = (i for i, node in enumerate(nodes) if node.op_type == "ReduceMean")
    mean = nodes[index]
    attrs = {a.name: h.get_attribute_value(a) for a in mean.attribute}
    if attrs.get("axes") != [-1] or attrs.get("keepdims", 1) != 1:
        raise ValueError("Expected a mean over the hidden width")
    nodes[index:index+1] = [
        h.make_node("ReduceSum", list(mean.input) + ["norm_axes"], ["norm_sum"], name="NormReduceSum", keepdims=1),
        h.make_node("Mul", ["norm_sum", "norm_width_reciprocal"], list(mean.output), name="NormAverage"),
    ]
    constants = [numpy_helper.from_array(np.array([-1], np.int64), "norm_axes"),
                 numpy_helper.from_array(np.array(1 / SHAPE[-1], np.float32), "norm_width_reciprocal")]
    candidate = save_graph(h.make_graph(nodes, "FirstRMSNormReduceSum", inputs, outputs, initializer=weights + constants),
                           folder / "reduce-sum.onnx")
    return baseline, candidate


def guard_activation_encodings(path: Path) -> Path:
    # The SM6650 probe clipped the pre-gamma normalized value. Preserve the
    # zero points and widen that range and the inputs that can feed it.
    factors = {
        INPUT: 1.25, SCOPE + "Cast_output_0": 1.25,
        SCOPE + "Pow_output_0": 1.25 ** 2,
        SCOPE + "Mul_output_0": 1.5, SCOPE + "Cast_1_output_0": 1.5,
    }
    encodings = json.loads(path.read_bytes())
    records = {row["name"]: row for row in encodings["encodings"]}
    for name, factor in factors.items():
        row = records[name]
        if row["output_dtype"] != "uint16" or not isinstance(row["y_scale"], (int, float)):
            raise ValueError(f"Expected a scalar uint16 activation encoding for {name}")
        row["y_scale"] *= factor
    target = path.with_name(path.stem + "-tails" + path.suffix)
    atomic_write(target, encode(encodings))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guard-encodings", type=Path, help="Widen the tested uint16 activation ranges in AIMET encodings")
    args = parser.parse_args()
    if args.guard_encodings is not None:
        print(guard_activation_encodings(args.guard_encodings))
        return
    core = Core()
    work = core.root / "qwen3-tts-0.6b" / "greedy-rope" / "rmsnorm"
    work.mkdir(parents=True, exist_ok=True)
    source = core.inbox / "qwen3-tts-0.6b" / "code_predictor.onnx"
    baseline, candidate = export_probes(source, work)
    rng = np.random.default_rng(191)
    calibration = np.stack([rng.normal(0, scale, SHAPE).astype(np.float32) for scale in CALIBRATION_SCALES])
    rng = np.random.default_rng(113)
    holdouts = np.stack([rng.normal(0, scale, SHAPE).astype(np.float32) for scale in HOLDOUT_SCALES])
    np.save(work / "calibration.npy", calibration, allow_pickle=False)
    np.save(work / "holdouts.npy", holdouts, allow_pickle=False)
    sessions = [make_session(path) for path in (baseline, candidate)]
    checks = []
    for sample in holdouts:
        left, right = [session.run(None, {INPUT: sample})[0] for session in sessions]
        checks.append(output_error({"output": left}, {"output": right}))
    atomic_write(work / "fp32.json", encode(checks))
    print(work)
    if not all(check["passed"] for check in checks):
        raise SystemExit("RMSNorm FP32 decomposition failed validation")


if __name__ == "__main__":
    main()
