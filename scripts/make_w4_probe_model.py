"""Write a minimal single-op model to probe whether an HTP build executes 4-bit weights."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

from htp_insight.core import atomic_write


def build(kind, width):
    rng = np.random.default_rng(0)
    if kind == "fc":
        w = (rng.normal(size=(width, width)) / 32).astype(np.float32)
        node = helper.make_node("MatMul", ["x", "w"], ["y"], name="probe")
        inputs = [helper.make_tensor_value_info("x", T.FLOAT, [1, 1, width])]
        outputs = [helper.make_tensor_value_info("y", T.FLOAT, [1, 1, width])]
        feeds = {"x": rng.normal(size=(4, 1, 1, width)).astype(np.float32)}
    elif kind in ("conv1x1", "conv1x2", "conv3x3"):
        if kind == "conv1x1":
            shape, kh, kw, xshape = (width, width, 1, 1), 1, 1, (1, width, 1, 1)
        elif kind == "conv1x2":
            shape, kh, kw, xshape = (width, width // 2, 1, 2), 1, 2, (1, width // 2, 1, 2)
        else:
            shape, kh, kw, xshape = (width, width, 3, 3), 3, 3, (1, width, 8, 8)
        w = (rng.normal(size=shape) / 200).astype(np.float32)
        pads = [kh // 2, kw // 2, kh // 2, kw // 2] if kind == "conv3x3" else [0, 0, 0, 0]
        node = helper.make_node("Conv", ["x", "w"], ["y"], name="probe", kernel_shape=[kh, kw], pads=pads)
        out_h = xshape[2] if kind == "conv3x3" else 1
        out_w = xshape[3] if kind == "conv3x3" else 1
        inputs = [helper.make_tensor_value_info("x", T.FLOAT, list(xshape))]
        outputs = [helper.make_tensor_value_info("y", T.FLOAT, [1, width, out_h, out_w])]
        feeds = {"x": rng.normal(size=(4, *xshape)).astype(np.float32)}
    else:
        raise SystemExit(f"Unknown kind {kind}")
    graph = helper.make_graph([node], f"probe_{kind}", inputs, outputs, [numpy_helper.from_array(w, "w")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model, feeds


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kind", choices=("fc", "conv1x1", "conv1x2", "conv3x3"), default="fc")
    cli.add_argument("--width", type=int, default=1024)
    cli.add_argument("--target", type=Path, required=True, help="Model path; feeds go next to it")
    args = cli.parse_args()
    model, feeds = build(args.kind, args.width)
    atomic_write(args.target, model.SerializeToString())
    np.savez(args.target.with_name(args.target.stem + "-feeds.npz"), **feeds)
    print(f"{args.target}: {args.kind} probe, feeds next to it")


if __name__ == "__main__":
    main()
