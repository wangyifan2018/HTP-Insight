"""Write matched native and custom QDQ ReLU models and exact U8 reference data."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--elements", type=int, default=256, help="Number of contiguous U8 elements")
    args = parser.parse_args()
    if args.elements <= 0:
        parser.error("--elements must be positive")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    shape = (1, 1, 1, args.elements)
    codes = np.resize(np.arange(256, dtype=np.uint8), args.elements).reshape(shape)
    codes.tofile(output / "input.raw")
    np.maximum(codes, 128).tofile(output / "expected.raw")
    scale = numpy_helper.from_array(np.array(0.125, dtype=np.float32), "scale")
    zero = numpy_helper.from_array(np.array(128, dtype=np.uint8), "zero")

    for name, op_type, domain in (("builtin", "Relu", ""), ("custom", "InsightRelu", "htp.insight")):
        graph = helper.make_graph(
            [
                helper.make_node("DequantizeLinear", ["input", "scale", "zero"], ["f"], name="dq"),
                helper.make_node(op_type, ["f"], ["g"], domain=domain, name="relu"),
                helper.make_node("QuantizeLinear", ["g", "scale", "zero"], ["output"], name="q"),
            ],
            name,
            [helper.make_tensor_value_info("input", TensorProto.UINT8, shape)],
            [helper.make_tensor_value_info("output", TensorProto.UINT8, shape)],
            [scale, zero],
            value_info=[helper.make_tensor_value_info(tensor, TensorProto.FLOAT, shape) for tensor in ("f", "g")],
        )
        opsets = [helper.make_opsetid("", 17)]
        if domain:
            opsets.append(helper.make_opsetid(domain, 1))
        model = helper.make_model(graph, opset_imports=opsets, ir_version=8)
        onnx.checker.check_model(model)
        onnx.save(model, output / f"{name}.onnx")


if __name__ == "__main__":
    main()
