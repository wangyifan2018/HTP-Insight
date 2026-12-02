"""Lower specific Zipformer chunk-16 frontiers rejected by the V73 backend."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .calibrate import cpu_session, write_inputs
from .zipformer import htp_feed, htp_outputs


def pruning(model):
    needed = {output.name for output in model.graph.output}
    keep = []
    for node in reversed(model.graph.node):
        if needed.intersection(node.output):
            keep.append(node)
            needed.update(node.input)
    nodes = list(reversed(keep))
    initializers = [tensor for tensor in model.graph.initializer if tensor.name in needed]
    inputs = [value for value in model.graph.input if value.name in needed]
    del model.graph.node[:], model.graph.initializer[:], model.graph.input[:], model.graph.value_info[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(initializers)
    model.graph.input.extend(inputs)
    onnx.checker.check_model(model)
    return onnx.shape_inference.infer_shapes(model)


def adapt_decoder(model):
    weights = next(t for t in model.graph.initializer if t.name == "decoder.embedding.weight")
    table = numpy_helper.to_array(weights)
    model.graph.initializer.append(numpy_helper.from_array(np.pad(table, ((1, 0), (0, 0))), "padded_embedding"))
    node = next(n for n in model.graph.node if n.name == "/decoder/Mul")
    replacement = helper.make_node("Gather", ["padded_embedding", "y"], list(node.output), name="padded_lookup")
    node.CopyFrom(replacement)
    model.graph.input[0].type.tensor_type.elem_type = TensorProto.INT32
    return pruning(model)


def adapt_encoder(model):
    constants = {tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    constants.update({node.output[0]: numpy_helper.to_array(node.attribute[0].t)
                      for node in model.graph.node if node.op_type == "Constant" and node.attribute[0].name == "value"})
    producer = {output: node for node in model.graph.node for output in node.output}
    shapes = {value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
              for value in model.graph.value_info}
    nodes, masks = [], set()
    counts = {"attention": 0, "current_chunk": 0, "swoosh": 0, "upsample": 0, "bias_norm": 0}
    for node in model.graph.node:
        if node.op_type == "Expand" and node.name.startswith("/upsample"):
            source, shape = node.input
            before, after = shapes[source], constants[shape].tolist()
            copies = after[1]
            if before[1] != 1 or before[:1] + before[2:] != after[:1] + after[2:] or copies not in (2, 4, 8):
                raise ValueError(f"Unexpected upsample shape: {node.name}")
            nodes.append(helper.make_node("Concat", [source] * copies, list(node.output), axis=1, name=node.name))
            counts["upsample"] += 1
            continue
        if node.op_type == "Pow" and "/Pow" in node.name:
            source, exponent = node.input
            power = float(constants[exponent].item())
            if power == 2:
                nodes.append(helper.make_node("Mul", [source, source], list(node.output), name=node.name))
            elif power == -0.5:
                root = node.output[0] + "_sqrt"
                nodes.extend([
                    helper.make_node("Sqrt", [source], [root], name=node.name + "_sqrt"),
                    helper.make_node("Div", ["swoosh_one", root], list(node.output), name=node.name),
                ])
            else:
                raise ValueError(f"Unexpected BiasNorm exponent: {node.name}: {power}")
            counts["bias_norm"] += 1
            continue
        if node.op_type != "Where":
            nodes.append(node)
            continue
        condition, positive, negative = node.input
        output = node.output[0]
        if positive in constants and constants[positive].size == 1:
            fill = float(constants[positive].item())
            if fill == 0 and condition.startswith("/Expand_"):
                # These masks only slice the constant-false current chunk.
                nodes.append(helper.make_node("Identity", [negative], [output], name=node.name))
                counts["current_chunk"] += 1
                continue
            if fill == -1000 and shapes.get(condition) in ([1, 1, 80], [1, 1, 40], [1, 1, 20], [1, 1, 10]):
                width = shapes[condition][-1]
                masks.add(width)
                nodes.append(helper.make_node("Mul", [negative, f"keep_{width}"], [output + "_keep"],
                                              name=node.name + "_keep"))
                nodes.append(helper.make_node("Add", [output + "_keep", f"bias_{width}"], [output], name=node.name))
                counts["attention"] += 1
                continue
        cond, log = producer[condition], producer[negative]
        if (cond.op_type == "Equal" and log.op_type == "Log" and cond.input[0] == negative
                and np.isposinf(constants[cond.input[1]]).all()):
            # log(1 + exp(s)) = max(s, 0) + log(1 + exp(-abs(s))).
            def emit(kind, inputs, suffix):
                name = output + suffix
                nodes.append(helper.make_node(kind, inputs, [name], name=node.name + suffix))
                return name

            absolute = emit("Abs", [positive], "_abs")
            negative_abs = emit("Neg", [absolute], "_negative")
            exponential = emit("Exp", [negative_abs], "_exp")
            plus_one = emit("Add", [exponential, "swoosh_one"], "_plus_one")
            logarithm = emit("Log", [plus_one], "_log")
            maximum = emit("Max", [positive, "swoosh_zero"], "_maximum")
            nodes.append(helper.make_node("Add", [maximum, logarithm], [output], name=node.name))
            counts["swoosh"] += 1
            continue
        raise ValueError(f"Unexpected Where operation: {node.name}")

    if counts != {"attention": 6, "current_chunk": 12, "swoosh": 30, "upsample": 5, "bias_norm": 14}:
        raise ValueError(f"Unexpected encoder revision: {counts}")
    for width in sorted(masks):
        for role in ("keep", "bias"):
            model.graph.input.append(helper.make_tensor_value_info(f"{role}_{width}", TensorProto.FLOAT, [1, 1, width]))
    for name, value in (("swoosh_zero", 0), ("swoosh_one", 1)):
        model.graph.initializer.append(numpy_helper.from_array(np.float32(value), name))
    outputs = [value for value in model.graph.output if value.name != "new_processed_lens"]
    del model.graph.node[:], model.graph.output[:]
    model.graph.node.extend(nodes)
    model.graph.output.extend(outputs)
    return pruning(model)


def calibration(model, directory):
    types = {value.name: value.type.tensor_type for value in model.graph.input}
    for line in (directory / "inputs.txt").read_text().splitlines():
        feed = {}
        for entry in line.split():
            name, filename = entry.split(":=", 1)
            dtype = onnx.helper.tensor_dtype_to_np_dtype(types[name].elem_type)
            values = np.fromfile(directory / Path(filename).name,
                                 dtype="<i4" if np.issubdtype(dtype, np.integer) else "<f4")
            feed[name] = values.astype(dtype).reshape([d.dim_value for d in types[name].shape.dim])
        yield feed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=("encoder", "decoder"))
    parser.add_argument("work", type=Path, help="Directory containing original CPU ONNX and calibration data")
    parser.add_argument("--simplified", type=Path, help="Batch-one onnxsim encoder graph")
    parser.add_argument("--runtime-root", type=Path, required=True)
    args = parser.parse_args()
    if args.graph == "encoder" and not args.simplified:
        parser.error("The encoder needs --simplified")
    path = args.work / "model.onnx"
    cpu, original = cpu_session(path), onnx.load(path)
    source = onnx.load(args.simplified) if args.simplified else onnx.load(path)
    adapted = adapt_encoder(source) if args.graph == "encoder" else adapt_decoder(source)
    target = args.work / "htp"
    target.mkdir(exist_ok=True)
    candidate = target / "model.onnx"
    onnx.save(adapted, candidate)
    feeds = list(calibration(original, args.work / "calibration"))
    sim = cpu_session(candidate)
    adapted_feeds = [htp_feed(args.graph, feed) for feed in feeds]
    worst = 0
    for feed, lowered in zip(feeds, adapted_feeds, strict=True):
        expected = dict(zip((v.name for v in cpu.get_outputs()), cpu.run(None, feed), strict=True))
        result = dict(zip((v.name for v in sim.get_outputs()), sim.run(None, lowered), strict=True))
        actual = htp_outputs(args.graph, feed, result)
        for name, reference in expected.items():
            np.testing.assert_allclose(actual[name], reference, atol=3e-4, rtol=1e-4, err_msg=name)
            worst = max(worst, float(np.max(abs(actual[name] - reference))))
    print(f"{args.graph}: {len(feeds)} FP32 replay cases, max absolute error {worst:.8g}")
    write_inputs(target / "calibration", args.runtime_root / "htp/calibration", adapted_feeds)


if __name__ == "__main__":
    main()
