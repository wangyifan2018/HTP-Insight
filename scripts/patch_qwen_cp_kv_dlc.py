"""Serialize exact CP bridge indices as native QNN integer Converts.

Run under the QAIRT 2.50.40 converter environment. The original DLC and its
framework trace are retained as build evidence.
"""

import argparse
import json
from pathlib import Path


def patch(graph, plan, ir_graph):
    for bridge in plan["bridges"]:
        name = bridge["cast"]
        cast = graph.get_op(name)
        if cast is None or cast.type != "Cast" or len(cast.inputs()) != 1 or len(cast.outputs()) != 1:
            raise ValueError(f"Unexpected cast configuration for {name}")
        old = cast.inputs()[0]
        adapter = old.get_producer()
        if (adapter is None or adapter.type != "Convert" or len(adapter.inputs()) != 1
                or old.data_type() != ir_graph.QNN_DATATYPE_FLOAT_16):
            raise ValueError(f"Expected the QAIRT FP16 adapter before {name}")
        source = adapter.inputs()[0]
        if (source.name() != bridge["affine"] or source.data_type() != ir_graph.QNN_DATATYPE_UFIXED_POINT_16
                or cast.outputs()[0].data_type() != ir_graph.QNN_DATATYPE_INT_32
                or [consumer.name for consumer in old.get_consumers()] != [name]):
            raise ValueError(f"Unexpected index tensor contract for {name}")
        encoding = source.get_encoding().encInfo
        if encoding.bw != 16 or encoding.scale != 1 or encoding.offset != 0:
            raise ValueError(f"Expected the unit-scale native index grid for {name}")

        cast.replace_input_tensor(old, source)
        if any(consumer.name == name for consumer in old.get_consumers()):
            graph.remove_op_as_consumer(cast, old)
        if not any(consumer.name == name for consumer in source.get_consumers()):
            source.add_consumer(cast)
        graph.prune(adapter, False)
        attrs = ir_graph.IrAttributes()
        attrs.addBool(ir_graph.QNN_OP_CONVERT_PARAM_DYNAMIC_INPUT_DATA, False)
        attrs.addBool(ir_graph.QNN_OP_CONVERT_PARAM_DYNAMIC_OUTPUT_DATA, False)
        graph.replace(cast, ir_graph.ConvertOp(name, attrs))


def freeze_embeddings(graph, path, ir_graph):
    import numpy as np

    names = [f"embed_{index}" for index in range(14)]
    tables = [graph.get_static_tensor(name) for name in names if graph.has_tensor(name)]
    if not tables or any(list(table.dims()) != [2048, 1024] for table in tables):
        raise ValueError("Expected standard Code Predictor embedding tables")
    size = 2048 * 1024 * np.dtype("<f4").itemsize
    if path.stat().st_size != len(names) * size:
        raise ValueError("Expected all 14 FP32 storage tables from the split runner")
    reference = np.memmap(path, dtype="<f4", mode="r", shape=(len(names), 2048, 1024))
    for table in tables:
        name = table.name()
        if table.data_type() != ir_graph.QNN_DATATYPE_UFIXED_POINT_16:
            raise ValueError(f"Expected uint16 data for {name}")
        quantization = table.get_encoding()
        encoding = quantization.encInfo
        scale = np.float32(encoding.scale)
        if not np.isfinite(scale) or scale <= 0 or encoding.bw != 16:
            raise ValueError(f"Expected a valid A16 encoding for {name}")
        units = reference[int(name.removeprefix("embed_"))] / scale - np.float32(encoding.offset)
        data = np.clip(np.floor(units.astype(np.float64) + 0.5), 0, 65535).astype(np.uint16)
        changes = int(np.count_nonzero(table.get_data() != data))
        if not changes:
            continue
        graph.update_tensor_name(name, name + "_converter_original")
        graph.add_static_tensor(name, data, table.data_type(), table.unquantized_data_type(), True,
                                table.is_quantizable(), quantization, table.axis_format(), table.src_axis_format())
        replacement = graph.get_static_tensor(name)
        if not np.array_equal(replacement.get_data(), data):
            raise RuntimeError(f"Native embedding data did not round-trip for {name}")
        for consumer in list(table.get_consumers()):
            consumer.replace_input_tensor(table, replacement)
            if any(op.name == consumer.name for op in table.get_consumers()):
                graph.remove_op_as_consumer(consumer, table)
            if not any(op.name == consumer.name for op in replacement.get_consumers()):
                replacement.add_consumer(consumer)
        print(f"{name}: aligned {changes} native embedding values")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "plan"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--embeddings", type=Path, help="Match the split runner's uint16 embedding reads")
    args = cli.parse_args()
    if args.source.resolve() == args.target.resolve():
        cli.error("Keep the original DLC and write the patched candidate to a separate file")

    from qti.aisw.converters.common import ir_graph, modeltools

    plan = json.loads(args.plan.read_bytes())
    if not plan.get("bridges"):
        cli.error("Expected at least one generated exact CP KV bridge")
    reader = modeltools.IrDlcReader()
    reader.open(str(args.source))
    graph = reader.get_ir_graph()
    patch(graph, plan, ir_graph)
    if args.embeddings:
        freeze_embeddings(graph, args.embeddings, ir_graph)
    serializer = modeltools.IrDlcSerializer(str(args.target), converterCommandlineString=reader.converter_command())
    if not (serializer.initialize() and serializer.serialize(graph) and serializer.finish()):
        raise RuntimeError(f"Could not serialize {args.target}")
    print(f"{args.target}: {len(plan['bridges'])} native integer index converts")


if __name__ == "__main__":
    main()
