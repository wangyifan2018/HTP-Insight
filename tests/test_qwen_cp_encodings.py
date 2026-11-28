import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from scripts.audit_qwen_cp_encodings import alias_groups, align, audit


def encoding(name, scale, zero=None):
    row = {"name": name, "output_dtype": "uint16", "y_scale": scale}
    if zero is not None:
        row["y_zero_point"] = zero
    return row


def dlc_entry(name, scale, offset):
    return {"bitwidth": 16, "min": 0.0, "max": scale * 65535, "scale": scale, "offset": offset}


def model_with_cast(path):
    graph = h.make_graph(
        [h.make_node("Cast", ["residual"], ["view"], name="cast", to=T.FLOAT),
         h.make_node("Relu", ["view"], ["out"], name="relu")],
        "cast-alias",
        [h.make_tensor_value_info("residual", T.FLOAT, [1, 1, 4])],
        [h.make_tensor_value_info("out", T.FLOAT, [1, 1, 4])],
    )
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)]), path)
    return path


def test_alias_groups_pair_cast_endpoints(tmp_path):
    groups = alias_groups(model_with_cast(tmp_path / "cast.onnx"))
    assert groups == [["residual", "view"]]


def test_audit_reports_widened_alias_and_offset(tmp_path):
    groups = alias_groups(model_with_cast(tmp_path / "cast.onnx"))
    encodings = [encoding("residual", 0.001, 32768), encoding("view", 0.00125), encoding("out", 0.002, 32000)]
    dlc = {"residual": dlc_entry("residual", 0.00125, -32768.0),
           "out": dlc_entry("out", 0.002, -31999.0)}
    report = audit(encodings, dlc, groups)
    assert report["scale_ratios"] == {1.0: 1, 1.25: 1}
    assert [row["tensor"] for row in report["scale_mismatches"]] == ["residual"]
    assert report["offset_mismatches"] == [{"tensor": "out", "dlc_offset": -31999.0, "expected": -32000}]
    assert len(report["split_alias_groups"]) == 1


def test_align_matches_the_compiled_range(tmp_path):
    groups = alias_groups(model_with_cast(tmp_path / "cast.onnx"))
    encodings = [encoding("residual", 0.001), encoding("view", 0.00125)]
    aligned, changed = align(encodings, {}, groups, "max")
    scales = {row["name"]: row["y_scale"] for row in aligned}
    assert scales == {"residual": 0.00125, "view": 0.00125}
    assert changed == ["residual"]
    narrowed, _ = align(encodings, {}, groups, "min")
    assert {row["y_scale"] for row in narrowed} == {0.001}
