"""Audit AIMET W8A16 encodings against a compiled DLC and align quantizer aliases.

The Code Predictor step graph carries tensors that the QAIRT converter folds
away (numerical Cast nodes are "interpreted at conversion time") or views
(Reshape). AIMET assigns the same encoding to the members of such a group, so
widening one member's activation range silently changes the surviving tensor in
the DLC while the CPU Q/DQ simulation keeps the other member's range. This
script reports every such divergence, and can rewrite the encodings so that all
members share one range.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx

from htp_insight.core import atomic_write, encode

ENCODING = re.compile(
    r"(\S+) encoding : bitwidth (\d+), min (-?[\d.]+), max (-?[\d.]+), scale ([\d.eE+-]+), offset (-?[\d.]+)"
)
SCALAR = (int, float)


def read_encodings(path):
    return json.loads(Path(path).read_bytes())["encodings"]


def write_encodings(source, rows, target):
    document = json.loads(Path(source).read_bytes())
    document["encodings"] = rows
    atomic_write(target, encode(document))


def read_dlc_info(path):
    """Return {tensor: encoding} for the encodings the converter finally applied."""
    text = Path(path).read_text(errors="replace")
    found = {}
    for match in ENCODING.finditer(text):
        found.setdefault(match.group(1), {
            "bitwidth": int(match.group(2)), "min": float(match.group(3)), "max": float(match.group(4)),
            "scale": float(match.group(5)), "offset": float(match.group(6)),
        })
    return found


def alias_groups(model):
    """Group activation tensors that QAIRT may collapse into one tensor."""
    graph = onnx.load(model, load_external_data=False).graph
    parents, seen = {}, set()

    def find(name):
        while parents.get(name, name) != name:
            name = parents[name]
        return name

    def union(left, right):
        seen.update((left, right))
        left, right = find(left), find(right)
        if left != right:
            parents[right] = left

    for node in graph.node:
        if node.op_type in ("Cast", "Reshape") and len(node.output) == 1 and node.input and node.input[0]:
            union(node.input[0], node.output[0])
    groups = defaultdict(list)
    for name in seen:
        groups[find(name)].append(name)
    return [sorted(members) for members in groups.values() if len(members) > 1]


def audit(encodings, dlc, groups):
    rows = {row["name"]: row for row in encodings}
    report = {
        "encoding_rows": len(encodings),
        "dlc_tensors": len(dlc),
        "matched_tensors": sum(name in dlc for name in rows),
        "dropped_tensors": sorted(n for n in rows if n not in dlc),
    }
    offset_mismatches, scale_mismatches, ratios = [], [], Counter()
    for name, row in rows.items():
        if name not in dlc or not isinstance(row["y_scale"], SCALAR):
            continue
        expected = 0.0 if "y_zero_point" not in row else -row["y_zero_point"]
        if abs(dlc[name]["offset"] - expected) > 1e-6:
            offset_mismatches.append({"tensor": name, "dlc_offset": dlc[name]["offset"], "expected": expected})
        ratio = dlc[name]["scale"] / row["y_scale"]
        ratios[round(ratio, 6)] += 1
        if abs(ratio - 1) > 1e-5:
            scale_mismatches.append({"tensor": name, "dlc_scale": dlc[name]["scale"],
                                     "encoding_scale": row["y_scale"], "ratio": ratio})
    report["offset_mismatches"] = offset_mismatches
    report["scale_ratios"] = dict(sorted(ratios.items()))
    report["scale_mismatches"] = scale_mismatches
    report["scale_mismatch_count"] = len(scale_mismatches)
    split = []
    for members in groups:
        scalar = [rows[name] for name in members
                  if name in rows and isinstance(rows[name]["y_scale"], SCALAR)]
        if len({row["y_scale"] for row in scalar}) < 2:
            continue
        split.append({"tensors": [row["name"] for row in scalar],
                      "encoding_scales": [row["y_scale"] for row in scalar],
                      "dlc_scales": [dlc[row["name"]]["scale"] if row["name"] in dlc else None for row in scalar],
                      "folded": [row["name"] not in dlc for row in scalar]})
    report["split_alias_groups"] = split
    report["drop_suffixes"] = dict(Counter(name.rsplit("/", 1)[-1] for name in report["dropped_tensors"]
                                           if not name.startswith("onnx::")).most_common())
    return report


def align(encodings, dlc, groups, strategy):
    rows = {row["name"]: dict(row) for row in encodings}
    changed = []
    for members in groups:
        group = [rows[name] for name in members
                 if name in rows and isinstance(rows[name]["y_scale"], SCALAR)]
        if len({row["y_scale"] for row in group}) < 2:
            continue
        # The DLC already applies the widest member because the folded Cast's
        # output encoding wins. "max" reproduces that; "min" recovers the
        # calibrated range that AIMET measured for the same values.
        target = (max if strategy == "max" else min)(row["y_scale"] for row in group)
        for row in group:
            if row["y_scale"] != target:
                row["y_scale"] = target
                changed.append(row["name"])
    return list(rows.values()), sorted(changed)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--encodings", type=Path, required=True)
    cli.add_argument("--dlc-info", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--align", type=Path, help="Write alias-consistent encodings here")
    cli.add_argument("--strategy", choices=("max", "min"), default="max")
    args = cli.parse_args()
    encodings = read_encodings(args.encodings)
    dlc = read_dlc_info(args.dlc_info)
    if not dlc:
        raise SystemExit("No tensor encodings found in the DLC info log")
    groups = alias_groups(args.model)
    report = audit(encodings, dlc, groups)
    report.update(encodings=str(args.encodings), dlc_info=str(args.dlc_info), model=str(args.model),
                  alias_groups=len(groups))
    print(f"{report['scale_mismatch_count']} scale mismatches, {len(report['split_alias_groups'])} split alias groups, "
          f"{len(report['dropped_tensors'])} encodings folded away")
    if args.report:
        atomic_write(args.report, encode(report))
    if args.align:
        aligned, changed = align(encodings, dlc, groups, args.strategy)
        write_encodings(args.encodings, aligned, args.align)
        print(f"{args.align} ({len(changed)} alias tensors aligned to the {args.strategy} scale)")


if __name__ == "__main__":
    main()
