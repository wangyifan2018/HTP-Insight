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


VIEW_OPS = ("Cast", "Reshape", "Unsqueeze", "Squeeze", "Identity")


def align_views(encodings, model):
    """Copy the nearest upstream encoding onto tensors that only reshape or cast.

    QAIRT folds these view ops; when the folded tensor keeps its own encoding but
    the hardware reuses the input buffer, the difference between the two zero
    points shows up as a constant shift on device. Giving the view the upstream
    grid makes the fold harmless (and is a no-op for a true requantization).
    """
    graph = onnx.load(model, load_external_data=False).graph
    rows = {row["name"]: dict(row) for row in encodings}
    producers = {output: node for node in graph.node for output in node.output}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def ancestor(name, seen=None):
        if name in rows:
            return name
        seen = set() if seen is None else seen
        if name in seen:
            return None
        seen.add(name)
        node = producers.get(name)
        if node is None:
            return None
        if node.op_type in VIEW_OPS:
            return ancestor(node.input[0], seen)
        if node.op_type == "Concat":
            sources = {ancestor(source, seen) for source in node.input}
            sources.discard(None)
            return sources.pop() if len(sources) == 1 else None
        return None

    def view_source(name):
        """Nearest quantized grid behind a view op, or None for a real compute op."""
        node = producers.get(name)
        if node is None:
            return None
        if node.op_type in VIEW_OPS:
            return ancestor(node.input[0])
        if node.op_type == "Concat":
            sources = {ancestor(source) for source in node.input}
            sources.discard(None)
            return sources.pop() if len(sources) == 1 else None
        return None

    changed = []
    for row in encodings:
        source = view_source(row["name"])
        if source is None or source == row["name"]:
            continue
        target = rows[source];
        if isinstance(target["y_scale"], list) or isinstance(row["y_scale"], list):
            continue
        if row["y_scale"] == target["y_scale"] and row.get("y_zero_point") == target.get("y_zero_point"):
            continue
        updated = rows[row["name"]]
        updated["y_scale"] = target["y_scale"]
        if "y_zero_point" in target:
            updated["y_zero_point"] = target["y_zero_point"]
        else:
            updated.pop("y_zero_point", None)
        updated["output_dtype"] = target.get("output_dtype", row.get("output_dtype", "uint16"))
        changed.append(row["name"])
    return list(rows.values()), sorted(changed)


def _repeat_pairs(graph):
    producers = {output: node for node in graph.node for output in node.output}
    for node in graph.node:
        if node.op_type != "Reshape" or len(node.output) != 1:
            continue
        chain, name, seen = [], node.input[0], set()
        while name in producers and name not in seen:
            seen.add(name)
            parent = producers[name]
            repeated = parent.op_type in ("Unsqueeze", "Identity", "Expand") or (
                parent.op_type == "Concat" and len(set(parent.input)) == 1)
            if not repeated:
                break
            chain.append(name)
            name = parent.input[0]
        if chain:
            yield node.output[0], name, chain


def align_repeat_sources_1p0(document, model):
    """The 1.0.0 schema needs the same repeat-grid alignment as 2.0.0."""
    graph = onnx.load(model, load_external_data=False).graph
    rows = {row["name"]: row for row in document["activation_encodings"]}
    changed = []
    for consumer, source, chain in _repeat_pairs(graph):
        target = rows.get(consumer)
        if target is None or target.get("bw") != 16 or not target.get("is_sym") is False:
            pass
        if target is None or source not in rows:
            continue
        target = rows[consumer]
        current = rows[source]
        if (current.get("scale") == target.get("scale") and current.get("offset") == target.get("offset")
                and current.get("is_sym") == target.get("is_sym")):
            continue
        for name in [source, *chain]:
            row = rows[name]
            for key in ("bw", "dtype", "is_sym", "scale", "offset", "enc_type"):
                if key in target:
                    row[key] = target[key]
            changed.append(name)
    return document, sorted(set(changed))


def align_repeat_sources(encodings, model):
    """Push a symmetric consumer grid back onto the repeated KV-concat source.

    QAIRT folds the GQA head repeat. When the concat keeps an asymmetric grid and
    the consumer (P@V) expects a symmetric one, the folded copy reinterprets the
    buffer and shifts the cached positions by (zero_point_in - zero_point_out) *
    scale. Moving the consumer grid onto the concat makes the fold exact.
    """
    graph = onnx.load(model, load_external_data=False).graph
    producers = {output: node for node in graph.node for output in node.output}
    rows = {row["name"]: dict(row) for row in encodings}
    changed = []
    for node in graph.node:
        if node.op_type != "Reshape" or len(node.output) != 1 or node.output[0] not in rows:
            continue
        target = rows[node.output[0]]
        if isinstance(target["y_scale"], list) or target.get("y_zero_point") not in (32768, None):
            continue
        chain, name, seen = [], node.input[0], set()
        while name in producers and name not in seen:
            seen.add(name)
            parent = producers[name]
            repeated = parent.op_type in ("Unsqueeze", "Identity", "Expand") or (
                parent.op_type == "Concat" and len(set(parent.input)) == 1)
            if not repeated:
                break
            chain.append(name)
            name = parent.input[0]
        if name not in rows or not chain:
            continue
        source = rows[name]
        if source["y_scale"] == target["y_scale"] and source.get("y_zero_point") == target.get("y_zero_point"):
            continue
        for row_name in [name, *chain]:
            row = rows[row_name]
            row["y_scale"] = target["y_scale"]
            if "y_zero_point" in target:
                row["y_zero_point"] = target["y_zero_point"]
            else:
                row.pop("y_zero_point", None)
            changed.append(row_name)
    return list(rows.values()), sorted(set(changed))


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
    cli.add_argument("--dlc-info", type=Path)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--align-views-target", type=Path)
    cli.add_argument("--align-repeats", type=Path, help="Write encodings with repeat sources on the consumer grid")
    cli.add_argument("--align", type=Path, help="Write alias-consistent encodings here")
    cli.add_argument("--strategy", choices=("max", "min"), default="max")
    cli.add_argument("--align-views", action="store_true",
                     help="Give view ops (Cast/Reshape/Unsqueeze/Squeeze/Identity) their upstream grid")
    args = cli.parse_args()
    raw = json.loads(args.encodings.read_bytes())
    if raw.get("version") == "1.0.0":
        if not args.align_repeats:
            raise SystemExit("1.0.0 encodings are only supported for --align-repeats")
        encodings = None
    else:
        encodings = raw["encodings"]
    dlc = read_dlc_info(args.dlc_info) if args.dlc_info else {}
    if args.dlc_info and not dlc:
        raise SystemExit("No tensor encodings found in the DLC info log")
    groups = alias_groups(args.model)
    if dlc and encodings:
        report = audit(encodings, dlc, groups)
        report.update(encodings=str(args.encodings), dlc_info=str(args.dlc_info), model=str(args.model),
                      alias_groups=len(groups))
        print(f"{report['scale_mismatch_count']} scale mismatches, {len(report['split_alias_groups'])} split alias groups, "
              f"{len(report['dropped_tensors'])} encodings folded away")
        if args.report:
            atomic_write(args.report, encode(report))
    if args.align:
        if not encodings:
            raise SystemExit("--align needs 2.0.0 encodings")
        aligned, changed = align(encodings, dlc, groups, args.strategy)
        write_encodings(args.encodings, aligned, args.align)
        print(f"{args.align} ({len(changed)} alias tensors aligned to the {args.strategy} scale)")
    if args.align_repeats:
        if raw.get("version") == "1.0.0":
            aligned, changed = align_repeat_sources_1p0(raw, args.model)
            atomic_write(args.align_repeats, encode(aligned))
        else:
            aligned, changed = align_repeat_sources(encodings, args.model)
            write_encodings(args.encodings, aligned, args.align_repeats)
        print(f"{args.align_repeats} ({len(changed)} repeat-source tensors on the consumer grid)")
    if args.align_views:
        if not encodings:
            raise SystemExit("--align-views needs 2.0.0 encodings")
        aligned, changed = align_views(encodings, args.model)
        target = args.align_views_target or args.encodings.with_name(args.encodings.stem + "-views.encodings")
        write_encodings(args.encodings, aligned, target)
        print(f"{target} ({len(changed)} view tensors aligned to the upstream grid)")


if __name__ == "__main__":
    main()
