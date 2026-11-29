"""Replace per-channel weight scales in a 1.0.0 encodings file by tensor name."""

import argparse
import json
from pathlib import Path

from htp_insight.core import atomic_write, encode


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True, help="Fresh calibration (1.0.0)")
    cli.add_argument("--scales", type=Path, required=True, help="AdaRound encodings (1.0.0)")
    cli.add_argument("--target", type=Path, required=True)
    args = cli.parse_args()
    base = json.loads(args.base.read_bytes())
    other = json.loads(args.scales.read_bytes())
    if base.get("version") != "1.0.0" or other.get("version") != "1.0.0":
        raise SystemExit("Both files must be 1.0.0")
    pool = {row["name"]: row for row in other["param_encodings"] + other["activation_encodings"]}
    replaced = 0
    skipped = 0
    for row in base["param_encodings"]:
        source = pool.get(row["name"])
        if source is None or len(source["scale"]) != len(row["scale"]):
            skipped += 1
            continue
        row["scale"] = source["scale"]
        if len(source.get("offset", [])) == len(row.get("offset", [])):
            row["offset"] = source["offset"]
        replaced += 1
    atomic_write(args.target, encode(base))
    print(f"{args.target}: {replaced} per-channel scale sets replaced, {skipped} kept")


if __name__ == "__main__":
    main()
