"""Rewrite AIMET 2.0.0 encodings into the 1.0.0 schema QAIRT reads per-bitwidth."""

import argparse
import json
from pathlib import Path

from htp_insight.core import atomic_write, encode

BITS = {"int4": 4, "int8": 8, "uint8": 8, "int16": 16, "uint16": 16}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--target", type=Path, required=True)
    args = cli.parse_args()
    document = json.loads(args.source.read_bytes())
    if document.get("version") != "2.0.0":
        raise SystemExit("Expected a 2.0.0 encodings file")
    activations, params = [], []
    for row in document["encodings"]:
        bits = BITS.get(row["output_dtype"])
        if bits is None:
            raise ValueError(f"Unknown dtype {row['output_dtype']} for {row['name']}")
        scale = row["y_scale"]
        zero = row.get("y_zero_point")
        per_channel = isinstance(scale, list)
        if per_channel:
            zeroes = zero if isinstance(zero, list) else [0] * len(scale)
            params.append({"name": row["name"], "bw": bits, "dtype": "INT", "is_sym": True,
                           "scale": list(scale), "offset": [-int(z) for z in zeroes],
                           "enc_type": "PER_CHANNEL"})
        else:
            # AIMET marks unsigned activations asymmetric with the zero point in
            # the offset, even when the zero point is 0; only int8/int4 weights
            # are symmetric.
            unsigned = row["output_dtype"].startswith("uint")
            activations.append({"name": row["name"], "bw": bits, "dtype": "INT",
                                "is_sym": not unsigned,
                                "scale": [scale], "offset": [-(zero or 0)],
                                "enc_type": "PER_TENSOR"})
    atomic_write(args.target, encode({"version": "1.0.0", "activation_encodings": activations,
                                      "param_encodings": params}))
    widths = {}
    for entry in params + activations:
        widths[entry["bw"]] = widths.get(entry["bw"], 0) + 1
    print(f"{args.target}: {len(activations)} activation rows, {len(params)} param rows, bitwidths {widths}")


if __name__ == "__main__":
    main()
