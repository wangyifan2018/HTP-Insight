"""Extract the two disjoint Smart Turn splits used by the HTP example."""
import argparse
import json
from pathlib import Path
from uuid import UUID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="First parquet shard of smart-turn-data-v3.2-test")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import pyarrow.parquet as pq

    data = pq.ParquetFile(args.parquet)
    for index, name in enumerate(("calibration", "evaluation")):
        directory = args.output / name
        directory.mkdir(parents=True, exist_ok=True)
        rows = data.read_row_group(index, columns=["audio", "id", "endpoint_bool", "language"]).slice(0, 32)
        labels = []
        for row in rows.to_pylist():
            audio = row["audio"]
            suffix = Path(audio["path"] or "").suffix.lower()
            if suffix not in (".wav", ".flac"):
                raise ValueError(f"Unexpected audio extension: {suffix}")
            filename = f"{UUID(row['id'])}{suffix}"
            (directory / filename).write_bytes(audio["bytes"])
            labels.append({"file": filename, "id": row["id"], "endpoint_bool": row["endpoint_bool"],
                           "language": row["language"]})
        (directory / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")


if __name__ == "__main__":
    main()
