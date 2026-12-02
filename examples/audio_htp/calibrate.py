"""Write representative raw calibration tensors for the QAIRT quantizer."""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .features import read_audio, smart_turn_features, zipformer_features
from .zipformer import detect, keywords_from_file


def cpu_session(path, threads=1):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def write_inputs(directory, target, records):
    directory.mkdir(parents=True, exist_ok=True)
    lines = []
    for number, record in enumerate(records):
        entries = []
        for name, data in record.items():
            # QAIRT lowers the two Zipformer INT64 interfaces to INT32.
            dtype = "<i4" if np.issubdtype(data.dtype, np.integer) else "<f4"
            filename = f"{number:03d}-{name}.raw"
            np.ascontiguousarray(data, dtype=dtype).tofile(directory / filename)
            entries.append(f"{name}:={target / filename}")
        lines.append(" ".join(entries))
    (directory / "inputs.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("smart_turn", "zipformer"))
    parser.add_argument("work", type=Path, help="Directory containing batch-one ONNX files")
    parser.add_argument("wav", type=Path, nargs="+")
    parser.add_argument("--runtime-root", type=Path, required=True,
                        help="Absolute path to work as seen by qairt-quantizer")
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--keywords", type=Path)
    args = parser.parse_args()
    if args.example == "smart_turn":
        write_inputs(args.work / "calibration", args.runtime_root / "calibration",
                     ({"input_features": smart_turn_features(read_audio(path))} for path in args.wav))
        return
    if not (args.tokens and args.keywords):
        parser.error("Zipformer calibration needs --tokens and --keywords")
    graphs = {name: cpu_session(args.work / name / "model.onnx") for name in ("encoder", "decoder", "joiner")}
    shapes = {value.name: value.shape for value in graphs["encoder"].get_inputs()}
    keywords, unknown = keywords_from_file(args.tokens, args.keywords)
    records = {name: [] for name in graphs}

    def run(graph, inputs):
        records[graph].append(inputs)
        session = graphs[graph]
        outputs = session.run(None, inputs)
        return dict(zip((value.name for value in session.get_outputs()), outputs, strict=True))

    for path in args.wav:
        detect(run, shapes, zipformer_features(read_audio(path)), keywords, unknown)
    for name, feeds in records.items():
        selected = [feeds[i] for i in np.linspace(0, len(feeds) - 1, min(48, len(feeds)), dtype=int)]
        write_inputs(args.work / name / "calibration", args.runtime_root / name / "calibration", selected)


if __name__ == "__main__":
    main()
