"""Prepare comparable SM6650 O3 contexts for split W8 and Seq-MSE Code Predictor."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import onnx

from htp_insight.core import atomic_write, encode
from scripts.fuse_qwen3_tts_cp import STEPS


def parse_steps(text):
    return {int(value) for value in str(text).split(",") if value.strip()}


def build_inputs(models, w8_paths, seqmse, weights_path, output, w8_steps=frozenset()):
    selected = {row["name"]: row for row in seqmse["param_encodings"]}
    if len({path.resolve().parent for path in models}) != 1:
        raise ValueError("All step descriptors must share a directory with their external weights")
    arrays = {}
    weight_blob = output / "seqmse.data"
    with np.load(weights_path, allow_pickle=False) as weights, weight_blob.open("wb") as stream:
        if (seqmse["version"] != "1.0.0" or set(weights.files) != selected.keys()
                or len(selected) != 36 or "head_1" not in selected):
            raise ValueError("Expected the 35 Seq-MSE body tensors and the second codebook head")
        for name in sorted(weights.files):
            row = selected[name]
            if row["bw"] != 4 or not row["is_sym"] or row["enc_type"] != "PER_CHANNEL":
                raise ValueError(f"Expected signed per-channel W4 for {name}")
            array = np.ascontiguousarray(weights[name], dtype="<f4")
            arrays[name] = (array.shape, stream.tell(), array.nbytes)
            stream.write(memoryview(array).cast("B"))

    blob_name = f"cp-seqmse-frame-{output.name}.data"
    linked_blob = models[0].with_name(blob_name)
    # Keep the reference relative to the source ONNX directory as QAIRT expects.
    if linked_blob.is_symlink():
        if linked_blob.resolve() != weight_blob.resolve():
            raise ValueError(f"Conflicting external weights link {linked_blob}")
    else:
        linked_blob.symlink_to(os.path.relpath(weight_blob, linked_blob.parent))
    for step, (model, w8_path) in enumerate(zip(models, w8_paths), 1):
        if step in w8_steps:
            # Keep this step on its W8 baseline weights and encodings.
            yield None, None
            continue
        graph = onnx.load(model, load_external_data=False)
        target = model.with_name(f"{model.stem}.{output.name}-{step:02d}.onnx")
        head = f"head_{step - 1}"
        expected = (selected.keys() - {"head_1"}) | ({head} if step == 2 else set())
        seen = set()
        for tensor in graph.graph.initializer:
            if tensor.name not in expected:
                continue
            shape, offset, length = arrays[tensor.name]
            if tuple(tensor.dims) != shape or not tensor.external_data:
                raise ValueError(f"Unexpected initializer for {tensor.name} at step {step}")
            del tensor.external_data[:]
            for key, value in (("location", blob_name), ("offset", str(offset)), ("length", str(length))):
                entry = tensor.external_data.add()
                entry.key, entry.value = key, value
            seen.add(tensor.name)
        if seen != expected:
            raise ValueError(f"Step {step} is missing Seq-MSE tensors {expected - seen}")
        w8 = json.loads(w8_path.read_bytes())
        if w8["version"] != "2.0.0":
            raise ValueError(f"Expected baseline W8A16 encodings in schema 2.0.0 at step {step}")
        activations, params = [], []
        for row in w8["encodings"]:
            name, scales = row["name"], row["y_scale"]
            if row["output_dtype"] == "uint16" and not isinstance(scales, list):
                activations.append({"name": name, "bw": 16, "dtype": "INT", "enc_type": "PER_TENSOR",
                                    "is_sym": False, "scale": [scales], "offset": [-row.get("y_zero_point", 0)]})
            elif (row["output_dtype"] == "int8" and "y_zero_point" not in row
                  and isinstance(scales, list) and name in expected | {head}):
                if name in selected:
                    if len(scales) != len(selected[name]["scale"]):
                        raise ValueError(f"Different channel counts for {name} at step {step}")
                    params.append(selected[name])
                else:
                    params.append({"name": name, "bw": 8, "dtype": "INT", "enc_type": "PER_CHANNEL",
                                   "is_sym": True, "scale": scales, "offset": [-128] * len(scales)})
            else:
                raise ValueError(f"Unexpected baseline encoding at step {step}: {name}")
        if {row["name"] for row in params} != expected | {head}:
            raise ValueError(f"Incorrect weight encodings at step {step}")
        overrides = output / f"seqmse-{step:02d}.encodings"
        atomic_write(overrides, encode({**seqmse, "activation_encodings": activations, "param_encodings": params}))
        atomic_write(target, graph.SerializeToString())
        yield target, overrides


def build_contexts(args, pairs, w8_dlcs):
    work = Path.cwd().resolve()
    sdk = args.sdk.resolve()
    output = args.output
    arm_lib = "/opt/qairt/lib/aarch64-oe-linux-gcc11.2"
    x86_lib = "/opt/qairt/lib/x86_64-linux-clang"

    def container(image, env):
        command = ["docker", "run", "--rm", "-v", f"{work}:/work", "-w", "/work",
                   "-v", f"{sdk}:/opt/qairt:ro"]
        for key, value in env.items():
            command.extend(["-e", f"{key}={value}"])
        return [*command, image]

    def run(command, log):
        with log.open("wb") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"QAIRT exited with {result.returncode}. See {log}")

    def inside(path):
        return f"/work/{path.resolve().relative_to(work)}"

    def compile_context(dlc, target):
        target.mkdir(exist_ok=True, parents=True)
        binary = target / "model.bin"
        binary.unlink(missing_ok=True)
        htp = target / "htp.json"
        graph = re.sub(r"[^A-Za-z0-9_]", "_", dlc.stem)
        atomic_write(htp, encode({
            "graphs": [{"graph_names": [graph], "O": 3, "vtcm_mb": 2}],
            "devices": [{"device_id": 0, "soc_id": 74, "dsp_arch": "v73", "pd_session": "unsigned"}],
        }))
        extensions = target / "backend.json"
        atomic_write(extensions, encode({"backend_extensions": {
            "shared_library_path": f"{x86_lib}/libQnnHtpNetRunExtensions.so", "config_file_path": inside(htp),
        }}))
        run([*container(args.x86_image, {"LD_LIBRARY_PATH": x86_lib}),
             "/opt/qairt/bin/x86_64-linux-clang/qnn-context-binary-generator",
             "--model", f"{x86_lib}/libQnnModelDlc.so", "--dlc_path", inside(dlc),
             "--backend", f"{x86_lib}/libQnnHtp.so", "--config_file", inside(extensions),
             "--output_dir", inside(target), "--binary_file", binary.stem], target / "prepare.log")
        if not binary.is_file():
            raise ValueError(f"Missing Context Binary in {target}")
        return binary

    def candidate(entry):
        step, (source, overrides) = entry
        if source is None:
            return compile_context(w8_dlcs[step - 1], output / f"seqmse-{step:02d}")
        dlc = output / f"seqmse-{step:02d}.dlc"
        run([*container(args.arm_image, {"LD_LIBRARY_PATH": arm_lib, "PYTHONPATH": "/opt/qairt/lib/python",
                                        "QNN_SDK_ROOT": "/opt/qairt", "QAIRT_SDK_ROOT": "/opt/qairt"}),
             "/opt/qairt-venv/bin/python", "/opt/qairt/bin/aarch64-oe-linux-gcc11.2/qairt-converter",
             "--input_network", inside(source), "--output_path", inside(dlc),
             "--onnx_skip_simplification", "--enable_framework_trace", "--target_backend", "HTP",
             "--quantization_overrides", inside(overrides)],
            dlc.with_suffix(".convert.log"))
        result = compile_context(dlc, output / f"seqmse-{step:02d}")
        print(result, flush=True)
        return result

    def baseline(entry):
        step, dlc = entry
        result = compile_context(dlc, output / f"w8-{step:02d}")
        print(result, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        candidates = list(pool.map(candidate, enumerate(pairs, 1)))
        baselines = list(pool.map(baseline, enumerate(w8_dlcs, 1)))
    atomic_write(output / "contexts.json", encode({"w8": list(map(str, baselines)),
                                                  "seqmse": list(map(str, candidates))}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--w8-steps", default="", help="Comma separated step numbers kept on W8")
    for option in ("sdk", "seqmse-encodings", "seqmse-weights", "output"):
        cli.add_argument(f"--{option}", type=Path, required=True)
    for option in ("models", "w8-encodings", "w8-dlcs"):
        cli.add_argument(f"--{option}", type=Path, nargs=STEPS, required=True)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--arm-image", default="htp-insight-qairt:2.50.40")
    cli.add_argument("--x86-image", default="htp-insight-qairt-x86:2.50.40")
    args = cli.parse_args()
    if not 1 <= args.jobs <= STEPS:
        cli.error(f"--jobs must be between 1 and {STEPS}")
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = list(build_inputs(args.models, args.w8_encodings,
                              json.loads(args.seqmse_encodings.read_bytes()), args.seqmse_weights,
                              args.output, parse_steps(args.w8_steps)))
    build_contexts(args, pairs, args.w8_dlcs)


if __name__ == "__main__":
    main()
