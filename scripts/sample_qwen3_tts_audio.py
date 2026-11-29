"""Generate a WAV from the pinned Qwen3-TTS ONNX stack with a chosen Code Predictor.

Ports the reference infer_onnx.py pipeline (Talker prefill/decode, 15-step Code
Predictor, vocoder) but accepts a 4-bit rounded copy of the Code Predictor so the
same text can be synthesised with W8/FP32 and W4 weights.
"""

import argparse
import json
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

FRAME_RATE = 12
SAMPLE_RATE = 24000
args_post_process = [True]


def silu(x):
    return x / (1.0 + np.exp(-x))


def text_project(x, fc1_w, fc1_b, fc2_w, fc2_b):
    h = x @ fc1_w.T + fc1_b
    return silu(h) @ fc2_w.T + fc2_b


def load_embeddings(folder):
    config = json.loads((folder / "config.json").read_bytes())
    rows = folder / "text_embedding_rows.npz"
    data = {"config": config,
            "text_emb": None if rows.is_file() else np.load(folder / "text_embedding.npy"),
            "text_rows": np.load(rows) if rows.is_file() else None,
            "fc1_w": np.load(folder / "text_projection_fc1_weight.npy"),
            "fc1_b": np.load(folder / "text_projection_fc1_bias.npy"),
            "fc2_w": np.load(folder / "text_projection_fc2_weight.npy"),
            "fc2_b": np.load(folder / "text_projection_fc2_bias.npy"),
            "talker_codec": np.load(folder / "talker_codec_embedding.npy")}
    indices = sorted(int(path.stem.rsplit("_", 1)[1]) for path in folder.glob("cp_codec_embedding_*.npy"))
    data["cp_embs"] = [np.load(folder / f"cp_codec_embedding_{i}.npy") for i in indices]
    return data


def proj(embs, token_ids):
    ids = np.asarray(token_ids)
    if embs["text_rows"] is not None:
        raw = np.stack([embs["text_rows"][str(int(i))] for i in ids.reshape(-1)]).reshape(*ids.shape, -1)
    else:
        raw = embs["text_emb"][ids]
    out = text_project(raw.astype(np.float32).reshape(-1, raw.shape[-1]), embs["fc1_w"], embs["fc1_b"],
                       embs["fc2_w"], embs["fc2_b"])
    return out.reshape(*ids.shape, -1).astype(np.float32)


def build_prefill(input_ids, speaker, embs, language):
    cfg = embs["config"]
    tc = cfg["talker"]
    hidden = tc["hidden_size"]
    speaker = np.asarray(speaker, np.float32).reshape(1, 1, hidden)
    tts_ids = np.array([[cfg["tts"]["tts_bos_token_id"], cfg["tts"]["tts_eos_token_id"],
                         cfg["tts"]["tts_pad_token_id"]]])
    tts_projs = proj(embs, tts_ids)
    tts_pad, tts_bos = tts_projs[:, 2:3, :], tts_projs[:, 0:1, :]
    if language.lower() == "auto":
        prefix_ids = [tc["codec_nothink_id"], tc["codec_think_bos_id"], tc["codec_think_eos_id"]]
    else:
        prefix_ids = [tc["codec_think_id"], tc["codec_think_bos_id"],
                      tc["codec_language_id"][language.lower()], tc["codec_think_eos_id"]]
    codec_prefix = embs["talker_codec"][prefix_ids]
    codec_pad = embs["talker_codec"][tc["codec_pad_id"]]
    codec_bos = embs["talker_codec"][tc["codec_bos_id"]]
    codec_ie = np.concatenate([codec_prefix.reshape(1, -1, hidden), speaker,
                               codec_pad.reshape(1, 1, hidden), codec_bos.reshape(1, 1, hidden)], axis=1)
    length = codec_ie.shape[1]
    role = proj(embs, input_ids[:, :3])
    text_side = np.concatenate([np.tile(tts_pad, (1, length - 2, 1)), tts_bos], axis=1)
    talker_ie = np.concatenate([role, text_side + codec_ie[:, :-1, :]], axis=1)
    start, end = 3, input_ids.shape[1] - 5
    if end <= start:
        return talker_ie.astype(np.float32), np.array([], np.int64), tts_pad.astype(np.float32), \
            proj(embs, np.array([[cfg["tts"]["tts_eos_token_id"]]])).astype(np.float32)
    first = proj(embs, input_ids[:, start:start + 1])
    prefill = np.concatenate([talker_ie, first + codec_ie[:, -1:, :]], axis=1)
    return (prefill.astype(np.float32), input_ids[:, start + 1:end].squeeze(),
            tts_pad.astype(np.float32), proj(embs, np.array([[cfg["tts"]["tts_eos_token_id"]]])).astype(np.float32))


def quantize_weight(value, axis, bits=4):
    levels = 1 << (bits - 1)
    scale = np.max(np.abs(value), axis=axis, keepdims=True) / (levels - 1)
    scale[scale == 0] = 1e-8
    quantized = np.clip(np.round(value / scale), -(levels - 1), levels - 1) * scale
    return quantized.astype(np.float32)


def build_w4_cp(source, target, bits=4):
    """Per-channel symmetric weight rounding, matching AIMET's per-channel grid."""
    model = onnx.load(source, load_external_data=False)
    entry = None
    for tensor in model.graph.initializer:
        item = {row.key: row.value for row in tensor.external_data}
        if item:
            entry = item
            break
    if entry is None:
        raise SystemExit("Code Predictor weights are not external")
    blob = target.with_name(target.stem + ".data")
    shutil.copyfile(source.parent / entry["location"], blob)
    rounded = 0
    with blob.open("r+b") as stream:
        for tensor in model.graph.initializer:
            if len(tensor.dims) < 2 or tensor.name.startswith("head_") and False:
                continue
            item = {row.key: row.value for row in tensor.external_data}
            if not item:
                continue
            value = np.memmap(source.parent / item["location"], dtype="<f4", mode="r",
                              offset=int(item["offset"]), shape=tuple(int(d) for d in tensor.dims))
            if len(tensor.dims) == 2:
                axis = 1
            elif len(tensor.dims) == 3 and tensor.name == "lm_head_weights":
                axis = 1
            else:
                continue
            stream.seek(int(item["offset"]))
            stream.write(quantize_weight(np.asarray(value), axis, bits).tobytes())
            rounded += 1
    for tensor in model.graph.initializer:
        for row in tensor.external_data:
            if row.key == "location":
                row.value = blob.name
    onnx.save(model, target)
    print(f"{target}: {rounded} weight tensors rounded to {bits} bits per channel")
    return target


def post_process(wav, target_rms=0.10, noise_floor=0.01, knee=0.80, trim_db=35.0):
    """Match the reference pipeline: trim silence, normalise voiced RMS, soft-knee limit."""
    wav = np.asarray(wav, np.float32).copy()
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0:
        floor = peak * 10 ** (-trim_db / 20)
        loud = np.flatnonzero(np.abs(wav) > floor)
        if loud.size:
            wav = wav[loud[0]:loud[-1] + 1]
    voiced = wav[np.abs(wav) > noise_floor]
    if voiced.size:
        rms = float(np.sqrt(np.mean(voiced ** 2)))
        if rms > 1e-8:
            wav = wav * (target_rms / rms)
    mask = np.abs(wav) > knee
    wav[mask] = np.sign(wav[mask]) * (knee + (1 - knee) * np.tanh((np.abs(wav[mask]) - knee) / (1 - knee)))
    return wav


def write_wav(path, samples, rate=SAMPLE_RATE):
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.asarray(samples, np.float32)
    if not args_post_process[0]:
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak > 0:
            samples = samples / peak * 0.9
    pcm = np.clip(samples, -1, 1)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((pcm * 32767).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--language", default="english")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--cp", choices=("fp32", "w8", "w4"), default="fp32")
    parser.add_argument("--cp-model", type=Path, help="Use this Code Predictor ONNX instead of --cp")
    parser.add_argument("--speaker", type=Path, help="Optional [1024] speaker embedding .npy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dump-codes", type=Path, help="Optional NPZ with the per-frame codes")
    parser.add_argument("--raw", action="store_true", help="Skip the reference post-processing")
    parser.add_argument("--save-teacher", type=Path, help="NPZ of per-frame CP inputs and FP32 codes")
    parser.add_argument("--teacher", type=Path, help="Replay the CP on a saved teacher trajectory")
    args = parser.parse_args()
    folder = args.model_dir
    rows_file = folder / "embeddings/text_embedding_rows.npz"
    if not (folder / "embeddings/text_embedding.npy").is_file():
        from scripts.fetch_qwen_tts_embedding_rows import ensure_rows
        fetched, wanted = ensure_rows(folder, args.text, rows_file)
        print(f"text embedding rows: {fetched} fetched, {wanted} used")
    embs = load_embeddings(folder / "embeddings")
    cfg = embs["config"]
    tc, cpc = cfg["talker"], cfg["code_predictor"]
    groups = tc["num_code_groups"]
    eos = tc["codec_eos_token_id"]
    cp_source = folder / "code_predictor.onnx"
    if args.cp_model is not None:
        cp_model = args.cp_model
    elif args.cp == "fp32":
        cp_model = cp_source
    else:
        bits = 4 if args.cp == "w4" else 8
        target = folder / f"code_predictor_{args.cp}.onnx"
        if not target.is_file():
            build_w4_cp(cp_source, target, bits)
        cp_model = target
    if args.speaker is None:
        rng = np.random.default_rng(0)
        speaker = rng.normal(size=tc["hidden_size"]).astype(np.float32)
        speaker /= np.linalg.norm(speaker) / np.sqrt(tc["hidden_size"])
    else:
        speaker = np.load(args.speaker).reshape(-1).astype(np.float32)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    prompt = f"<|im_start|>assistant\n{args.text}<|im_end|>\n<|im_start|>assistant\n"
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].numpy()
    prefill, trailing, tts_pad, _ = build_prefill(input_ids, speaker, embs, args.language)
    print(f"tokens {input_ids.shape[1]}, prefill {prefill.shape[1]}, trailing {len(trailing)}")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CPUExecutionProvider"]
    pre = ort.InferenceSession(str(folder / "talker_prefill.onnx"), options, providers=providers)
    dec = ort.InferenceSession(str(folder / "talker_decode.onnx"), options, providers=providers)
    cp = ort.InferenceSession(str(cp_model), options, providers=providers)
    vocoder = ort.InferenceSession(str(folder / "vocoder.onnx"), options, providers=providers)

    if args.teacher is not None:
        teacher = np.load(args.teacher)
        teacher_codes = []
        for index in range(len(teacher["g0"])):
            g0 = int(teacher["g0"][index])
            tokens = np.zeros(groups, np.int64)
            tokens[0] = g0
            keys = np.zeros((cpc["num_hidden_layers"], 1, cpc["num_key_value_heads"], 0, cpc["head_dim"]), np.float32)
            values = np.zeros_like(keys)
            cp_in = np.concatenate([teacher["hidden"][index].reshape(1, 1, 1024),
                                    embs["talker_codec"][g0].reshape(1, 1, -1).astype(np.float32)], axis=1)
            logits_cp, keys, values = cp.run(None, {"inputs_embeds": cp_in.astype(np.float32),
                                                    "generation_steps": np.array([0], np.int64),
                                                    "past_keys": keys, "past_values": values})
            tokens[1] = int(np.argmax(logits_cp[0, -1, :]))
            for k in range(1, groups - 1):
                emb = embs["cp_embs"][k - 1][tokens[k]].reshape(1, 1, -1).astype(np.float32)
                logits_cp, keys, values = cp.run(None, {"inputs_embeds": emb,
                                                        "generation_steps": np.array([k], np.int64),
                                                        "past_keys": keys, "past_values": values})
                tokens[k + 1] = int(np.argmax(logits_cp[0, 0, :]))
            teacher_codes.append(tokens.copy())
        stacked = np.stack(teacher_codes, 0)
        waveform = vocoder.run(["waveform"], {"codes": stacked.T[None].astype(np.int64)})[0][0, 0]
        args_post_process[0] = not args.raw
        waveform = post_process(waveform) if not args.raw else waveform
        write_wav(args.out, waveform)
        if args.dump_codes:
            np.savez(args.dump_codes, codes=stacked)
        base = np.load(args.teacher)["codes"]
        print(f"{args.out}: teacher frames {len(stacked)}, codes {int((stacked == base).sum())}/{base.size}, cp={args.cp}")
        return

    length = prefill.shape[1]
    mask = np.ones((1, length), np.int64)
    pos = np.arange(length, dtype=np.int64).reshape(1, length)
    outs = pre.run(None, {"inputs_embeds": prefill, "attention_mask": mask,
                          "position_ids": np.stack([pos, pos, pos])})
    logits, hidden = outs[0], outs[1]
    layers = tc["num_hidden_layers"]
    past_keys = np.stack([outs[2 + 2 * i] for i in range(layers)])
    past_values = np.stack([outs[3 + 2 * i] for i in range(layers)])
    talker_hidden = hidden[:, -1:, :]
    suppress = np.zeros(tc["vocab_size"], bool)
    suppress[cpc["vocab_size"]:] = True
    suppress[eos] = False
    codes, teacher_hidden, teacher_g0 = [], [], []
    decode_pos, past_len = length, length
    for step in range(args.frames):
        frame_logits = logits[0, 0, :].astype(np.float64).copy()
        frame_logits[suppress] = -np.inf
        g0 = int(np.argmax(frame_logits))
        if g0 == eos:
            break
        tokens = np.zeros(groups, np.int64)
        tokens[0] = g0
        keys = np.zeros((cpc["num_hidden_layers"], 1, cpc["num_key_value_heads"], 0, cpc["head_dim"]), np.float32)
        values = np.zeros_like(keys)
        cp_in = np.concatenate([talker_hidden, embs["talker_codec"][g0].reshape(1, 1, -1).astype(np.float32)], axis=1)
        cp_logits, keys, values = cp.run(None, {"inputs_embeds": cp_in, "generation_steps": np.array([0], np.int64),
                                                "past_keys": keys, "past_values": values})
        tokens[1] = int(np.argmax(cp_logits[0, -1, :]))
        for k in range(1, groups - 1):
            emb = embs["cp_embs"][k - 1][tokens[k]].reshape(1, 1, -1).astype(np.float32)
            cp_logits, keys, values = cp.run(None, {"inputs_embeds": emb,
                                                    "generation_steps": np.array([k], np.int64),
                                                    "past_keys": keys, "past_values": values})
            tokens[k + 1] = int(np.argmax(cp_logits[0, 0, :]))
        codes.append(tokens.copy())
        teacher_hidden.append(talker_hidden.reshape(1024).copy())
        teacher_g0.append(g0)
        if step < 3:
            print("  frame", step, "g0", g0, "codes", tokens.tolist(), flush=True)
        next_emb = embs["talker_codec"][g0].copy()
        for k in range(1, groups):
            next_emb = next_emb + embs["cp_embs"][k - 1][tokens[k]]
        next_emb = next_emb + (proj(embs, np.array([[trailing[step]]])).astype(np.float32).reshape(-1)
                               if step < len(trailing) else tts_pad.reshape(-1))
        past_len += 1
        step_logits, talker_hidden, past_keys, past_values = dec.run(None, {
            "inputs_embeds": next_emb.reshape(1, 1, -1).astype(np.float32),
            "attention_mask": np.ones((1, past_len), np.int64),
            "position_ids": np.full((3, 1, 1), decode_pos, np.int64),
            "past_keys": past_keys, "past_values": past_values})
        logits = step_logits
        decode_pos += 1
        if step % 6 == 5:
            print(f"  {step + 1} frames", flush=True)
    if not codes:
        raise SystemExit("The Talker produced no frames")
    stacked = np.stack(codes, 0)
    waveform = vocoder.run(["waveform"], {"codes": stacked.T[None].astype(np.int64)})[0][0, 0]
    args_post_process[0] = not args.raw
    waveform = post_process(waveform) if not args.raw else waveform
    write_wav(args.out, waveform)
    if args.save_teacher:
        np.savez(args.save_teacher, hidden=np.stack(teacher_hidden), g0=np.array(teacher_g0),
                 codes=stacked)
    if args.dump_codes:
        np.savez(args.dump_codes, codes=stacked)
    print(f"{args.out}: {len(stacked)} frames, {len(waveform) / SAMPLE_RATE:.2f}s, cp={args.cp}")


if __name__ == "__main__":
    main()
