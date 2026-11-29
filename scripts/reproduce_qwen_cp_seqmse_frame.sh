#!/usr/bin/env bash
# Run from the repository root. Use one phase at a time.
set -euo pipefail

phase="${1:-}"
python="${HTP_INSIGHT_PYTHON:-.venv/bin/python}"
root="runs/qwen3-tts-0.6b"
models="runs/inbox/qwen3-tts-0.6b"
step="$root/htp-single-step-chunked-custom"
frame="$root/htp-frame-baseline"
out="${CP_SEQMSE_OUTPUT:-$root/htp-seqmse-frame}"
prefixes="${CP_SEQMSE_PREFIXES:-$root/htp-unrolled-match/paired-prefixes.npy}"
mkdir -p "$out"

if [[ "$phase" == "prefixes" ]]; then
  "$python" -m scripts.sample_qwen_talker_prefixes
  "$python" -m scripts.sample_qwen_talker_text_prefixes --model-dir "$models" \
    --texts docs/experiments/evidence/qwen3-tts-cp-holdout-prompts.txt --output "$out/natural"
  "$python" - "$root/talker-prefixes/holdouts.npy" "$out/natural/prefixes.npy" "$prefixes" <<'PY'
from pathlib import Path
import sys

import numpy as np

synthetic, natural, output = map(Path, sys.argv[1:])
output.parent.mkdir(parents=True, exist_ok=True)
np.save(output, np.concatenate([np.load(synthetic, allow_pickle=False), np.load(natural, allow_pickle=False)]))
PY
  exit
fi

case "$phase" in
  build|benchmark|audio|report) ;;
  *) echo "Usage: bash $0 {prefixes|build|benchmark|audio|report}" >&2; exit 2 ;;
esac

if [[ "$phase" == "build" ]]; then
  onnx=("$models/cp_step01_chunked.onnx" "$models/cp_decode1_emb.onnx")
  encodings=("$step/step-w8a16-tails.encodings" "$step/decode-emb-vsrc.encodings")
  dlcs=("$step/step-w8a16-tails.dlc" "$step/decode1-emb-vsrc.dlc")
  for n in $(seq -w 3 15); do
    onnx+=("$models/cp_group_${n}_${n}.onnx")
    encodings+=("$frame/group_${n}_${n}.aligned.encodings")
    dlcs+=("$frame/group_${n}_${n}.dlc")
  done
  "$python" -m scripts.build_qwen_cp_seqmse_frame \
    --sdk "${QAIRT_SDK_ROOT:?Set QAIRT_SDK_ROOT}" --output "$out" \
    --models "${onnx[@]}" --w8-encodings "${encodings[@]}" --w8-dlcs "${dlcs[@]}" \
    --seqmse-encodings "${CP_SEQMSE_ENCODINGS:-$step/decode-seqmse.encodings}" \
    --seqmse-weights "${CP_SEQMSE_WEIGHTS:-$step/decode-seqmse-weights.npz}" \
    ${CP_W8_STEPS:+--w8-steps "$CP_W8_STEPS"}
elif [[ "$phase" == "report" ]]; then
  if [[ ! -s "$out/cpu-reference-rounded.npz" ]]; then
    "$python" -m scripts.reference_qwen_cp_frame --model-dir "$models" --cp-model "$models/code_predictor.onnx" \
      --prefixes "$prefixes" --seqmse-context-build "$out" --output "$out/cpu-reference-rounded.npz"
  fi
  "$python" -m scripts.summarize_qwen_cp_seqmse_frame --device "$out/device" \
    --cpu-reference "$out/cpu-reference-rounded.npz" --synthetic-prefix-count 12 \
    --audio "$out/seqmse-htp.wav" --output "$out/report.json"
else
  common=(--sdk "${QAIRT_SDK_ROOT:?Set QAIRT_SDK_ROOT}" --compiler "${NDK_CLANGXX:?Set NDK_CLANGXX}"
          --masks "$frame/attention-mask.npy" --embeddings "$models/cp_greedy_embeddings.data")
  for arm in w8 seqmse; do
    "$python" -c 'import json,sys; print(*json.load(open(sys.argv[1]))[sys.argv[2]],sep="\n")' \
      "$out/contexts.json" "$arm" > "$out/$arm-contexts.txt"
  done
  w8=()
  seqmse=()
  while IFS= read -r line; do w8+=("$line"); done < "$out/w8-contexts.txt"
  while IFS= read -r line; do seqmse+=("$line"); done < "$out/seqmse-contexts.txt"

  if [[ "$phase" == "benchmark" ]]; then
    "$python" -m scripts.run_qwen_cp_frame_android "${common[@]}" \
      --prefixes "$prefixes" \
      --input-origin "Pinned Talker ONNX: 12 synthetic codec prompt prefixes and 20 natural-text first frames with fixed zero speaker embedding" \
      --dlcs "${w8[@]}" --candidate-dlcs "${seqmse[@]}" \
      --steps 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 --warmup 1 --repeats 3 --output "$out/device"
  else
    "$python" -m scripts.sample_qwen_cp_htp "${common[@]}" --contexts "${seqmse[@]}" \
      --model-dir "$models" --text "Hello, this is a short test of speech synthesis." \
      --frames 60 --check-prefix "$prefixes" --out "$out/seqmse-htp.wav" --dump-codes "$out/seqmse-htp-codes.npz"
  fi
fi
