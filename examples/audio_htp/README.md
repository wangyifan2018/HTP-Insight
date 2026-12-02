# Smart Turn 和 Zipformer 的 Android HTP 示例

运行目标为 SM6650 / Hexagon V73，使用 QAIRT 2.50.40.260831。两个示例都从音频文件开始，在同一台 Android 设备上运行 ONNX Runtime CPU 和 QNN HTP Context。Python 宿主负责特征提取和 Zipformer 的关键词搜索。Android runner 使用预分配的输入输出，计时只覆盖设备上的 `Ort::Session::Run` 或 `QnnGraph_execute`。

## 准备环境

从仓库根目录开始。使用项目 Python 环境中的 ONNX / ORT，再安装音频和数据依赖。校准使用单独的 AIMET ONNX 2.44.0 Python 环境。

```sh
.venv/bin/python -m pip install soundfile scipy kaldi-native-fbank pyarrow
export QAIRT_SDK_ROOT="$PWD/runs/qairt/sdk/2.50.40.260831"
export AIMET_PY="$PWD/runs/aimet-env/bin/python"
export WORK=runs/audio-htp
export SOURCES=runs/downloads/audio-examples
mkdir -p "$WORK" "$SOURCES"
```

转换器需要能运行 QAIRT Linux Python 模块。以下命令使用本工作区已有的 Linux arm64 转换容器。Linux 主机也可以配置 SDK 的环境变量后直接运行对应工具。容器中的校准文件路径以 `/repo` 为根。

```sh
qairt() {
  docker run --rm --platform linux/arm64 \
    -v "$PWD:/repo" -v "$QAIRT_SDK_ROOT:/opt/qairt:ro" -w /repo \
    htp-insight-qairt:2.50.40 sh -ec '
      export PATH=/opt/qairt-venv/bin:$PATH PYTHONPATH=/opt/qairt/lib/python
      export QNN_SDK_ROOT=/opt/qairt QAIRT_SDK_ROOT=/opt/qairt
      export LD_LIBRARY_PATH=/opt/qairt/lib/aarch64-oe-linux-gcc11.2
      exec "$@"
    ' qairt "$@"
}
convert_htp() {
  qairt /opt/qairt/bin/aarch64-oe-linux-gcc11.2/qairt-converter \
    -i "$1" -o "$3/model.dlc" --target_backend HTP \
    --onnx_skip_simplification --enable_framework_trace --quantization_overrides "$2"
  .venv/bin/python -m examples.audio_htp.prepare_context "$3/model.dlc" "$3" --sdk "$QAIRT_SDK_ROOT"
}
```

`quantize.py` 以 AIMET 的 8-bit 权重、16-bit 激活校准，导出 `model.encodings`，再把 Tanh / Sigmoid 的输出编码固定为 V73 的 U16 网格，生成 `htp.encodings` 后交给 `qairt-converter`。两个示例使用同一流程。

下载 Maven Central 的 [ONNX Runtime Android 1.23.2 AAR](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar)，提取头文件和 Android arm64 库。用 Android NDK 构建设备 runner。本次使用 NDK 28.2.13676358。

```sh
ORT_ANDROID="$SOURCES/ort-android"
mkdir -p "$ORT_ANDROID/lib"
curl -fL https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar \
  -o "$ORT_ANDROID/ort.aar"
unzip -o "$ORT_ANDROID/ort.aar" 'headers/*' -d "$ORT_ANDROID"
unzip -p "$ORT_ANDROID/ort.aar" jni/arm64-v8a/libonnxruntime.so > "$ORT_ANDROID/lib/libonnxruntime.so"
# Mac NDK 的 prebuilt 子目录为 darwin-x86_64，Linux 为 linux-x86_64。
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android24-clang++" \
  -O2 -std=c++17 -static-libstdc++ \
  -I"$QAIRT_SDK_ROOT/include/QNN" -I"$ORT_ANDROID/headers" \
  examples/audio_htp/android_graph.cpp \
  -L"$QAIRT_SDK_ROOT/lib/aarch64-android" -L"$ORT_ANDROID/lib" \
  -lQnnSystem -lonnxruntime -ldl -o "$WORK/android_graph"
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android24-clang++" \
  -O2 -std=c++17 -static-libstdc++ \
  -I"$QAIRT_SDK_ROOT/include/QNN" -I"$ORT_ANDROID/headers" \
  examples/audio_htp/android_audio_bench.cpp \
  -L"$QAIRT_SDK_ROOT/lib/aarch64-android" -L"$ORT_ANDROID/lib" \
  -lQnnSystem -lonnxruntime -ldl -o "$WORK/android_audio_bench"
```

如果已有 `runs/audio-htp/android_graph` 和对应目录下的 `context.bin`，可以跳过下载、转换和编译，直接执行后两节的运行命令。下面的运行命令默认探测 ADB，必要时传入 `--adb`、`--serial`。所有权重、语音、编译产物和评估数据保存在 `runs/`。

## Smart Turn v3.2

使用 Pipecat 官方 revision `f766f81d3cfdf7737ac64aad813d91bbfd56bf93` 的 FP32 文件 `smart-turn-v3.2-gpu.onnx`，SHA-256 为 `ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be`。文件名中的 GPU 是发布版本标识，这个 FP32 文件也作为 CPU 基线。可选官方 INT8 文件 `smart-turn-v3.2-cpu.onnx` 的 SHA-256 为 `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`。 [Pipecat 模型文件](https://huggingface.co/pipecat-ai/smart-turn-v3/tree/f766f81d3cfdf7737ac64aad813d91bbfd56bf93)

复现实测用 [官方 v3.2-test 的首个 parquet shard](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test/blob/c195b72f66eb9c845d7e943d0bae6eafa2084069/data/train-00000-of-00010.parquet)。取两个 row groups 各 32 条，分别作校准和留出评估。也可用本地代表性音频生成校准输入。模型输入固定为 `[1,80,800]`，宿主计算最近 8 秒的 16 kHz log-Mel 特征。

```sh
smart="$WORK/smart_turn"
mkdir -p "$smart"
REV=f766f81d3cfdf7737ac64aad813d91bbfd56bf93
mkdir -p "$SOURCES/smart-turn-v3.2"
for target in gpu cpu; do
  curl -fL "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/$REV/smart-turn-v3.2-$target.onnx" \
    -o "$SOURCES/smart-turn-v3.2/smart-turn-v3.2-$target.onnx"
done
.venv/bin/python -m onnxruntime.tools.make_dynamic_shape_fixed \
  --input_name input_features --input_shape 1,80,800 \
  "$SOURCES/smart-turn-v3.2/smart-turn-v3.2-gpu.onnx" "$smart/model.onnx"
.venv/bin/python -m onnxruntime.tools.make_dynamic_shape_fixed \
  --input_name input_features --input_shape 1,80,800 \
  "$SOURCES/smart-turn-v3.2/smart-turn-v3.2-cpu.onnx" "$smart/official_qdq.onnx"
.venv/bin/python -m examples.audio_htp.smart_turn_samples \
  "$SOURCES/train-00000-of-00010.parquet" "$smart/samples"
.venv/bin/python -m examples.audio_htp.calibrate smart_turn "$smart" \
  "$smart/samples/calibration/"*.flac --runtime-root "/repo/$smart"
"$AIMET_PY" -m examples.audio_htp.quantize "$smart/model.onnx" "$smart/calibration" "$smart/aimet"
convert_htp "$smart/model.onnx" "$smart/aimet/htp.encodings" "$smart/aimet"
```

如需精确复现校准输入顺序，按 `samples/calibration/labels.json` 中的 `file` 顺序传入 32 条音频。实际文件都为 FLAC。HTP 使用 W8A16，端点概率大于 0.5 判为完成。

```sh
.venv/bin/python -m examples.audio_htp.run smart_turn "$smart" --variant aimet \
  --sdk "$QAIRT_SDK_ROOT" --executable "$WORK/android_graph" \
  --ort-lib "$ORT_ANDROID/lib/libonnxruntime.so" --cpu-int8 "$smart/official_qdq.onnx" \
  --audio "$smart/samples/evaluation" --labels "$smart/samples/evaluation/labels.json" \
  --output "$smart/comparison"
```

单条音频可省略标签，直接指定 `--audio` 目录下的文件。以下用评估集第一条作为最小运行：

```sh
.venv/bin/python -m examples.audio_htp.run smart_turn "$smart" --variant aimet \
  --sdk "$QAIRT_SDK_ROOT" --executable "$WORK/android_graph" \
  --ort-lib "$ORT_ANDROID/lib/libonnxruntime.so" \
  --audio "$smart/samples/evaluation" \
  --wav 00d94a7b-97a9-4331-b7b0-458851b627c5.flac \
  --repeats 1 --output "$smart/smoke"
```

完整运行会保存概率、标签对照和 raw timing samples。

## Zipformer 中英唤醒词

使用官方 `sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20` 包中的 FP32 `chunk-16-left-64` 权重，官方归档 SHA-256 为 `68447f4fbc67e70eee3a93961f36e81e98f47aef73ce7e7ca00885c6cd3616a6`。以 encoder、decoder、joiner 三张图分别生成 Context。每次 encoder 接受 45 帧，推进 32 帧，持续回写流式状态。 [官方发布包与示例](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/)

```sh
zip_name=sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20
zip_src="$SOURCES/$zip_name"
zip_work="$WORK/zipformer"
curl -fL "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/$zip_name.tar.bz2" \
  -o "$SOURCES/$zip_name.tar.bz2"
tar -xjf "$SOURCES/$zip_name.tar.bz2" -C "$SOURCES"
for graph in encoder decoder joiner; do
  mkdir -p "$zip_work/$graph"
  .venv/bin/python -m onnxruntime.tools.make_dynamic_shape_fixed --dim_param N --dim_value 1 \
    "$zip_src/$graph-epoch-13-avg-2-chunk-16-left-64.onnx" "$zip_work/$graph/model.onnx"
done
.venv/bin/python -m examples.audio_htp.calibrate zipformer "$zip_work" \
  "$zip_src/test_wavs/zh_0.wav" "$zip_src/test_wavs/zh_1.wav" "$zip_src/test_wavs/zh_2.wav" \
  --runtime-root "/repo/$zip_work" --tokens "$zip_src/tokens.txt" \
  --keywords "$zip_src/test_wavs/keywords.txt"
qairt /opt/qairt-venv/bin/python -m onnxsim \
  "$zip_work/encoder/model.onnx" "$zip_work/encoder/simplified.onnx"
.venv/bin/python -m examples.audio_htp.adapt_zipformer encoder "$zip_work/encoder" \
  --runtime-root "/repo/$zip_work/encoder" --simplified "$zip_work/encoder/simplified.onnx"
.venv/bin/python -m examples.audio_htp.adapt_zipformer decoder "$zip_work/decoder" \
  --runtime-root "/repo/$zip_work/decoder"
for graph in encoder decoder; do
  lowered="$zip_work/$graph/htp"
  "$AIMET_PY" -m examples.audio_htp.quantize "$lowered/model.onnx" "$lowered/calibration" "$lowered"
  convert_htp "$lowered/model.onnx" "$lowered/htp.encodings" "$lowered"
done
joiner="$zip_work/joiner"
"$AIMET_PY" -m examples.audio_htp.quantize "$joiner/model.onnx" "$joiner/calibration" "$joiner/htp"
convert_htp "$joiner/model.onnx" "$joiner/htp/model.encodings" "$joiner/htp"
```

Encoder 适配把左上下文 padding mask 和 processed length 更新移到宿主，将 upsample 的 Expand 改为重复 Concat，把 Swoosh 的溢出保护写成数值稳定的 softplus，并将 BiasNorm 的逆平方根写成除法和平方根。Decoder 给 embedding 表增加零行，用 token ID + 1 替代负 token 的浮点掩码。适配脚本先在 CPU 对照原图验证 FP32 输出，再写出用于 AIMET 的输入。运行时的 encoder 状态保留并反馈到下一块。关键词采用同一 batch-one 实现，原生 sherpa-onnx 的 beam 可批处理多个候选。

```sh
.venv/bin/python -c 'import numpy as np, soundfile as sf, sys; sf.write(sys.argv[1], np.zeros(32000), 16000)' \
  "$zip_src/test_wavs/silence.wav"
.venv/bin/python -m examples.audio_htp.run zipformer "$zip_work" --variant htp \
  --sdk "$QAIRT_SDK_ROOT" --executable "$WORK/android_graph" \
  --ort-lib "$ORT_ANDROID/lib/libonnxruntime.so" --audio "$zip_src/test_wavs" \
  --tokens "$zip_src/tokens.txt" --keywords "$zip_src/test_wavs/keywords.txt" \
  --labels examples/audio_htp/zipformer-labels.json \
  --wav en_0.wav --wav en_1.wav --wav zh_3.wav --wav zh_4.wav --wav zh_5.wav --wav zh_6.wav --wav silence.wav \
  --output "$zip_work/comparison"
```

单条音频的最小运行：

```sh
.venv/bin/python -m examples.audio_htp.run zipformer "$zip_work" --variant htp \
  --sdk "$QAIRT_SDK_ROOT" --executable "$WORK/android_graph" \
  --ort-lib "$ORT_ANDROID/lib/libonnxruntime.so" --audio "$zip_src/test_wavs" \
  --tokens "$zip_src/tokens.txt" --keywords "$zip_src/test_wavs/keywords.txt" \
  --wav en_0.wav --repeats 1 --output "$zip_work/smoke"
```

报告保存唤醒词序列、匹配输入的逐张量误差和每张图的时延。单帧或单 chunk 推理耗时与 320 ms 流式步长分别记录。

### 优化版本：batch-4 joiner 与 W16 decoder/joiner

joiner 只有 3 个节点，固定 batch one 时每次调用的固定开销占主导。`batch_joiner.py` 从 baseline 的 48 条单样本校准生成 batch-4 ONNX 和 12 组校准：

```sh
.venv/bin/python -m examples.audio_htp.batch_joiner \
  "$zip_src/joiner-epoch-13-avg-2-chunk-16-left-64.onnx" \
  "$zip_work/joiner/calibration" "$zip_work/joiner/batch4" --batch 4
```

decoder 和 joiner 改用 W16 权重，encoder 保持 W8：

```sh
dec="$zip_work/decoder/htp"
"$AIMET_PY" -m examples.audio_htp.quantize "$dec/model.onnx" "$dec/calibration" \
  "$zip_work/decoder/htp16" --weight-bits 16
convert_htp "$dec/model.onnx" "$zip_work/decoder/htp16/htp.encodings" "$zip_work/decoder/htp16"
jo="$zip_work/joiner"
"$AIMET_PY" -m examples.audio_htp.quantize "$jo/batch4/model.onnx" "$jo/batch4/calibration" \
  "$zip_work/joiner/htp4w16" --weight-bits 16
convert_htp "$jo/batch4/model.onnx" "$zip_work/joiner/htp4w16/htp.encodings" "$zip_work/joiner/htp4w16"
for graph in encoder decoder joiner; do mkdir -p "$zip_work/$graph/optimized"; done
cp "$zip_work/encoder/htp/context.bin" "$zip_work/encoder/optimized/context.bin"
cp "$zip_work/decoder/htp16/context.bin" "$zip_work/decoder/optimized/context.bin"
cp "$zip_work/joiner/htp4w16/context.bin" "$zip_work/joiner/optimized/context.bin"
```

用 `--variant optimized` 运行上一节命令，并保留 `--wav zh_6.wav`。`run.py` 从 Context 的 joiner 输入形状自动识别 batch 4，不需要额外参数。

optimized 在 7 条（6 条正样本加静音）上 7/7 一致，argmax 247/247；baseline 7/7、argmax 246/247。decoder MAE 0.01799 -> 0.00360，joiner logit MAE 0.03740 -> 0.00219。按 320 ms 块折算 p50 12.22 -> 10.15 ms，joiner 调用 13.9 -> 8.0 次/块，Context 合计 5.34 -> 5.53 MB。详细表格和负对照见 [实测记录](../../docs/experiments/audio-htp.md)。

## 真机端到端性能

`android_audio_bench.cpp` 在 Android 进程内执行 CPU/HTP 图和 Zipformer KWS 解码；`scripts/benchmark_audio_android.py` 从真实音频生成特征、推送到设备、运行基准并汇总 JSON。设备侧时间覆盖完整每音频循环，宿主特征时间单列。

- [Smart Turn 真机报告](../../docs/experiments/smart-turn-htp-realtime.md)
- [Zipformer 真机报告](../../docs/experiments/zipformer-htp-realtime.md)

报告里有完整的复跑命令。构建基准使用上面的 `android_audio_bench` 命令；脚本也支持 `--build --ndk "$ANDROID_NDK_ROOT"`。

## 图级实测结果

同机 CPU FP32 对照的完整表格和逐张量误差见 [真机验收数据](../../docs/experiments/audio-htp.md)。Smart Turn 的 HTP p50 为 23.16 ms，CPU FP32 为 246.89 ms，32/32 判定一致；Zipformer baseline 在 7 条上 7/7 一致、joiner argmax 246/247，优化版 7/7、argmax 247/247，320 ms 块估算 12.22 -> 10.15 ms。所有时延只覆盖设备端同步图调用。
