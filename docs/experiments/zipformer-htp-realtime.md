# Zipformer 中英 KWS 真机端到端音频性能

2026-12-03 在 HONOR MTN-AN80（SM6650、Hexagon V73、Android 16）实测。设备侧 C++ 基准加载 CPU FP32 三张 ONNX 和优化后的 HTP Context，在 Android 进程内完成流式 encoder、decoder 和 KWS prefix beam 解码；6 条正样本加 2 秒静音，重复 3 轮。 [设备侧基准源码](../../examples/audio_htp/android_audio_bench.cpp) · [宿主测试脚本](../../scripts/benchmark_audio_android.py)

## 口径

- HTP 为 `optimized` 变体：encoder W8A16，decoder/joiner W16，joiner 固定 batch 4。CPU 为原始 FP32 batch-one ONNX。
- 每次检测处理完整音频：45 帧 encoder 输入、32 帧推进，状态逐块回写；KWS 搜索与 joiner 调用都在设备进程内。
- `device_us` 覆盖完整流式检测（图执行 + C++ 解码）；`graph_us` 只覆盖图执行；`decode_us = device_us - graph_us` 是设备侧解码和状态/张量处理；`feature_us` 是宿主 kaldi fbank；`pipeline_us = feature_us + device_us`。RTF 以音频时长为分母。
- 音频 2.0–16.715 秒；所有时延不含 ADB 传输、进程加载和模型准备。

## 结果

| 后端 | feature p50 | graph p50 | graph p95 | device p50 | device p95 | decode p50 | pipeline p50 | RTF | 逐音频一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 | 3.683 ms | 215.440 ms | 688.274 ms | 222.093 ms | 705.792 ms | 6.710 ms | 225.776 ms | 0.0448 | 21/21 |
| HTP optimized | 3.683 ms | 133.064 ms | 439.616 ms | 180.358 ms | 650.138 ms | 48.909 ms | 184.041 ms | 0.0397 | 21/21 |

图执行 p50 为 CPU 的 1/1.62，完整设备循环为 1/1.23。HTP 的图时延更低，但设备侧解码/状态处理 p50 为 48.9 ms，明显高于 CPU 的 6.7 ms；在 16.7 秒的 en_1 上，这一宿主开销抵消了大部分图收益，设备 p95 为 650.1 ms，比 CPU 的 705.8 ms 低约 8%。HTP 的 RTF 为 0.0397（约 25.2 倍实时），CPU 为 0.0448（约 22.3 倍实时）。

| 音频 | 时长 | CPU 平均设备 | HTP 平均设备 | HTP pipeline | HTP RTF | 检测结果 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| en_0.wav | 6.625 s | 289.4 ms | 252.5 ms | 264.5 ms | 0.0399 | LIGHT_UP |
| en_1.wav | 16.715 s | 706.7 ms | 650.6 ms | 664.3 ms | 0.0397 | LOVELY_CHILD |
| zh_3.wav | 8.030 s | 351.1 ms | 314.3 ms | 320.8 ms | 0.0399 | 文森特卡索、法国 |
| zh_4.wav | 4.599 s | 222.0 ms | 172.7 ms | 176.4 ms | 0.0384 | 蒋友伯、女儿 |
| zh_5.wav | 4.153 s | 182.3 ms | 165.0 ms | 168.4 ms | 0.0405 | 周望军、落实 |
| zh_6.wav | 3.546 s | 152.3 ms | 139.6 ms | 142.5 ms | 0.0402 | 朱丽楠 |
| silence.wav | 2.000 s | 102.4 ms | 69.5 ms | 71.3 ms | 0.0357 | 无 |

两后端在 7 条音频、3 轮中均与期望一致（21/21）；静音均无输出。优化的数值精度和 argmax 结果见 [优化记录](audio-htp.md#优化batch-4-joiner-与-w16-decoderjoiner)。

## 注意

- 主要收益在 encoder 图；端到端受设备侧 C++ 解码与 QNN 状态/张量处理限制。若把状态和 decoder/joiner I/O 保持量化缓冲，可进一步降低 `decode_us`。
- 特征提取仍在宿主端；设备侧原生 fbank 会增加 CPU 时间，不改变图执行时间。
- 7 条音频是改动验收范围，不代表完整测试集。 [逐音频 JSON](../../runs/audio-htp/realtime/zipformer/report.json)

## 复跑

需要已编译的 `runs/audio-htp/android_audio_bench` 和 `runs/audio-htp/zipformer/*/optimized/context.bin`。从仓库根目录执行：

```sh
export PYTHONPATH="$PWD:runs/audio-htp/python"
SRC=runs/downloads/audio-examples/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20
.venv/bin/python scripts/benchmark_audio_android.py zipformer \
  --work runs/audio-htp/zipformer --variant optimized --audio "$SRC/test_wavs" \
  --wav en_0.wav --wav en_1.wav --wav zh_3.wav --wav zh_4.wav --wav zh_5.wav --wav zh_6.wav --wav silence.wav \
  --tokens "$SRC/tokens.txt" --keywords "$SRC/test_wavs/keywords.txt" \
  --labels examples/audio_htp/zipformer-labels.json \
  --sdk runs/qairt/sdk/2.50.40.260831 \
  --ort-lib runs/downloads/audio-examples/ort-android/lib/libonnxruntime.so \
  --executable runs/audio-htp/android_audio_bench \
  --output runs/audio-htp/realtime/zipformer --repeats 3
```

脚本会生成 fbank 特征、推送模型/Context/特征到 `/data/local/tmp`、在设备上运行 C++ 基准并拉取 TSV，最后写 `report.json`。 [端到端复跑脚本](../../scripts/benchmark_audio_android.py)
