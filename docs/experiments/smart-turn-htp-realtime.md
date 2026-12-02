# Smart Turn v3.2 真机端到端音频性能

2026-12-03 在 HONOR MTN-AN80（SM6650、Hexagon V73、Android 16）实测。设备侧 C++ 基准在 Android 进程内加载 CPU ONNX 和 HTP W8A16 Context，按真实音频文件逐条执行；32 条留出音频重复 3 轮，共 96 次/后端。 [设备侧基准源码](../../examples/audio_htp/android_audio_bench.cpp) · [宿主测试脚本](../../scripts/benchmark_audio_android.py)

## 口径

- 模型为 Pipecat Smart Turn v3.2 FP32 固定输入 `[1,80,800]`。HTP 为 W8A16 Context；CPU 为原始 FP32 ONNX，另附官方 INT8 QDQ 参考。
- 每次推理消费最近 8 秒窗口。音频长度 3.52–13.96 秒，窗口外部分按示例的特征边界截断或补零。
- `device_us` 是设备进程内一次同步图调用；`feature_us` 是宿主 Python log-Mel；`pipeline_us = feature_us + device_us`。RTF 以 8 秒窗口为分母。ADB 传输、进程加载和模型准备不在计时内。
- CPU 单线程。设备端每个后端独立进程，输入输出缓冲区预分配。

## 结果

| 后端 | feature p50 | device p50 | device p95 | pipeline p50 | pipeline p95 | RTF | 标签一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 | 1.491 ms | 240.548 ms | 241.405 ms | 242.061 ms | 244.040 ms | 0.0303 | 96/96 |
| CPU INT8 | 1.491 ms | 92.874 ms | 96.064 ms | 94.460 ms | 97.580 ms | 0.0118 | 93/96 |
| HTP W8A16 | 1.491 ms | 17.661 ms | 19.279 ms | 19.246 ms | 20.795 ms | 0.00241 | 96/96 |

HTP 的设备侧中位时延是 CPU FP32 的 1/13.62，pipeline 是 1/12.58；相对官方 CPU INT8 的 pipeline 为 1/4.91。HTP 的 RTF 约 0.00241，即 8 秒窗口约 415 倍实时，吞吐约 52 次/秒；CPU FP32 约 33 倍实时，CPU INT8 约 85 倍实时。

三条后端在 32 条音频上的判定保持一致：CPU FP32 和 HTP 均为 32/32；官方 INT8 为 31/32。端点概率的逐音频误差沿用 [模型实测记录](audio-htp.md#smart-turn-v32)：HTP 对 CPU FP32 的 MAE 为 0.001669，最大绝对差为 0.035555。

## 注意

- 这里的设备时间是模型图调用；log-Mel 仍在宿主端，设备侧若改为原生特征提取会增加 CPU 时间，但不改变图执行时间。
- RTF 按模型固定的 8 秒窗口计算，不按单条音频的实际长度；Smart Turn 每条推理都消费同一窗口。
- 32 条音频是现有测试集的留出子集，不代表完整生产分布。 [逐音频 JSON](../../runs/audio-htp/realtime/smart_turn/report.json)

## 复跑

需要已编译的 `runs/audio-htp/android_audio_bench`、`runs/audio-htp/smart_turn/model.onnx`、`aimet/context.bin` 和 `official_qdq.onnx`。从仓库根目录执行：

```sh
export PYTHONPATH="$PWD:runs/audio-htp/python"
.venv/bin/python scripts/benchmark_audio_android.py smart_turn \
  --work runs/audio-htp/smart_turn \
  --audio runs/audio-htp/smart_turn/samples/evaluation \
  --labels runs/audio-htp/smart_turn/samples/evaluation/labels.json \
  --cpu-int8 runs/audio-htp/smart_turn/official_qdq.onnx \
  --sdk runs/qairt/sdk/2.50.40.260831 \
  --ort-lib runs/downloads/audio-examples/ort-android/lib/libonnxruntime.so \
  --executable runs/audio-htp/android_audio_bench \
  --output runs/audio-htp/realtime/smart_turn --repeats 3
```

脚本会生成特征、推送模型和音频特征到 `/data/local/tmp`、在设备上运行 C++ 基准并拉取 TSV，最后写 `report.json`。 [端到端复跑脚本](../../scripts/benchmark_audio_android.py)
