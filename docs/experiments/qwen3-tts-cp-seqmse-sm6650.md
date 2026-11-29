# Qwen3-TTS 0.6B CP 分步 Seq-MSE 真机验收

2026-11-29 在 HONOR MTN-AN80（SM6650、Hexagon V73）使用 QAIRT 2.50.40.260831 实测。**整帧 p50 降低 42.3%，逐码一致和自由运行语音均未通过。** [结构化实测记录](evidence/qwen3-tts-cp-seqmse-sm6650.json)

## 实验设置

- 模型为 Qwen3-TTS-12Hz-0.6B-Base-ONNX，固定导出版本 `aee727788cab0154fcf663a9cc1aec2616704eca`。32 个真实 Talker 前缀中，12 个来自确定性的合成 codec prompt，20 个来自通用多语种文本首帧，文本组使用零 speaker embedding。合成 prompt 经过真实模型前向。 [留出文本](evidence/qwen3-tts-cp-holdout-prompts.txt)
- W8 和候选均由 15 个驻留 O3 Context 组成，每帧 15 次 `graphExecute`，配置均为 2 MiB VTCM。两组使用相同的 A16 编码来源、整数 KV 交接和残差 embedding 表。候选的 35 个共享权重和第 2 个 codebook 的 head 使用 Seq-MSE 逐通道 W4。其余 14 个 head 使用 W8。DLC 使用常规存储，离线准备在 V73 上生成紧凑 Context。
- 同一 Android 进程轮换 W8 A、Seq-MSE 和 W8 B 三组。每组预热一遍，计时三遍，每组 96 帧。延迟覆盖 Android 侧 CP 的 15 次执行和张量交接。模型准备、ADB、Talker 和 vocoder 在计时区间外。 [真机运行器](../../scripts/run_qwen_cp_frame_android.py)

## 延迟与精度

| 方案 | 整帧 p50 | 整帧 p95 | `graphExecute` 合计 p50 | Host p50 | Context 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8 A | 207.052 ms | 214.387 ms | 203.121 ms | 3.701 ms | 1,235.9 MB |
| Seq-MSE | 119.523 ms | 121.989 ms | 115.311 ms | 3.677 ms | 645.3 MB |
| W8 B | 206.814 ms | 213.977 ms | 203.031 ms | 3.837 ms | 1,235.9 MB |

W8 A/A 的 p50 相差 0.11%，逐帧重合 96/96。Seq-MSE 通过性能门槛，p95 比两组 W8 中较快的一组低 91.988 ms。Context 小 47.8%，实测降幅集中在 `graphExecute`。计时未单独拆解加速器算子时间和权重搬运。

Seq-MSE 对 W8 的三次重复中共匹配 **153/1440 个残差码、0/96 个完整帧**。候选自身三次输出逐帧一致。下表每个前缀只计一次。每一帧的 15 个 codebook 依次自由反馈，首处失配会改变后续输入。

| 对照 | 逐码一致 | 其中自然文本 | 完整帧 |
| --- | ---: | ---: | ---: |
| HTP Seq-MSE 对 HTP W8 | 51/480 | 37/300 | 0/32 |
| HTP Seq-MSE 对 ORT Seq-MSE（仅权重取整） | 90/480 | 46/300 | 0/32 |
| HTP Seq-MSE 对 ORT FP32 | 41/480 | 35/300 | 0/32 |
| HTP W8 对 ORT FP32 | 121/480 | 88/300 | 0/32 |
| ORT Seq-MSE（仅权重取整）对 ORT FP32 | 34/480 | 22/300 | 0/32 |

对 W8 的 32 个前缀中有 19 个先在第 1 个 codebook 失配，早于第 1 次 KV 跨图交接。第 1 个 codebook 的 head 在两组均为 W8。当前结果支持优先检查 prefill 共享权重的校准域和 A16 数值范围，具体算子仍需逐张量回放定位。之前第 2 步的 12/12 使用固定前缀与历史 KV，只覆盖该步。 [单步验证](qwen3-tts-cp-w4.md#36-seq-mse-的-sm6650-复验)

## 自由运行音频

输入为 “Hello, this is a short test of speech synthesis.”，使用固定种子的合成 speaker embedding、贪心采样和相同的 24 kHz CPU vocoder。Talker 留在 CPU，每帧的 15 个 HTP 输出实际反馈给下一帧，流式运行器在首个留出前缀上复现了批跑的 15 个码。

- `seqmse-htp.wav` 为候选真机 CP，达到 60 帧上限，输出 4.773 秒。单条 Whisper tiny 转写只得到 “Hello.”。
- `fp32-cpu.wav` 为同句 CPU 对照，38 帧，输出 2.695 秒，转写完整。它原先带有 Seq-MSE 文件名。复核发现 ONNX 中的外部文件引用统一后描述完全相同，外部权重文件逐字节等于原始 CP。本次将该音频标为 FP32，并在数值对照中使用显式取整后的 CPU 模型。
- 上表的 CPU Seq-MSE 以传给 QAIRT 的逐通道 scale 和有符号范围取整 35 个共享矩阵及 packed head 的 15 个切片。ORT 激活仍为 FP32，适用于单独观察权重扰动。 [CPU 参考实现](../../scripts/reference_qwen_cp_frame.py)

单条转写用于试听验收，无法评价总体语音质量。音频和逐帧代码保存在本地 `runs/qwen3-tts-0.6b/htp-seqmse-frame/`。

## 复跑

在仓库根目录执行。需本地保存同版本 ONNX 与外部权重、A16 编码和 W8 DLC。前两步使用既有分块归约 prefill 和单 token decode，步骤 3–15 使用对齐编码的单步图。Seq-MSE 需要第 2 步的 `decode-seqmse.encodings` 和 `decode-seqmse-weights.npz`。准备 CP 和 Talker/vocoder 的固定版本资源，安装音频入口所需的 `transformers`。 [W8 分步准备](qwen3-tts-cp-htp.md#复跑) · [Seq-MSE 校准](qwen3-tts-cp-w4.md#48-seqmse推荐的第一步46-秒)

```bash
export QAIRT_SDK_ROOT=runs/qairt/sdk/2.50.40.260831
export NDK_CLANGXX=/path/to/ndk/bin/aarch64-linux-android28-clang++
bash scripts/reproduce_qwen_cp_seqmse_frame.sh prefixes
bash scripts/reproduce_qwen_cp_seqmse_frame.sh build
bash scripts/reproduce_qwen_cp_seqmse_frame.sh benchmark
bash scripts/reproduce_qwen_cp_seqmse_frame.sh audio
bash scripts/reproduce_qwen_cp_seqmse_frame.sh report
```

已有同组前缀可跳过 `prefixes`，已有两组离线 Context 和 `contexts.json` 可跳过 `build`。编译镜像为 `htp-insight-qairt:2.50.40`（arm64，QAIRT Python 依赖装在 `/opt/qairt-venv`）和 `htp-insight-qairt-x86:2.50.40`（amd64，QAIRT host 工具依赖）。SDK 以只读方式挂载到 `/opt/qairt`。复跑阶段串行执行，默认一次编译一个图，音频生成限制每个 ONNX session 使用 2 个 CPU 线程。重新生成输入或编码时使用新的 `CP_SEQMSE_OUTPUT`，避免复用旧的 CPU 结果。

本地报告位于 `report.json`，保留原始 `device/frames.csv` 与 `device/summary.json`。对照仓库里的实测记录核对输入哈希、计时口径和一致性结果。模型、SDK、音频和逐帧输出由本地工作区保存。 [复跑入口](../../scripts/reproduce_qwen_cp_seqmse_frame.sh)
