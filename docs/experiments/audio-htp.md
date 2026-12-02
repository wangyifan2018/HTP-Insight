# Smart Turn 和 Zipformer 在 SM6650 上的实测

2026-12-03 在 HONOR MTN-AN80（SM6650、Hexagon V73、Android 16）使用 QAIRT 2.50.40.260831、ORT Android 1.23.2 单线程和 AIMET ONNX 2.44.0。CPU 运行原始模型的固定 batch-one ONNX。HTP 执行 W8A16 Context，即 8-bit 权重和 16-bit 激活。Device runner 在进程内保留模型和输入输出缓冲区。时延统计包含同步图调用，特征提取、宿主搜索、设备传输、解码器缓存查找和进程加载独立于该计时。 [权重、转换和运行说明](../../examples/audio_htp/README.md)

## Smart Turn v3.2

用官方测试集首个 shard 的 row group 0 前 32 条校准，row group 1 前 32 条评估。评估集包含 17 条完成和 15 条未完成样本。每版 10 次预热后，32 条音频按每轮轮换的后端次序重复 3 轮，共 96 次计时。参考实现和示例的 log-Mel 输出在 4 条留出音频上逐值一致。

| 版本 | p50 (ms) | p95 (ms) | 与人工标签一致 |
| --- | ---: | ---: | ---: |
| CPU FP32 ONNX | 246.89 | 254.59 | 32/32 |
| 官方 CPU INT8 ONNX | 94.26 | 102.96 | 31/32 |
| HTP W8A16 | 23.16 | 25.82 | 32/32 |

HTP 与 CPU FP32 的判定一致率为 32/32，端点概率 MAE 为 0.001669，最大绝对差为 0.035555。官方 INT8 与 FP32 的判定一致率为 31/32。时延中位数上，HTP 是 CPU FP32 的 1/10.66、官方 CPU INT8 的 1/4.07。32 条留出音频是改动验收的样本范围。同命令复跑保持 32/32、31/32 和相同误差，p50 变化不超过 1.4%。

原始 FP32 和 FP16 DLC 在 V73 图验证失败。官方 INT8 QDQ DLC 导入后仍有未量化节点，设备组图失败。最终从同一 FP32 图用 AIMET 校准 W8A16，通过 QAIRT 导入 encodings，并按后端要求固定 Tanh 与 Sigmoid 的编码。

[Smart Turn Context](../../runs/audio-htp/smart_turn/aimet/context.bin) · [编译回执](../../runs/audio-htp/smart_turn/aimet/prepare.json) · [时延样本和逐音频精度](../../runs/audio-htp/smart_turn/comparison-int8/report.json) · [同命令复跑](../../runs/audio-htp/smart_turn/comparison-final/report.json)

## Zipformer 中英 KWS

使用官方 FP32 chunk-16-left-64 三张 ONNX 图。校准来自官方 `zh_0`、`zh_1`、`zh_2`，包含 CPU 流式 encoder 状态和 decoder / joiner 的输入。评估使用与校准分开的两条英文、三条中文 wav，另加 2 秒合成静音。期望唤醒序列取自官方示例，静音用于验证该输入下无触发。 [sherpa-onnx 官方结果](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/)

FP32 CPU 回放验证了图适配本身，encoder 的 48 组输入最大绝对误差为 0.0001364，decoder 的 25 组输入逐元素一致。首轮 W8A16 在设备上可以完整运行，5 条正样本均漏检，encoder 在同输入下 MAE 约 0.583、最大绝对差约 9.24。只把 encoder 换成 HTP 就可复现漏检，单独替换 decoder 或 joiner 仍能识别所选中英文探针。原始 Pow 图在 AIMET CPU 量化回放中仍能识别 en_0 和 zh_3，量化本身不是漏检原因。

在真机 Optrace 之外加中间输出，首先确认了 embedding 卷积结果大致吻合，随后发现 BiasNorm 的 `Pow(x, -0.5)` 输出失去变化。第一块的 `ReduceMean` 在 CPU 为 11.07–37.43，HTP 为 11.18–37.22。随后的 inverse RMS 在 CPU 为 0.163–0.301，HTP 全为约 0.348。将平方写为乘法，并将 inverse RMS 改为 `Div(1, Sqrt(x))`。换用 16-bit 权重的原始 Pow 对照仍漏检，说明问题来自该算子的 HTP 表达而非权重位宽。

改写后的 W8A16 在 6 条评估音频上恢复全部输出。时延为同一进程内预分配 I/O 的 `graphExecute`，不含特征、传输和解码搜索；encoder 每次处理 45 帧、推进 32 帧，即 320 ms 音频。

| 图 | CPU FP32 p50 (ms) | CPU FP32 p95 (ms) | HTP W8A16 p50 (ms) | HTP W8A16 p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| encoder | 27.44 | 30.21 | 5.01 | 5.50 |
| decoder | 0.78 | 1.22 | 0.85 | 1.23 |
| joiner | 0.26 | 0.51 | 0.48 | 0.91 |

encoder 的中位时延为 CPU 的 1/5.48，单次调用约 5 ms，可覆盖 320 ms 流式步长。decoder 和 joiner 在 HTP 上单次分别慢 0.07 ms 和 0.22 ms；joiner 调用次数最多，端到端收益小于 encoder 单项降幅。

| 版本 | 期望命中 | 与 CPU 序列一致 |
| --- | ---: | ---: |
| CPU FP32 ONNX | 6/6 | — |
| HTP W8A16 | 6/6 | 6/6 |

5 条正样本全部命中期望唤醒词，2 秒静音在两侧均无输出；这 6 条是本次改动验收的样本范围，不替代官方测试集指标。在 en_0 的同一组 CPU 输入上逐张量对照：encoder_out MAE 0.0187、最大绝对差 3.443；decoder_out MAE 0.0180；joiner logit MAE 0.0374，argmax 246/247。首轮漏检时 encoder MAE 为 0.583，改写后下降约 31 倍。

[Encoder Context](../../runs/audio-htp/zipformer/encoder/htp/context.bin) · [编译回执](../../runs/audio-htp/zipformer/encoder/htp/prepare.json) · [最终回执](../../runs/audio-htp/zipformer/comparison-fixed/report.json) · [同命令复跑](../../runs/audio-htp/zipformer/comparison-final/report.json) · [首轮回执](../../runs/audio-htp/zipformer/comparison/report.json) · [替换实验](../../runs/audio-htp/zipformer/probe_mixed.log) · [16-bit 权重对照](../../runs/audio-htp/zipformer/probe-w16.log) · [原始 Pow 的 CPU 量化回放](../../runs/audio-htp/zipformer/probe_pow_aimet.summary) · [BiasNorm 张量探针](../../runs/audio-htp/zipformer/probe_taps2.log)
