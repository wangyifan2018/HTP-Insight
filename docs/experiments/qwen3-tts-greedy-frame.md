# Qwen3-TTS 0.6B Code Predictor 单图实验

## 依赖与改动

一个音频帧已有 Talker 生成的 codebook 0。Code Predictor 第一次用 `[Talker hidden, embedding(code0)]` 做两 token prefill，选 residual codebook 1。后续 14 次各用上一个 residual code 的对应 embedding，携带 5 层 K/V，并选当前 codebook 对应的 LM head。K/V 序列长度最终为 16。本帧后一步的真实输入依赖前一步 code，仍需按顺序执行。 [固定版本导出的参考实现](https://huggingface.co/romara-labs/Qwen3-TTS-12Hz-0.6B-Base-ONNX/blob/aee727788cab0154fcf663a9cc1aec2616704eca/infer_onnx.py)

将这条依赖链放进一张 ONNX，宿主提交次数从 15 次变成 1 次。两种方案均在图内用选择第一个并列最大值的 ArgMax、真实 codebook embedding 查表与原 KV 更新计算，Transformer 权重和 RoPE 保持原路径。

| 图 | 实现 | 执行边界 |
| --- | --- | --- |
| Loop | 固定两 token prefill，随后用标准 ONNX Loop 执行 14 步；循环状态含上一 code 与 K/V | QAIRT 2.50.40 转换器未注册 `onnx_loop`，Mac ORT 可运行 |
| 静态展开 | 15 步全部展开，复用同一组 Transformer initializer，每步引用已确定的 LM head，消除原图运行时 head 选择 | QAIRT 2.50.40 转换成约 536 MiB FP32 DLC，SM6650 执行在 Graph Prepare 失败 |

两个导出返回 `codes[1,15]`、各步最后一位置的 logits 和最终 K/V 供验收。初始输入 `prefix_embeds[1,2,1024]` 的构造属于调用方。 [ONNX Loop 接口](https://onnx.ai/onnx/operators/onnx__Loop.html)

## 2026-11-28 实测

用同一固定版本的真实 Code Predictor 和 SHA-256 校验的真实 residual embedding，输入为 12 个确定性合成前缀。两图分别通过 **180/180** 个 greedy code 逐元素匹配。Logits、最终 key 和 value 的最大绝对误差均为 **0**。对照中最小 top-1 / top-2 logit 间隔为 **0.003845**。这次验证没有运行完整 TTS 音频链。

在 Mac 的 ORT CPU 1.20.1、单线程、图优化关闭、预打包和 arena 关闭的条件下，每方案取 20 个计时帧。正向与反向方案块各预热 3 帧，任一时间仅保留一个 ORT Session。计时不含构建模型或加载 Session。

| 测量项 | 宿主 ORT 调用/帧 | p50 | p95 |
| --- | ---: | ---: | ---: |
| 原 15 步 Python 调用 | 15 | 440.83 ms | 462.72 ms |
| 单图 Loop | 1 | 434.75 ms | 461.28 ms |
| 静态展开 | 1 | 431.52 ms | 449.32 ms |

原路径在 15 个 `session.run` 时间区间之外的 Python 组装、选码和查表 p50 为 **0.50 ms**。区间内部同时包含 ORT 提交和模型计算，无法从本次计时单独量出 HTP RPC 开销。静态展开在这个 Mac 配置下 p50 下降 **2.11%**，并同时改变了 LM head 的选取方式，无法将差值归给单一因素。

SM6650 设备日志显示 `createGraphsFromIrGraph failed` 和 `Graph Prepare failure`。本次静态展开未得到可用的 HTP 延迟，设备给出的日志未指明失败的具体算子。先前单步 W8A16 的首层 FP16 RMSNorm 校验问题有独立证据。 [逐帧数值与原始样本](../../runs/qwen3-tts-0.6b/greedy-frame/results.json) · [Loop 转换日志](../../runs/qwen3-tts-0.6b/greedy-frame/qaairt/loop-convert.log) · [展开转换日志](../../runs/qwen3-tts-0.6b/greedy-frame/qaairt/unrolled-convert.log) · [设备日志](../../runs/qwen3-tts-0.6b/greedy-frame/qaairt/unrolled-device.log) · [先前单步预检](qwen3-tts-code-predictor.md)

## 重跑与部署验收

```bash
.venv/bin/python -m scripts.fuse_qwen3_tts_cp --mirror --cases 12 --repeats 20
```

脚本将模型和外置张量放在同一 Inbox 子目录。可用 `--prefixes <prefixes.npy>` 传入从实际 Talker 缓存的 FP32 `[N,1,2,1024]` 前缀。用真实前缀验收时先逐步检查 15 个 code，再用同设备、相同量化、同样的预热和模型常驻条件测 15 次宿主调用与静态单调用的整帧 p50/p95。设备端优先解决 CP 单步的整数路径，随后验证静态展开中 ArgMax、Gather 和中间 KV 均在目标后端执行。固定容量 KV 和消除 Host/Device 往返可分别做后续 A/B。

如果生产 CP 使用 temperature/top-k/top-p，greedy 等价性只覆盖改用 greedy 后的基线。要保留现有采样，应为每帧提供 15 个相同的随机数，在图内复用原过滤、归一化和选码约定，再逐步对照回放的 code。优化保留采样时，仍需用整句音频核查模型质量。投机路径需要将提议与验证合入同一次设备提交，并单独测接受率和回退成本。
