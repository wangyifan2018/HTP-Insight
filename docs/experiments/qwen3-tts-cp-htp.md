# Qwen3-TTS Code Predictor 的 HTP 整帧优化

目标是在 SM6650 上跑完每帧 15 个 residual code，并与 15 次单步 CP 的 greedy 输出逐码一致。运行条件匹配时，目标为 CP wall time p50 至少下降 5%，收益超过 A/A 波动，p95 无回退。Talker 和音频解码位于 CP 计时区间之外。

## 共享 K/V 的注意力改图

CP 有 16 个 Q head、8 个 K/V head。原 W8A16 图将每组 K/V 重复两次。此前 QAIRT 将其中一处重复折叠为不同量化网格上的存储复用，真机结果通过对齐量化编码修复。本次在同一份已验证的 CP 单步图上比较两个布局。

- `sha` 分别计算 16 个 Q head 的 MatMul、Softmax 和加权求和。同组的两个 head 使用同一组 K/V。
- `grouped` 将同组两个 Q head 放入同一个批量 MatMul 的行轴，保持 K/V 的 batch 维为 8。两 token prefill 在原有加性 mask 的 query 轴上重复 mask 行。单 token 步的全零 mask 仍沿用原图的 Identity。

对于第一步单 token Decode，两个候选在原 12 个留出样本上的 FP32 code、logits 和 K/V 最大绝对误差均为 0。使用真实 Talker ONNX 对合成 codec prompt 生成前缀，K/V 来自 FP32 参考链。单步真机测试使用 QAIRT 2.50.40、Hexagon V73、W8A16 及 `qnn-net-run` Basic profile。SHA 重新校准，grouped 保留原图同名张量的 encodings。

| 单 token 步 | 与 W8A16 单步基线 code 一致 | 与 FP32 code 一致 | HTP 加速器 p50 | NETRUN p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| 已修正 GQA 编码的基线 | 12/12 | 10/12 | 10.865 ms | 12.384 / 12.709 ms |
| SHA | 9/12 | 9/12 | 10.989 ms | 12.093 / 13.057 ms |
| 共享 K/V 的 batched GQA | 12/12 | 10/12 | 11.034 ms | 12.591 / 12.827 ms |

三组各自采集，覆盖同一位置和输入，暂未测同进程配对波动。SHA 的 W8A16 输出与基线存在分歧。Grouped 在这一位置保持逐码一致，单步结果尚无可验收的加速。Grouped 也通过两 token prefill 和最后一个 CP 步的 FP32 验证，各 12/12，所有暴露张量最大绝对误差为 0。

同版本 DLC 拓扑显示，基线有 10 个重复 K/V 的 Concat，两项候选均为 0。基线、SHA 和 grouped 的 attention 作用域分别有 310、525 和 290 个编译图算子。SHA 的拆头产生 160 个 head MatMul 和 80 个 head Softmax。这些计数来自 DLC 拓扑。 [基线 DLC 清单](../../runs/qwen3-tts-0.6b/htp-sha/decode1-emb-vsrc.dlc-info.log) · [SHA DLC 清单](../../runs/qwen3-tts-0.6b/htp-sha/decode1-sha.dlc-info.log) · [Grouped DLC 清单](../../runs/qwen3-tts-0.6b/htp-sha/decode1-grouped-kv.dlc-info.log)

[基线真机](../../runs/qwen3-tts-0.6b/htp-single-step-chunked-custom/decode1-emb-vsrc-device/timing.json) · [SHA 真机](../../runs/qwen3-tts-0.6b/htp-sha/device/timing.json) · [Grouped 真机](../../runs/qwen3-tts-0.6b/htp-sha/grouped-device/timing.json) · [图改写入口](../../scripts/rewrite_qwen_cp_sha.py)

复跑单步改图，目标 ONNX 与源 ONNX 置于同目录，复用外置权重。

```bash
models=runs/inbox/qwen3-tts-0.6b
step=runs/qwen3-tts-0.6b/htp-single-step-chunked-custom
.venv/bin/python -m scripts.rewrite_qwen_cp_sha \
  --source "$models/cp_decode1_emb.onnx" \
  --target "$models/cp_decode1_emb_sha.onnx" \
  --feeds "$step/decode-emb-inputs.npz"
```

## 15 次单步接力与 KV 交接

Android runner 通过 QAIRT 接口加载 15 个已量化 DLC，Graph 和 Context 在同一进程中常驻。每步产出的 code 用于宿主查表，K/V 接入下一步。前两步复用已验证的 prefill 与 embedding-input 单步，后 13 步按各自的 codebook head 和 cache 长度导出。QNN HTP 执行全部 CP 图。

原始交接将 uint16 K/V 解量化成 FP32，再按接收图的编码重新量化。查表实现对每对边界编码预计算 65,536 个相同的浮点往返结果，运行时只读写原生整数。编码相同且全部可能值经基线路径后保持原值时，直接复制。两种实现使用相同图、相同提交次数及同一组量化参数。

三臂在同一进程内轮换顺序。每臂预热一遍全部输入，再按轮次记录 CP wall time、`graphExecute` 累计时间和两者差值。差值覆盖输入打包、embedding 查表、KV 交接与 code 读取。它包含 Android 应用侧工作。Graph 构建、输入传输及文件写出均位于逐帧计时区间外。

| 合成 codec prompt 冒烟集 | Wall p50 / p95 | GraphExecute p50 | 宿主 p50 | 逐帧全对 |
| --- | ---: | ---: | ---: | ---: |
| 浮点交接 A | 292.062 / 302.622 ms | 195.227 ms | 97.196 ms | 基线 |
| 浮点交接 B | 292.508 / 302.394 ms | 195.702 ms | 97.135 ms | 36/36 |
| KV 查表 | 194.455 / 201.385 ms | 190.407 ms | 3.774 ms | 36/36 |

这批输入是 pinned Talker ONNX 从 12 个合成 codec prompt 得出的真实激活，每臂采集 3 轮。A/A wall p50 波动为 0.15%，查表方案 wall p50 下降 33.4%。 [原始计时和逐帧 code](../../runs/qwen3-tts-0.6b/htp-frame-baseline/synthetic-paired/frames.csv) · [测量回执](../../runs/qwen3-tts-0.6b/htp-frame-baseline/synthetic-paired/summary.json)

### 自然文本留出验收

20 条自然文本分别执行 pinned Talker 首帧，覆盖 20 个不同的首帧 token 序列。Talker 使用固定零 speaker embedding。每臂测 6 轮，共 120 次整帧执行。查表路径 **120/120 帧**、**1,800/1,800 个 greedy code** 与 15 次单步浮点交接基线一致。

| 自然文本留出集 | Wall p50 / p95 | GraphExecute p50 | 宿主 p50 | 逐帧全对 |
| --- | ---: | ---: | ---: | ---: |
| 浮点交接 A | 294.896 / 304.393 ms | 195.812 ms | 100.239 ms | 基线 |
| 浮点交接 B | 294.459 / 305.078 ms | 194.243 ms | 100.050 ms | 120/120 |
| KV 查表 | 195.059 / 201.129 ms | 191.009 ms | 3.693 ms | 120/120 |

Wall p50 下降 **33.9%**，超过 **0.15%** 的 A/A 差值。Wall p95 比两个浮点对照都低。六轮的查表方案 p50 均下降。收益集中在宿主 K/V 交接，量化图与 15 次 HTP 提交照常执行。验收覆盖这套 Android runner 的 CP 首帧，生产应用的缓冲绑定、连续音频帧和真实 speaker 条件另需验证。 [留出来源](../../runs/qwen3-tts-0.6b/talker-text-holdout/source.json) · [逐帧计时和 code](../../runs/qwen3-tts-0.6b/htp-frame-baseline/natural-paired/frames.csv) · [测量回执](../../runs/qwen3-tts-0.6b/htp-frame-baseline/natural-paired/summary.json)

### 复跑

用同一模型版本和残差 embedding，复用历史 W8A16 prefill 和第一个单 token CP 步。剩余 DLC 可从以下单步 ONNX 导出。 `work` 中准备原实验的 `calibration.npy`、`holdouts.npy` 和逐层加性 `attention-mask.npy`。

```bash
work=runs/qwen3-tts-0.6b/htp-frame-baseline
.venv/bin/python -m scripts.export_qwen_cp_groups \
  --source "$models/code_predictor.onnx" --out-dir "$models" --work "$work" \
  --bounds 2,3 3,4 4,5 5,6 6,7 7,8 8,9 9,10 10,11 11,12 12,13 13,14 14,15
```

各步用导出时产生的 `group_XX_XX_calibration-feeds.npz` 独立校准，在留出输入上对照 `group_XX_XX_holdout-ref.npz`。使用 [AIMET W8A16 脚本](../../scripts/quantize_qwen_cp_step.py) 生成编码并运行 [编码审计的 `--align-repeats`](../../scripts/audit_qwen_cp_encodings.py)。用同版本 `qairt-converter --target_backend HTP --onnx_skip_simplification --enable_framework_trace --quantization_overrides <aligned-encodings>` 生成 DLC。

自然文本留出前缀由 [采集脚本](../../scripts/sample_qwen_talker_text_prefixes.py) 从 pinned Talker 首帧生成。输入是一行一条的 UTF-8 文本，可提供本地 speaker embedding。读取本地完整 text embedding 时使用 mmap，或按 pinned 版本获取这批 prompt 需要的行。采集环境另需 `transformers`。

```bash
.venv/bin/python -m scripts.sample_qwen_talker_text_prefixes \
  --model-dir "$models" --texts "$prompts" --output "$samples"

decode_steps=()
for n in {03..15}; do
  decode_steps+=("$work/group_${n}_${n}.dlc")
done
.venv/bin/python -m scripts.run_qwen_cp_frame_android \
  --sdk "$QAIRT_SDK_ROOT" --compiler "$NDK_CLANGXX" \
  --prefixes "$samples/prefixes.npy" --input-origin "Pinned Talker natural-text first frames" \
  --masks "$work/attention-mask.npy" --embeddings "$models/cp_greedy_embeddings.data" \
  --dlcs "$step/step-w8a16-tails.dlc" "$step/decode1-emb-vsrc.dlc" "${decode_steps[@]}" \
  --steps 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 \
  --kv-handoff paired --warmup 1 --repeats 6 --output "$work/natural-paired"
```
