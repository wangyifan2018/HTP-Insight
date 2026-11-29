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

## 十五步单图的量化边界

旧 W8A16 十五步单图在同样的 12 个合成 codec prompt 前缀上与分步链匹配 **135/180** 个 code、**5/12** 个整帧。单图首步有 138 个同名编码与量化分步图不同。首个单 token 步的 embedding 输入在分步图使用 `4.84295e-6` / `32667` 的 scale / zero point，旧单图查表使用 `6.49701e-6` / `35323`。旧单图还沿用 prefill 输出的 KV 网格，分步路径将其重新量化到下一步输入网格。 [旧图比对回执](../../runs/qwen3-tts-0.6b/htp-frame-baseline/synthetic-paired/unrolled-vs-15-precision.json)

[编码迁移脚本](../../scripts/match_qwen_cp_frame_encodings.py) 从 15 个分步图继承逐步 activation、查表和权重编码。相同物理权重在量化网格相同时共享，三个冲突的使用位置分别绑定独立编码。在变化的 KV 交界可用显式 Q/DQ 或 Clip 表达目的网格。前两步在同进程各跑 24 帧，三种处理均 24/24 帧与基线一致。测试输入来自固定 Talker 与合成 codec prompt。

| 前两步 | CP wall p50 / p95 | 同进程分步 A p50 / p95 |
| --- | ---: | ---: |
| 迁移编码 | 29.514 / 31.554 ms | 26.709 / 28.890 ms |
| 迁移编码 + Clip | 29.466 / 31.899 ms | 26.939 / 29.297 ms |
| 迁移编码 + Q/DQ | 29.518 / 31.907 ms | 26.322 / 27.747 ms |

逐层 batched GQA 在十五步图中改写 75 个 attention 位置。原 12 个样本的 FP32 code、logits 和最终 K/V 最大绝对误差为 0。QAIRT 给首轮候选的 5 个 prefill grouped mask 插入 FP16 转换，SM6650 在 Compose 阶段拒绝执行。将原 mask、Q reshape 和 attention 输出的网格显式传给新张量后，转换日志中的 FP16 回退消失。 [两个 CP 步的 Q/DQ 回执](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix/qdq-paired/summary.json) · [FP16 失败日志](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix/grouped-qdq-paired/device.log)

显式传递 mask 编码后，DLC 仍有五个 prefill `P @ V` 编译为 FP16。旧图在重复 V 后使用下游 MatMul 的对称网格，直接删除重复会让 MatMul 收到 KV 缓存的非对称网格。新图在缓存保持原网格，在 attention 分支独立做重定标。修复后，前两步的 batched GQA 和逐头 SHA 各匹配 **24/24**。两次分步 A 的 p50 分别为 26.474 和 26.864 ms，相应单图 p50 为 27.976 和 28.057 ms。 [Batched GQA 回执](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix/batched_gqa-vgrid-paired/summary.json) · [SHA 回执](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix/sha-vgrid-paired/summary.json)

同一份两步 batched GQA DLC 使用 HTP O3 finalize 后匹配 **24/24** 帧，wall p50/p95 为 **24.933/27.915 ms**。同进程分步 A 为 26.664/29.037 ms，另一组分步对照为 27.505/29.939 ms。O3 配置改变候选的设备端编译策略。 [两步 O3 对照](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix/batched-o3-paired/summary.json) · [Qualcomm HTP finalize 配置](https://workbench.aihub.qualcomm.com/docs/hub/api.html)

尝试将两步图中的五层 K/V 直接连到对应层，移除 10 个按层 Gather，并在各层保留原有的编码边界。24/24 帧逐码一致，默认 finalize 的候选 p50 为 28.610 ms，分步 A 为 27.052 ms。 [按层 KV 对照](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix/layer-cache-vgrid-paired/summary.json)

迁移编码并使用 Clip KV 边界的全十五步单图已在同一个 Android 进程和查表分步基线上完成 A/A 与 A/B。每臂对 12 个合成提示词前缀和 20 个自然文本首帧各跑 3 轮。单图匹配 **1,275/1,440** 个 code、**69/96** 个整帧。逐输入统计，合成提示词为 145/180、6/12，较旧图的 135/180、5/12 提升。自然文本为 280/300、17/20。两组分步对照为 96/96。

| 全十五步 | CP wall p50 / p95 | graphExecute p50 | 宿主 p50 |
| --- | ---: | ---: | ---: |
| 15 次分步 + 查表 A | 195.645 / 201.492 ms | 192.231 ms | 3.725 ms |
| 15 次分步 + 查表 B | 195.997 / 201.364 ms | 192.183 ms | 3.635 ms |
| 单图 + 编码迁移 + Clip | 204.778 / 207.791 ms | 204.594 ms | 0.182 ms |

编码迁移版的前两个 codebook 全匹配。两个输入在第 3 个 codebook 首次偏离，后续步骤出现级联分歧。单图减少了宿主交接时间，其 graphExecute 时间较分步增加约 12.4 ms，整帧 p50 变慢 4.7%。 [原始整帧记录](../../runs/qwen3-tts-0.6b/htp-unrolled-match/full-repeat-clip/frames.csv) · [整帧回执与首次分歧](../../runs/qwen3-tts-0.6b/htp-unrolled-match/full-repeat-clip/summary.json)

用相同的 32 个输入、预热和重复策略，十五步全部采用 batched GQA，候选指定 HTP O3。分步 A 的 wall p50/p95 为 **195.351/201.660 ms**，第二组分步为 **193.794/201.935 ms**，候选为 **185.012/188.505 ms**。相对分步 A，候选 p50 下降 **5.29%**。graphExecute p50 从 191.662 降至 184.861 ms，宿主 p50 从 3.716 降至 0.182 ms。自然文本子集的 wall p50 为 195.118 → 184.947 ms。性能达标，精度为 **1,278/1,440** 个 code、**72/96** 帧全对，16/20 个自然文本输入全对。该对照覆盖 batched GQA 与 O3 的组合。 [整帧 O3 回执](../../runs/qwen3-tts-0.6b/htp-unrolled-match/full-batched-o3/summary.json)

只改后 14 步的 attention、保留原 prefill，继续用 O3。候选 wall p50/p95 为 **184.986/187.728 ms**，分步 A 为 **195.112/202.653 ms**。前两个 codebook 恢复 96/96，但整帧全对降为 **64/96**，总计 **1,259/1,440**，自然文本为 15/20。prefill 布局能解释一处早期分歧，后续步骤的差异仍需处理。 [保留 Prefill 的整帧回执](../../runs/qwen3-tts-0.6b/htp-unrolled-match/full-batched-decode-o3/summary.json)

三步诊断图使用同一套 Android runner 在计时后拉取实际图 I/O，复现原编码迁移版在输入 10 和 12 的第 3 个 codebook 分歧。三例的 prefill logits 和两份 K/V 都逐元素相等。第 2 步的查表结果只有 2–4 个通道差 1 个 W8A16 量化级，logits 平均绝对误差已达到 0.013–0.053，随后在第 3 步改变 top-1。输入 12 的分步 top-1/top-2 间隔为 0.006。 [原始图边界差异](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix3/native-boundary-differences.json)

在同一份 prefill 输出上按分步 runner 重算目的网格，单图首个 Clip 桥每例约有 **129–162 / 10,240** 个 K 元素、**1,224–1,253 / 10,240** 个 V 元素与重算值不同。最大误差约为目的网格的一个量化级。将两步 embedding 表提前按宿主规则制成 uint16 后，三例的 embedding 输入都达到逐元素一致，两个第 3 codebook 失配仍复现。精度隔离应覆盖 KV 桥及独立图和合图中的译码算子。 [KV 重定标误差](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix3/bridge-rounding-evidence.json) · [预量化 embedding 对照](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix3/native-prequantized-embeddings/summary.json)

按分步 runner 相同规则构造的 uint16 LUT 也测试了标准 ONNX `QuantizeLinear → Cast → Gather` 表达。QAIRT 生成 DLC 时插入两个 u16→FP16 转换，SM6650 在 Compose 阶段失败。显式暴露 Q/DQ 桥本身作为诊断输出时，转换器报告该边界无法折叠。 [单图 LUT 转换](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix3/lut.convert.log) · [真机 LUT 日志](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix3/lut-device/device.log) · [Q/DQ 输出探针日志](../../runs/qwen3-tts-0.6b/htp-unrolled-match/prefix3/qdq-bridge-taps.convert.log)

### 权重存储与运行时搬运

15 个分步 DLC 的 `model.params.bin` 合计 **1,211.5 MB**。编码迁移单图为 **175.2 MB**，同名权重在编码一致时重复引用。Batched GQA 将 DLC 中的显式 KV 重复从 150 处降到 0，两个整图版本都保留 555 个 FullyConnected。15 步保持因果链，下一步的 embedding 要等上一步的 ArgMax。共享参数减少了序列化体积，同一块权重在两次运算之间是否驻留 VTCM 仍由调度和片上容量决定。

已有 SM6650 首层 CP MLP Optrace 中，56 个显式标记为 DMA 的 `weights_to_vtcm` 事件分别归属 gate、up 和 down 投影。该记录覆盖首层 MLP。整帧两臂的权重搬运字节数仍未知。用同配置采集整帧时，分别比较 weights DMA、DRAM/VTCM 带宽、spill/fill 和阻塞等待。应使用原始计数单位及同次采集的 schematic。 [DLC 参数尺寸与 DMA 证据](../../runs/qwen3-tts-0.6b/htp-unrolled-match/weight-transfer-evidence.json) · [首层 MLP Trace](../../runs/android-runs/qnn-0uqup4bq/trace.json) · [Qualcomm HTP Optrace](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html)

补采前两步的 Optrace，三臂使用同版本 SDK 和默认 finalize。Viewer 在三份 Trace 中为每个已归因的权重 DMA ID 各记录两次。按每次执行等价计数，分步 prefill 有 341 次、单 token 步有 349 次，总计 **690 次**。两步 batched GQA 合图有 **718 次**。这组证据覆盖首帧的前两步和特定编译配置。事件计数与实际传输字节、关键路径等待分别处理。 [两步 DMA 计数与证据位置](../../runs/qwen3-tts-0.6b/htp-unrolled-match/memory-optrace/dma-recurrence.json)

## 优先验证性能的编译筛选

QAIRT 的 SM6650 Runtime 能力查询返回 Hexagon V73、一个核心、**2 MiB VTCM**，通用 DLBC 能力标志为 true。沿用前两步真实 Optrace，带 `weights_to_vtcm` 名称的事件累加约占 batched GQA 两步图已归类 Dominant Path Cycles 的一半。占比描述该次 Trace 的周期统计。 [设备能力原始输出](../../runs/qwen3-tts-0.6b/htp-speed-priority/capabilities.log) · [两步原始 Optrace](../../runs/qwen3-tts-0.6b/htp-unrolled-match/memory-optrace/batched-prefix/result/trace.json)

两步筛选用常驻的 **同一两步单图 O3** 作为 A/A 对照，用于检测候选改动能否提升现有单图。每个版本各跑 48 次。缩短 128 元素 Q/K 归约时，1024 元素的 RMSNorm 继续分块。

| 两步 O3 探针 | 对照 A p50 | 候选 p50 | 对照 B p50 | 与对照 A 逐帧一致 |
| --- | ---: | ---: | ---: | ---: |
| 紧凑 Q/K 归约 | 25.624 ms | 25.615 ms | 25.513 ms | 48/48 |
| 权重常驻 | 25.750 ms | 26.156 ms | 26.006 ms | 48/48 |
| 请求 4 个 HVX 线程 | 25.716 ms | 25.500 ms | 25.482 ms | 48/48 |
| 显式配置 2 MiB VTCM | 25.532 ms | 25.478 ms | 25.500 ms | 48/48 |

四项都未取得同时通过 A/A 波动与 p95 检查的改善。紧凑归约继续编成十五步单图，共替换 150 个短归约。同进程、同 32 个输入的 3 轮真机比较中，15 次分步 p50/p95 为 **195.348/202.215 ms**，候选 p50/p95 为 **186.758/189.886 ms**，逐码全对 65/96 帧。上一轮 batched GQA + O3 候选的 p50 为 185.012 ms、72/96 帧全对。 [十五步紧凑归约回执](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-compact-paired/summary.json)

Android 端生成 Context 时，针对当前图启用权重 DLBC 收到 `dlbc weights unsupported`，开启与关闭后的二进制尺寸相同。x86 Linux 侧生成了 O3 默认、DLBC 和 P 点 Context，在 Android 同进程用默认 x86 O3 为对照。四项在 72 次执行中均逐码相同，暂无可信的两步加速。

| x86 离线准备 | 对照 A p50 | 候选 p50 | 对照 B p50 |
| --- | ---: | ---: | ---: |
| 权重 DLBC | 25.256 ms | 25.668 ms | 25.178 ms |
| P=1 | 25.575 ms | 25.688 ms | 25.288 ms |
| P=3 | 25.598 ms | 25.692 ms | 25.576 ms |
| P=13 | 25.481 ms | 25.659 ms | 25.519 ms |

准备时记录设备 SoC ID 74、V73 和 2 MiB VTCM。Android runner 可直接接收独立生成的 `.bin` 为对照或候选，Context 的编译选项在准备时确定。 [Android DLBC 准备日志](../../runs/qwen3-tts-0.6b/htp-speed-priority/offline-dlbc/dlbc-prepare.log) · [x86 DLBC 回执](../../runs/qwen3-tts-0.6b/htp-speed-priority/x86-dlbc-paired/summary.json) · [x86 P=13 回执](../../runs/qwen3-tts-0.6b/htp-speed-priority/x86-p13-paired/summary.json) · [Qualcomm P 点说明](https://docs.qualcomm.com/nav/home/htp_auto_optimization.html?product=924033590759186372)

全十五步使用 x86 默认 O3 的两个对照 p50 分别是 **183.737 ms** 和 **183.861 ms**。只改变编译策略的 P=13 候选为 **185.238 ms**，与默认 O3 的 **96/96** 帧完全一致。选默认 O3 进入与现有十五次分步的比较。 [全十五步 x86 编译策略对照](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-p13-vs-x86-default/summary.json)

### 十五步离线 O3 对比分步

在同一 Android 进程中运行 15 次分步 W8A16 加整数 KV 交接，以及用 x86 编译后在 HTP 执行的 batched GQA 单图 W8A16。两者均常驻，每个实验臂运行相同的 32 条 Talker 实际输出前缀，每条测量 3 次。12 条使用合成 codec prompt，20 条使用自然文本和固定零 speaker embedding。

| 同进程运行 | 整帧 p50 / p95 | `graphExecute` p50 | Host p50 | 与分步 A 逐帧一致 |
| --- | ---: | ---: | ---: | ---: |
| 十五次分步 A | 194.779 / 201.050 ms | 191.281 ms | 3.660 ms | 96/96 |
| 十五步离线 O3 单图 | 186.446 / 189.558 ms | 186.263 ms | 0.183 ms | 70/96 |
| 十五次分步 B | 194.590 / 201.469 ms | 190.553 ms | 3.587 ms | 96/96 |

单图整帧 p50 下降 **4.28%**，高于 **0.10%** 的 A/A 波动，p95 比 A 少 **11.492 ms**。Host p50 少 **3.477 ms**，覆盖运行器计时的张量交接和调度。`graphExecute` p50 少 **5.018 ms**，其中包括 QNN 调用边界。各列独立取百分位。权重 DMA 次数和搬运字节需要 Trace 或计数器独立确认。 [同进程原始计时及 code](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-x86-vs-split-resilient/frames.csv) · [A/A 与 A/B 回执](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-x86-vs-split-resilient/summary.json)

与分步 W8A16 一致的 code 为 **1267/1440**。在全部 3 次重复都一致的定义下，22/32 条前缀通过，其中自然文本 15/20 条。分步 A/A 96/96 帧一致。单图对同一输入重复运行时有两条前缀的结果发生变化，精度诊断需保留每次的 code。沿用逐帧一致的验收标准，FP32 供定位使用。上一轮 Android 在线 batched GQA O3 在其同进程对照中保留为最佳结果，p50 下降 **5.29%**，72/96 帧全对。 [在线 O3 回执](../../runs/qwen3-tts-0.6b/htp-unrolled-match/full-batched-o3/summary.json)

### 十五步单图的权重等待

重新编译 `batched_all` O3，并用编译时生成的同一份 schematic 解码 SM6650 Optrace。输入是自然文本留出集合的第一条。Runtrace 记录三次图执行，带 `Start Cycle` 的逐算子事件都对应第一次执行。对该次 Chrometrace 中 `ph=X` 且 `Dominant Path Cycles` 为正的事件累加，`weights_to_vtcm` 中标为 `dma_wait` 的事件占 **41.1%**，标为 `dma` 的事件占 **1.6%**。共记录 4,533 条该名称下的 `dma` 事件，以及 2,629 条 `dma_wait`。分步全帧的 DMA 字节数还缺同口径采集。 [设备原始 Profile](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-optrace/raw-before-viewer/qnn-profiling-data_0.log) · [匹配 schematic](../../runs/qwen3-tts-0.6b/htp-speed-priority/x86-full/optrace/batched_all_schematic.bin) · [计数回执](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-optrace/host-decode/summary.json)

按 QNN 源节点归属，FFN 的 `down_proj` 与 `gate_proj` 合计占权重 DMA 等待周期的约 **68.6%**。归属 `prefill` 的权重等待从整帧开头持续到末尾，定位时用 `Start Cycle` 对齐真实执行位置。五步 gate/up 合并探针从 61.30 ms 变为 61.12 ms，暂未证实有收益。 [五步编译和实测记录](qwen3-tts-greedy-frame.md#合并-gateup-投影与-4-位权重的实测)

### 保留显式 KV 重复的离线 O3 单图

将原 repeat-clip DLC 用同样的 x86 O3 和 2 MiB VTCM 配置编译，在同进程与 batched GQA O3 对照时，p50 从 183.856 ms 降到 180.338 ms，降幅 **1.91%**，A/A 波动 **0.16%**。随后用完全相同的 32 个输入和 3 次重复，重新对比常驻的 15 次分步和单图。 [两种十五步单图的对照](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-repeat-vs-x86-default/summary.json)

| 同进程运行 | 整帧 p50 / p95 | `graphExecute` p50 | Host p50 | 与分步 A 逐帧一致 |
| --- | ---: | ---: | ---: | ---: |
| 十五次分步 A | 195.388 / 201.619 ms | 191.271 ms | 3.683 ms | 96/96 |
| repeat-clip 离线 O3 单图 | 182.635 / 185.406 ms | 182.393 ms | 0.183 ms | 69/96 |
| 十五次分步 B | 194.666 / 200.866 ms | 191.054 ms | 3.704 ms | 96/96 |

单图整帧 p50 降 **6.53%**，A/A 波动 **0.37%**，p95 比两组分步中较低的一组再降 **15.460 ms**。前两个 codebook 在 96 次执行中均匹配。第 3 个 codebook 最早失配，涉及两个输入。最终 **1,275/1,440** 个 code 一致，三次均全对的自然文本有 **17/20** 条。该配置是目前性能最好的 W8A16 单图，整帧精度仍待通过。 [直接对照回执](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-repeat-x86-vs-split/summary.json) · [逐帧记录](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-repeat-x86-vs-split/frames.csv)

用字节一致的 repeat-clip Context 以及同次生成的 schematic 采集相同自然文本输入。两份逐算子 Optrace 各覆盖三次 Runtrace 中的第一次执行。相对 batched GQA，`weights_to_vtcm` 中 `dma` 事件从 4,533 减少到 4,288，`dma_wait` 的 Dominant Path Cycles 从 97.10M 增到 98.84M。权重等待占比从 41.1% 变为 42.6%。这次采集未观察到权重等待缩短。两组整帧 DMA 字节数仍需单独测量。 [Batched GQA 计数回执](../../runs/qwen3-tts-0.6b/htp-speed-priority/full-optrace/host-decode/comparison-summary.json) · [Repeat 计数回执](../../runs/qwen3-tts-0.6b/htp-speed-priority/repeat-optrace/host-decode/comparison-summary.json)

### 第一处 KV 交接回放

在同一份三步 W8A16 诊断图中，将第一处 K/V 交接替换为显式输入。用 Android runner 记录的三组分步输入和三组旧单图输出给同一份诊断图回放。两种输入使用相同的目的编码和后续算子。

| Talker 留出前缀编号 | 分步第 3 个 code | 回放分步 K/V | 回放旧单图 K/V |
| --- | ---: | ---: | ---: |
| 0 | 2013 | 2013 | 2013 |
| 10 | 382 | 382 | 827 |
| 12 | 575 | 575 | 22 |

回放分步 K/V 时，三个输入的第 2、3 步 logits 均与分步逐元素一致。回放旧单图的 K/V 时，第 2、3 步 logits 均与原单图逐元素一致。两种回放复现了差异，确认这两个最早失配来自第一处 K/V 重定标。 [逐输入回放结果](../../runs/qwen3-tts-0.6b/htp-boundary-replay/comparison.json) · [设备日志](../../runs/qwen3-tts-0.6b/htp-boundary-replay/device/device.log)

在独立真机小图中，穷举第一处 K/V 交接的 65,536 个源 uint16 code，将 Clip 改成带极小常数的 A16 Add。三个诊断输入共 30,720 个元素中，K 的单级误差从 425 个降到 121 个，V 从 3,720 个降到 37 个。两支仍存在单级误差。小图结果用于筛选精度候选。 [小图数值回执](../../runs/qwen3-tts-0.6b/htp-boundary-replay/requant-probe/comparison.json)

在三步诊断图中，Add 修复了输入 12 的第 3 个 code。输入 10 仍偏离，输入 0 保持一致。三条输入各重复三次，Add 候选与分步一致 6/9 帧。两组分步对照 9/9 帧一致。 [三步 A16 Add 真机回执](../../runs/qwen3-tts-0.6b/htp-boundary-replay/add-bridge-prefix-device/summary.json)

十五步离线 O3 的 Add 候选在同一批 32 条前缀上完成同进程对照。两组分步 A/A 的 p50 分别是 196.289 和 195.497 ms，p95 分别是 202.535 和 202.862 ms。单图 p50/p95 为 **182.932/186.284 ms**。相对分步 A 的 p50 降 **6.80%**，A/A 波动 **0.40%**，p95 低 **16.251 ms**。前两个 codebook 仍全对，第 3 步由 Clip 的 90/96 提升到 93/96。整帧从 Clip 的 69/96 变为 **72/96**，合计 **1,308/1,440** 个 code。自然文本全对条数从 17/20 变为 **16/20**。两种单图各自对比分步均通过性能门槛，后续用逐元素一致的重定标覆盖 Clip 和 Add 暴露的边界条件。 [整帧 A16 Add 真机回执](../../runs/qwen3-tts-0.6b/htp-boundary-replay/add-bridge-full-device/summary.json) · [首次分歧变化](../../runs/qwen3-tts-0.6b/htp-boundary-replay/add-bridge-full-device/divergence-vs-clip.json)

### 精确整数 KV 交接

对第一处 K/V 和第三处 K 的非恒等重定标，用分步 runner 的 FP32 中间值计算完整的 65,536 项目的网格查找表。HTP 上用 A16 乘加还原源网格整数码，再通过整数 `Convert` 与 `Gather` 查表。原生 HTP 探针对三对网格分别穷举，每对 65,536/65,536 匹配。第一处 K/V 还通过重新序列化的 DLC，在 SM6650 使用标准 `qnn-net-run` 重测了全部码值。 [原生 HTP 穷举日志](../../runs/qwen3-tts-0.6b/htp-exact-kv/native_probe.log) · [DLC 穷举运行](../../runs/qwen3-tts-0.6b/htp-exact-kv/affine/native-device/timing.json)

QAIRT 2.50.40 会为 ONNX `Cast` 注入 FP16 适配。DLC 后处理将生成的索引节点改写为 `UFIXED16(scale=1,offset=0) → INT32` 的 `Convert`，移除对应的 FP16 适配器。原始 DLC 和框架追踪保留供归因。设备使用 QAIRT 正常的组图验证、finalize 与执行。三步诊断图重复三次得到 **9/9 帧**、**27/27 个 code**，两个此前失配的前缀恢复一致。三份抓取的 K/V 各 10,240 个元素，后两步 logits 各 2,048 个元素，均逐元素等于分步结果。 [诊断图回执](../../runs/qwen3-tts-0.6b/htp-exact-kv/integrated/prefix-device/summary.json) · [边界和 logits 对照](../../runs/qwen3-tts-0.6b/htp-exact-kv/integrated/prefix-device/boundary-check.json)

### 十五次 A16W4 分步与 A16W8 单图

沿用十五份分步 ONNX、A16 编码、宿主 embedding 和整数 KV 交接。用 1.0.0 编码将权重换成逐通道有符号 4 位，保持转换器的非打包存储选项。共享权重的 scale 按 `max(-min/8, max/7)` 重算，并与之前五步图的 AIMET 原生 4 位编码核对。保留的 A16 边界编码与现有分步基线相同。 [编码生成与转换清单](../../runs/qwen3-tts-0.6b/htp-w4-split-comparison/conversions.tsv)

15 个 W4 分步图与原有 Add O3 W8 单图在同一进程常驻。三臂为 W4 A/A 和 W8 单图，各用相同 32 条前缀暖机一遍，再测三轮。两条路线的 greedy code 均与上一份分步 W8 真机回执核对，并校验了输入哈希、重复次数及单图 Context 哈希。两个分步版本在真机报告的 94 个原生输入与输出量化编码逐项相同。FP32 未参与本次精度验收。

| 路线 | 整帧 p50 / p95 | 与 W8 分步逐码一致 | 整帧全对 | 三次均全对的自然文本 |
| --- | ---: | ---: | ---: | ---: |
| A16W8 十五次分步，独立参考运行 | 196.289 / 202.535 ms | 1,440/1,440 | 96/96 | 20/20 |
| A16W8 十五步单图 | 175.498 / 179.029 ms | 1,308/1,440 | 72/96 | 16/20 |
| A16W4 十五次分步 A | 109.094 / 112.365 ms | 225/1,440 | 0/96 | 0/20 |
| A16W4 十五次分步 B | 109.008 / 112.155 ms | 225/1,440 | 0/96 | 0/20 |

同进程下，W4 分步的 p50 比 W8 单图低 **37.8%**，W4 A/A 波动 **0.08%**，两臂的输出 96/96 帧一致。W4 与分步 W8 在第一个 codebook 就有 **42/96** 次分歧。W4 分步的 `graphExecute` p50 为 105.319 ms，单图为 175.295 ms，Host p50 则分别为 3.666 和 0.183 ms。当前的严格逐码目标仍由 W8 单图路线推进，优先修复图内 KV 重定标。 [配对计时与逐码结果](../../runs/qwen3-tts-0.6b/htp-w4-split-comparison/comparison.json) · [真机逐帧记录](../../runs/qwen3-tts-0.6b/htp-w4-split-comparison/paired-device/frames.csv) · [分步 W8 精度基线](../../runs/qwen3-tts-0.6b/htp-boundary-replay/add-bridge-full-device/summary.json)

### Attention 的选择性 W4

保持 A16 编码、MLP 和 codebook head 的 W8 编码，只改变指定 attention 投影的静态权重。Q、K、V 和 O 的全量方案每步使用 20 份 W4 权重，Q 投影方案每步使用 5 份 W4 权重。prefill 编译产物的详细轴编码同时包含 16、8 和 4 位。三项试验各用 32 条 Talker 前缀暖机一遍，再测三轮。每轮在同一进程交替执行两组原 15 次 W8 分步和一组混精度分步。两路都用整数 K/V 交接。 [混精度转换清单](../../runs/qwen3-tts-0.6b/htp-mixed-w4/conversions.tsv) · [编译产物编码](../../runs/qwen3-tts-0.6b/htp-mixed-w4/attention-01.dlc-info)

| W4 权重范围 | 分步 W8 A p50/p95 | 混精度 p50/p95 | p50 降幅 | 逐码一致 | 整帧全对 | 自然文本全对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 第 1–15 步的 Q/K/V/O | 195.705/202.575 ms | 165.062/169.550 ms | 15.66% | 411/1440 | 0/96 | 0/20 |
| 第 11–15 步的 Q/K/V/O | 194.577/200.665 ms | 184.035/193.125 ms | 5.42% | 1155/1440 | 3/96 | 1/20 |
| 第 2–15 步的 Q | 193.931/200.613 ms | 187.386/195.404 ms | 3.37% | 729/1440 | 12/96 | 4/20 |

三项的 W8 A/A 均匹配 96/96 帧，候选与基线的 94 项原生输入输出编码也逐项一致。帧尾方案的首次失配大多发生在第 11–15 步。前十步使用相同文件哈希，但前缀 29 有一次首个 code 差异，另外两次重复的首十步一致。保留这次测量并记录其独立 Context，当前未定位该次差异。Q 投影方案的首次失配最早在第 2 步。全 attention 的速度收益最大，三项均未通过逐帧精度门槛。 [三档对照总表](../../runs/qwen3-tts-0.6b/htp-mixed-w4/policy-summary.json) · [帧尾逐帧记录](../../runs/qwen3-tts-0.6b/htp-mixed-w4/tail-five/frames.csv)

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

比较单图时加入 `--candidate "$fused_dlc"`。同一个 Android 进程轮换运行单图与两组 15 次查表基线，逐码对照，并为每个失配帧记录首次偏离的 codebook。候选使用 O3 时加入 `--candidate-opt 3`。使用含中间输出的诊断图时，可用 `--dump-buffers` 在计时后记录真实的图边界张量。

要测混精度分步，按步骤生成选择性编码，再转换成 DLC。`step_w8` 使用原 2.0.0 编码，`step_w4` 使用对应步骤的原生布局 1.0.0 编码。默认选择四种投影，加入 `--projections q_proj` 只选择 Q。用 `--candidate-dlcs "${mixed_steps[@]}"` 将选好的步骤链加入同进程对照。只替换帧尾时，在候选前几步沿用原 W8 DLC。

```bash
.venv/bin/python -m scripts.select_qwen_cp_w4_weights \
  --model "$step_onnx" --w8-encodings "$step_w8" --w4-encodings "$step_w4" \
  --output "$work/step-mixed.encodings"
```

复跑第一处 K/V 诊断时，将 `replay_source` 指向具有 `decode1/bridge_keys` 和 `decode1/bridge_values` 输出的三步诊断图。`selected_prefixes` 必须与 `buffers` 对应，`replay_onnx` 和源图放在同一目录。用下述入口生成模型和输入。用 `replay.encodings` 转换为 W8A16 后，通过 `scripts.time_qwen_cp_dlc_android --feeds "$out/replay-inputs.npz"` 采集 code 和两组 logits。前一半输入使用分步 K/V，后一半使用旧单图 K/V。

```bash
.venv/bin/python -m scripts.replay_qwen_cp_kv \
  --source "$replay_source" --target "$replay_onnx" --encodings "$matched_encodings" \
  --prefixes "$selected_prefixes" --masks "$work/attention-mask.npy" \
  --buffers "$buffers" --output "$out"
```

构造十五步 batched GQA 候选时，`groups` 指向曾生成未改写单图及其参考文件的目录。输出 ONNX 与原模型放在同目录，以复用外置权重。

```bash
encodings=("$step/step-w8a16-tails.encodings" "$step/decode-emb-vsrc.encodings")
for n in {03..15}; do
  encodings+=("$work/group_${n}_${n}.aligned.encodings")
done
.venv/bin/python -m scripts.rewrite_qwen_cp_sha --layout grouped \
  --source "$models/cp_unrolled_01_15.onnx" --target "$models/cp_unrolled_batched.onnx" \
  --feeds "$groups/group_01_15_holdout-feeds.npz"
.venv/bin/python -m scripts.match_qwen_cp_frame_encodings \
  --source "$models/cp_unrolled_batched.onnx" --target "$models/cp_unrolled_batched_match.onnx" \
  --frame-encodings "$groups/unrolled-01_15-rep.encodings" --step-encodings "${encodings[@]}" \
  --target-encodings "$work/batched-match.encodings" --report "$work/batched-match.json" \
  --bridge clip --codes-only
```

将生成的 ONNX 与 encodings 用前述 QAIRT 转换参数编成 DLC，将其作为单图候选提交给 Android runner。

从同一份已经迁移编码的 `repeat-clip` ONNX 和 encodings 构建 A16 Add 候选。该改写只替换第一处交接的两条 Clip，保留目的编码和其余节点。再用 `add.encodings` 转换并进行同进程对照。

```bash
.venv/bin/python -m scripts.rewrite_qwen_cp_kv_bridge \
  --source "$repeat_clip_onnx" --target "$repeat_add_onnx" \
  --encodings "$repeat_clip_encodings" --target-encodings "$work/add.encodings"
```

构建精确整数交接候选时，先用 `scripts.exact_qwen_cp_kv` 从 `repeat-clip` ONNX 和 encodings 生成兄弟 ONNX、对应编码和 `--plan` JSON。按同样 QAIRT 参数转换后，在 QAIRT 的 Python 环境运行 `scripts.patch_qwen_cp_kv_dlc --source "$original_dlc" --target "$integer_dlc" --plan "$plan"`。带 `--embeddings "$models/cp_greedy_embeddings.data"` 时，静态表按分步量化规则重新写入。再用对应图名准备离线 O3 Context。

短归约候选在重新转换前运行 `.venv/bin/python -m scripts.compact_qwen_cp_head_norms --source "$fused_onnx" --target "$compact_onnx" --feeds "$fused_feeds"`，再用源图的 encodings 转换。两份 DLC 的 O3 对照可显式指定 `--baseline-opt 3 --candidate-opt 3`。

在 x86 Linux 上用 QAIRT 2.50.40 准备离线 Context。先用 `qairt-dlc-info` 核对 DLC 内图名。以下参数对应本次 `batched_all` 图与 SM6650 设备。复跑更快的显式 KV 重复版时，使用 repeat-clip DLC 并把配置中的图名改成 `repeat_clip`。将 `model.bin` 作为 Android 对照的 `--candidate` 参数。采集 Optrace 时，在同一条编译命令加 `--profiling_level detailed --profiling_option optrace`，保留同时生成的 schematic 并使用对应的 profiling Context。

```bash
hostlib="$QAIRT_SDK_ROOT/lib/x86_64-linux-clang"
out="$PWD/runs/qwen3-tts-0.6b/htp-speed-priority/x86-full/default"
mkdir -p "$out"
cat > "$out/htp.json" <<'JSON'
{"graphs":[{"graph_names":["batched_all"],"O":3,"vtcm_mb":2}],
 "devices":[{"device_id":0,"soc_id":74,"dsp_arch":"v73","pd_session":"unsigned"}]}
JSON
cat > "$out/backend.json" <<JSON
{"backend_extensions":{
  "shared_library_path":"$hostlib/libQnnHtpNetRunExtensions.so",
  "config_file_path":"$out/htp.json"}}
JSON
LD_LIBRARY_PATH="$hostlib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$QAIRT_SDK_ROOT/bin/x86_64-linux-clang/qnn-context-binary-generator" \
  --model "$hostlib/libQnnModelDlc.so" --dlc_path "$fused_dlc" \
  --backend "$hostlib/libQnnHtp.so" --config_file "$out/backend.json" \
  --output_dir "$out" --binary_file model
```
