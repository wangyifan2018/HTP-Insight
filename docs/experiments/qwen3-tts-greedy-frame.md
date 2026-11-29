# Qwen3-TTS 0.6B Code Predictor 单图实验
> W4 的完整结论、复现步骤与 v81 清单见 [qwen3-tts-cp-w4.md](qwen3-tts-cp-w4.md)。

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

## 三组五步复验

```bash
.venv/bin/python -m scripts.fuse_qwen3_tts_cp --mirror --layouts grouped --cases 12 --repeats 20
```

静态组覆盖 residual codebook 1–5、6–10、11–15。首组接收两向量前缀，后两组只接收上一组末尾 code 和 K/V。两个边界的 cache 长度固定为 6、11。按当前 FP32 导出计算，两处需交接的 K/V 数据合计 680 KiB，每份数据只计一次。设备端是否实际复制取决于运行时缓冲区注册和绑定。ONNX 文件引用同一组外置 Transformer 权重。

在相同 12 个确定性合成前缀上，三组输出 **180/180** 个 code 与原逐步 greedy 一致，各步 logits 和最终 K/V 的最大绝对误差均为 **0**。同时验证了旧单图导出在共用静态构建路径后的逐元素一致性。

| 同轮 ORT CPU 对照 | 宿主调用/帧 | p50 | p95 |
| --- | ---: | ---: | ---: |
| 原 15 次调用 | 15 | 443.78 ms | 504.44 ms |
| 三组五步 | 3 | 436.14 ms | 504.07 ms |

每侧 20 个计时帧，使用前述低内存配置和正反顺序，计时期间本方案的会话保持常驻。合组 p50 下降 **1.72%**，p95 变化小于 **0.1%**。 [分组原始样本与数值核对](../../runs/qwen3-tts-0.6b/greedy-grouped/results.json)

QAIRT 2.50.40 成功转换三个 FP32 DLC，约为 373、381、381 MiB。只将首组 FP32 DLC 上机做图准备预检。SM6650 在 `prefill//model/rotary_emb/MatMul` 拒绝 FP16，尚无端上延迟。另从原图单独提取第一层输入 RMSNorm，使用独立校准输入生成 AIMET W8A8、W8A16 和对称 W16A16 编码，再将对称编码等价重映射成 `int16`、零点 0。所有探针都完成转换，设备日志显示融合后的 RMSNorm 仍走到 FP16 校验。 [首组设备日志](../../runs/qwen3-tts-0.6b/greedy-grouped/qairt/steps-01_05.fp32.qnn-logcat.log) · [RMSNorm W8A8](../../runs/qwen3-tts-0.6b/greedy-grouped/qairt/norm-w8a8.qnn-logcat.log) · [RMSNorm W8A16](../../runs/qwen3-tts-0.6b/greedy-grouped/qairt/norm-w8a16.qnn-logcat.log) · [RMSNorm int16](../../runs/qwen3-tts-0.6b/greedy-grouped/qairt/norm-int16.qnn-logcat.log)

当前两项可分别验证的改动是将固定序列位置的 RoPE 常量化，以及让 RMSNorm 通过整数路径执行。先用最小图和单步 CP 确定量化与 code 验收，再烧录完整三组。这样能在相同后端上测到 15→3 次提交和 KV 交接的净收益。

## 固定位置 RoPE 和整数 RMSNorm 复验

```bash
.venv/bin/python -m scripts.fuse_qwen3_tts_cp --mirror --layouts grouped grouped-rope --cases 12 --repeats 20
.venv/bin/python -m scripts.probe_qwen_cp_rmsnorm
```

新导出从原模型截取 RoPE 子图，按固定 batch、输入 token 数和 cache 长度用 ORT 生成每一步的 sin/cos initializer。Q、K 旋转及注意力其余部分维持原图。12 个合成 Talker 前缀产生 **180/180** 个一致的 greedy code，每步 logits 和最终 K/V 最大绝对误差均为 **0**。同轮 Mac ORT 的分组基线 p50/p95 为 438.00/455.21 ms，RoPE 常量版为 439.92/494.13 ms，每侧 20 帧。本轮无 CPU 加速，改动用于移除 QAIRT 运行时的 RoPE 生成子图。 [逐帧结果](../../runs/qwen3-tts-0.6b/greedy-rope/results.json)

首组常量版通过 QAIRT 2.50.40 转换。SM6650 的首个拒绝点从 `rotary_emb/MatMul` 移到第一层输入 `rms_norm` 的 FP16 校验，首组仍停在 Graph Prepare。 [转换日志](../../runs/qwen3-tts-0.6b/greedy-rope/qairt/steps-01_05-rope.convert.log) · [真机原始日志](../../runs/qwen3-tts-0.6b/greedy-rope/qairt/steps-01_05-rope.fp32.qnn-logcat.log)

RMSNorm 最小图将最后一维的 `ReduceMean` 改为 `ReduceSum × (1/1024)`。这样 QAIRT 保留了基础算子路径，W8A8 和 W8A16 DLC 均能在 SM6650 执行。FP32 最小图与原算子输出逐元素一致。初次量化的校准范围过窄，W8A16 单样本最大误差为 2.83。用多幅值输入校准后，12 组中的 9 组通过。下一批独立样本暴露了归一化后、乘 gamma 前的量化上界约为 3.57，小数目的元素达到该上界。 [ONNX ReduceSum 定义](https://onnx.ai/onnx/operators/onnx__ReduceSum.html) · [首轮分解结果](../../runs/qwen3-tts-0.6b/greedy-grouped/qairt/norm-reduce-sum-device-results.json)

保留 AIMET 编码的零点，分别将输入、平方和归一化激活的 scale 乘以 1.25、1.5625、1.5。命令 `.venv/bin/python -m scripts.probe_qwen_cp_rmsnorm --guard-encodings <W8A16.encodings>` 生成该配置。DLC 查看器显示 `ReduceSum` 等路径使用 `uFxp_16` 张量。SM6650 对最新独立的 12 组合成输入全部通过 `atol=0.03`、`rtol=0.03`，最大绝对误差为 **0.01013**。这是针对首层输入 RMSNorm 的结果，整图量化还需校准其他 norm 的各自范围并逐码核对。 [FP32 探针](../../runs/qwen3-tts-0.6b/greedy-rope/rmsnorm/fp32.json) · [DLC 类型检查](../../runs/qwen3-tts-0.6b/greedy-rope/rmsnorm/reduce-sum-guarded-tails.dlc-info.log) · [最新真机数值](../../runs/qwen3-tts-0.6b/greedy-rope/rmsnorm/reduce-sum-guarded-tails.numeric.json)

## 完整首步已执行，端上精度待验收

本轮覆盖 residual codebook 1 的完整五层 CP、两 token prefill 和 LM head。第一版保留固定 RoPE 并替换全部 21 个 RMSNorm 降低式。SM6650 越过 RMSNorm，随后在 `self_attn/Expand_eltwise` 的 FP16 校验处拒绝。GQA 的两倍 K/V 复制改为沿重复轴拼接，固定无 padding 的 prefill 移除 Softmax 的 NaN 守卫后，整个首步 W8A16 DLC 在 SM6650 执行并返回 logits、code 和 KV。 [首个新拒绝点](../../runs/qwen3-tts-0.6b/htp-single-step/step-w8a16-tails.qnn-logcat.log)

用相同版本的真实 Talker ONNX 执行确定性合成 codec prompt，取实际最后一位置的 hidden state，再拼接 Talker 选出的 codebook 0 embedding。27 个校准和 12 个留出前缀使用不同随机种子。这个输入覆盖模型真实计算产生的激活，尚未覆盖自然文本与音频的端到端 TTS。 [Talker 权重与输入来源](../../runs/qwen3-tts-0.6b/talker-prefixes/source.json)

| 首步方案 | 输入来源 | FP32 逐码对照 | SM6650 W8A16 逐码对照 |
| --- | --- | ---: | ---: |
| 固定 GQA，保留因果掩码 | 直接合成前缀 | 12/12 | 5/12 |
| 固定 GQA，保留因果掩码 | Talker 生成前缀 | 12/12 | 0/12 |
| 固定 GQA，显式两 token 因果行 | 同一批 Talker 前缀 | 12/12 | 0/12 |

保留 `−∞` 掩码时，首层 Softmax 前张量的 W8A16 scale 约为 `5.14×10³³`。显式因果行令第一个 query 的权重固定为 `[1,0]`，第二个 query 对两个 key 正常做 Softmax。该改写在 FP32 保持 logits、code 和最终 KV 逐项一致。真机留出样本的第三层 K/V 平均绝对误差分别从 0.3817/0.1391 降到 0.1750/0.0761，最后两层仍出现近零输出，设备每次都选出 code 0。 [原掩码端上数值](../../runs/qwen3-tts-0.6b/htp-single-step-attention-custom/step-w8a16-tails-ivs0elpr/numeric.json) · [显式因果行端上数值](../../runs/qwen3-tts-0.6b/htp-single-step-finite-custom/step-w8a16-tails-_a7xcip5/numeric.json)

在显式因果行的 FP32 对照中，第三层残差的两个 token 峰值绝对幅度分别为 **8713.14** 和 **3.74**。后续 RMSNorm 的共享 `ReduceSum` 量化步长约为 3734。这些证据指向下一项试验，拆开两行残差和 RMSNorm 的校准范围，核对深层 KV 与最终 code。两版都保存了 Basic 采集原件。由于 greedy 门槛未通过，本轮未进行延迟 A/B，也未将首步接回五步组。 [逐层 FP32 范围](../../runs/qwen3-tts-0.6b/htp-single-step-finite-custom/fp32-residual-ranges.json)

重生成前缀和候选导出。

```bash
.venv/bin/python -m scripts.sample_qwen_talker_prefixes --mirror
prefixes=runs/qwen3-tts-0.6b/talker-prefixes
.venv/bin/python -m scripts.validate_qwen_cp_step --mirror --integer-attention --finite-softmax \
  --calibration-prefixes "$prefixes/calibration.npy" --prefixes "$prefixes/holdouts.npy"
```

在独立 AIMET ONNX 环境用产出的 `calibration.npy` 计算 W8A16 编码。设备的原始输入键为 `prefix_embeds`。用 `scripts.validate_qwen_cp_step --guard-encodings <encodings>` 扩展 norm 的激活边界，使用同版本 QAIRT 转换，再用 `scripts.run_qwen_cp_step_android --sdk <SDK> --dlc <DLC> --work <目录>` 比较逐码结果。设备目录记录额外的 logits argmax 和逐层 KV 误差。

## 宿主生成有限负值的 additive mask

将因果 mask 作为外部 FP32 输入，广播到 16 个头。模型执行 `Softmax(QKᵀ / √d + mask)`，mask 在允许位置为 0，在固定两 token prefill 的唯一遮蔽位置为负值。分层变体为每层使用独立输入和量化编码。同一版 Talker 生成的 27 个校准前缀用于选择负值和计算 W8A16 编码，之前的 12 个留出前缀用于验证。 [Softmax 算子定义](https://onnx.ai/onnx/operators/onnx__Softmax.html)

FP32 测量每层第一个 query 中被遮 key 相对允许 key 的最大分数优势，依次为 **6.50、9.24、4.48、1533.01、32.27**。用 `exp(分数优势 − 负值幅度)` 上界来选遮蔽幅度，校准目标为被遮概率不超过 `1e-7`，另留 25% 余量。统一试验的 `−8` 到 `−128` 都出现被遮概率达到 1 的样本，即使这批前缀最终 greedy code 偶然相同。 [FP32 扫描](../../runs/qwen3-tts-0.6b/htp-single-step-external-mask-custom/fp32.json)

| 宿主 mask | FP32 code 对照 | FP32 logits / KV 最大绝对误差 | FP32 留出最大被遮概率 | SM6650 W8A16 code 对照 |
| --- | ---: | ---: | ---: | ---: |
| 全层 `−1944` | 12/12 | 0 / 0 | 0 | 0/12 |
| 分层 `−32, −32, −32, −1944, −64` | 12/12 | 0 / 0 | 5.72×10⁻¹² | 0/12 |

两个 W8A16 DLC 都在 SM6650 执行。DLC 查看器显示分层版将首层 Softmax 前的量化步长从 **0.029875** 降至 **0.000700**。第四层仍使用统一版相同的步长，约 **0.067114**。两版的后两层 KV 误差与显式因果行方案相同，所有设备 code 仍为 0。整步 greedy 门槛未通过，延迟 A/B 尚未进行。 [分层 FP32 记录](../../runs/qwen3-tts-0.6b/htp-single-step-layer-mask-custom/fp32.json) · [统一 mask 真机结果](../../runs/qwen3-tts-0.6b/htp-single-step-external-mask-custom/step-w8a16-tails-ll2ezlt3/numeric.json) · [分层 mask 真机结果](../../runs/qwen3-tts-0.6b/htp-single-step-layer-mask-custom/step-w8a16-tails-4z0hhw59/numeric.json) · [分层 DLC 编码](../../runs/qwen3-tts-0.6b/htp-single-step-layer-mask-custom/step-w8a16-tails.dlc-info.log)

```bash
prefixes=runs/qwen3-tts-0.6b/talker-prefixes
.venv/bin/python -m scripts.validate_qwen_cp_step --mirror --integer-attention --external-mask --per-layer-mask \
  --calibration-prefixes "$prefixes/calibration.npy" --prefixes "$prefixes/holdouts.npy"
```

省略 `--per-layer-mask` 可生成统一版。导出目录的 `attention-mask.npy` 存放校准选定的 mask。统一版绑定 `attention_mask`，分层版分别绑定 `attention_mask_0` 至 `attention_mask_4`。AIMET 校准和真机驱动都使用对应的 mask，与 `prefix_embeds` 一起传入。

## 两个 token 的残差和归一化分别量化

使用上节同一组 27 个 Talker 校准前缀、12 个独立留出前缀和分层 mask。第 3 层起，将残差、输入/注意力后 RMSNorm 和逐 token MLP 拆为两条 `[1,1,1024]` 路径。两条路径共享原始 ONNX 权重，输入 RMSNorm 后重新拼接，Attention 继续计算原来的因果关系。入口版把拆分提前到第 1 层，并给 Talker hidden 和 codebook 0 embedding 两个独立输入 `prefix_token_0`、`prefix_token_1`。

两种改写的 FP32 greedy 均为 **12/12** 一致。第 3 层拆分的 logits / K / V 最大绝对误差分别为 **7.82×10⁻⁵ / 1.98×10⁻⁴ / 1.18×10⁻⁵**。入口拆分分别为 **6.68×10⁻⁵ / 1.28×10⁻⁴ / 2.56×10⁻⁵**。拆分改变了 MLP MatMul 的行数。对照保留精确 code 条件，浮点检查用 `atol=rtol=1e-4`。第 3 层版原来的 `atol=1e-5` 检查通过 6/12 组，12 个 code 也都一致，因此保留了该轮记录。 [第 3 层拆分 FP32](../../runs/qwen3-tts-0.6b/htp-single-step-split-residual-custom/fp32.json) · [原浮点容差](../../runs/qwen3-tts-0.6b/htp-single-step-split-residual-custom/fp32-strict.json) · [入口拆分 FP32](../../runs/qwen3-tts-0.6b/htp-single-step-split-input-custom/fp32.json)

第 3 层拆分的 W8A16 DLC 在 SM6650 执行。第 4 层输入 RMSNorm 的 `ReduceSum` 量化步长原来共享 **3734.18**，拆分后分别为 **3734.18** 和 **0.002790**。第 4 层第二个 token 的 K 平均绝对误差从 **2.0712 降到 0.2125**，greedy code 从 **0/12 提升至 3/12**。第 1 层第二个 token 的 V 误差仍为约 **0.0952**，因此增加了入口拆分。 [配对真机数值](../../runs/qwen3-tts-0.6b/htp-single-step-split-residual-custom/paired-device-numeric.json) · [DLC 编码](../../runs/qwen3-tts-0.6b/htp-single-step-split-residual-custom/step-w8a16-tails.dlc-info.log)

| SM6650 W8A16 | Greedy code 一致 | Logits 平均绝对误差 | K 平均绝对误差 | V 平均绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| 共享残差，分层 mask | 0/12 | 3.3311 | 0.5401 | 0.2676 |
| 从第 3 层拆分 | 3/12 | 1.9822 | 0.1932 | 0.1353 |
| 从入口拆分 | 3/12 | 1.7997 | 0.1442 | 0.1062 |

入口拆分将第 1 层第二个 token 的 V 误差降至 **0.00150**。两版匹配的是相同三个样本。三组真机结果使用相同的前缀和 mask，数值记录包含按层、按 token 的误差和设备 logits 的 ArgMax。首步 greedy 未过门槛，本轮继续保留单步验收范围，尚未进行延迟 A/B。 [三组配对真机数值](../../runs/qwen3-tts-0.6b/htp-single-step-split-input-custom/paired-device-numeric.json) · [入口版真机原件](../../runs/qwen3-tts-0.6b/htp-single-step-split-input-custom/step-w8a16-tails-ijq1csry/numeric.json)

入口版用相同的 W8A16 编码加载 AIMET CPU Q/DQ 模拟，得到 **7/12** 个一致 code。加载报告记录了 **40 处**模拟器默认设置与保存编码之间的差异。该对照用于定位下一次检查范围，不能据此将真机误差直接归因于 QAIRT。后续应逐层核对 AIMET 张量与 DLC 最终采用的编码。 [CPU Q/DQ 数值](../../runs/qwen3-tts-0.6b/htp-single-step-split-input-custom/aimet-holdout-numeric.json) · [编码加载记录](../../runs/qwen3-tts-0.6b/htp-single-step-split-input-custom/aimet-holdout.log)

```bash
prefixes=runs/qwen3-tts-0.6b/talker-prefixes
.venv/bin/python -m scripts.validate_qwen_cp_step --mirror --integer-attention --external-mask --per-layer-mask \
  --split-residual --split-input --calibration-prefixes "$prefixes/calibration.npy" --prefixes "$prefixes/holdouts.npy"
```

省略 `--split-input` 可重现第 3 层拆分。入口版的 AIMET 校准将每个 `[1,2,1024]` 前缀按序列轴拆成两个具名输入，设备驱动根据 `fp32.json` 使用同样的输入契约。

## 编码传播核对与首个偏离张量

上一轮停在“入口拆分的 W8A16 在 SM6650 上 3/12，CPU Q/DQ 7/12，差异原因未知”。本轮先把两条路径的编码逐张量对齐，再用探针定位首个偏离的算子。

```bash
prefixes=runs/qwen3-tts-0.6b/talker-prefixes
.venv/bin/python -m scripts.audit_qwen_cp_encodings \
  --encodings runs/qwen3-tts-0.6b/htp-single-step-split-input-custom/step-w8a16-tails.encodings \
  --dlc-info runs/qwen3-tts-0.6b/htp-single-step-split-input-custom/step-w8a16-tails.dlc-info.log \
  --model runs/inbox/qwen3-tts-0.6b/cp_step01_split_input.onnx \
  --report runs/qwen3-tts-0.6b/htp-single-step-split-input-custom/encoding-audit.json
```

**转换可复现。** 用 QAIRT 2.50.40 的 arm64 容器和同一批编码重新转换 `cp_step01_split_input.onnx`，再用 `qairt-dlc-info` 导出每个张量最终的 scale/offset。以整组别名统一放大后的文件重转时，636 个标量张量与输入逐项一致（0 处偏差），DLC 字节数也与原件相同；原 DLC 相对 tails 只有这 30 个 1.25 倍的行，因此原 DLC 的最终编码等于 aligned 文件。容器里的 `qairt-converter`、`qairt-dlc-info` 需要 `PYTHONPATH=/opt/qairt/lib/python`、`QNN_SDK_ROOT` 和 venv 的 Python。

**编码文件与 DLC 的唯一系统性差异。** AIMET 文件有 799 条编码，DLC 只保留 709 个张量：163 条被折叠（Cast 64、Constant 21、MatMul 15、Softmax 5、Reshape 5，其余为 LM head、RoPE 常量和图输出）。offset 全部等于 `−zero_point`（无零点时为 0）。scale 只有两种比例：606 个 1.0，30 个 1.25。这 30 个是每层的残差 `Add`/`Add_1` 与 `self_attn/Reshape`（Q/K 投影后的视图），它们和后续 RMSNorm 的 `Cast` 输入在 AIMET 中是同一组别名。上轮的 guard 只放大了 `Cast_output_0` 行，而转换器把 Cast 当作“转换时解释”，存活张量继承了放大 1.25 倍的那一行；AIMET Q/DQ 里这个 Cast 量化器是禁用的，于是仍用残差自己的范围。把整组别名统一放大（`--align`）后两条路径一致，CPU 复算 5/12；统一取校准范围（`--strategy min`）为 6/12。因此这不是端上偏差的主因，但任何用 CPU Q/DQ 当端上 oracle 的结论都要先做这一步对齐。审计脚本同时覆盖 offset、别名组和被折叠张量，`tests/test_qwen_cp_encodings.py` 固定了这三条规则。

**探针。** `scripts/probe_qwen_cp_step_taps.py` 在同一张 ONNX 上把第 0、1 层的 32 个边界张量加成图输出（注意力分数、Softmax、P@V、o_proj、残差、逐 token RMSNorm、MLP、`Add_1`），同一份权重分别跑 ORT FP32、AIMET Q/DQ 和 SM6650。`scripts/run_qwen_cp_taps_android.py` 部署同一 DLC 并逐张量对齐；`qnn-net-run` 会把张量名里的 `//` 写成 `__`、`/` 和 `.` 写成 `_`，脚本按这个规则还原文件名。加入输出后 12 个样本仍是 3/12，与原 DLC 相同，说明探针没有改变图的计算。

| 张量（第 0 层） | FP32→CPU Q/DQ 平均绝对误差 | FP32→SM6650 平均绝对误差 | 端上/模拟 |
| --- | ---： | ---： | ---： |
| q_norm / k_norm 输出 | 0.00837 / 0.00720 | 0.00701 / 0.00611 | 0.84 / 0.85 |
| 注意力分数 `MatMul` | 0.01122 | 0.00889 | 0.79 |
| Softmax | 0.00103 | 0.00080 | 0.78 |
| P@V 与 o_proj | 0.00213 / 0.00141 | 0.00178 / 0.00119 | 0.84 / 0.85 |
| 注意力后残差 `Add/Token0` | 0.00280 | 0.00149 | 0.53 |
| **post_attention_layernorm/Token0 输出** | **0.00150** | **0.12426** | **83** |
| post_attention_layernorm/Token1 输出 | 0.01604 | 0.06559 | 4.1 |
| MLP `down_proj` | 0.00551 | 0.04762 | 8.6 |

**首次明显偏离在 RMSNorm 内部的 ReduceSum。** 继续取该层 norm 内部的 6 个张量：设备上的 `Pow` 输出与 FP32 一致（比值 1.0002），但 `norm_sum`（1024 项 uFxp_16 `ReduceSum`）只有精确和的 **0.70–0.80**（12 个样本 0.731、0.742、0.754、0.738、0.675、0.800…），`sqrt` 因此偏大约 17%，`Div` 输出被推到该张量的编码上界（12.1344，正好等于编码 max）。同一缺陷出现在第 1 层 `input_layernorm`（0.704、0.743）；唯一精确的是输入直接来自图输入的第 0 层 `input_layernorm`（平方和比值 1.00008，输出误差 1.2×10⁻⁴）。三处 RMSNorm 的算子序列、dtype 和编码步长完全相同，差别只在归约项数/来源，所以定位到算子而不是编码表。

**假设（未单独验证）：** 16 位归约的累加精度随项数下降，1024 项累加时有效 LSB 约为输出编码步长的 32 倍，绝对和越大损失越明显。这个损失无法通过改编码修复——把 `norm_sum` 的 scale 调小会直接截断——只能改图的归约结构。

## 分块归约把端上误差拉回 CPU 模拟水平

`scripts/rewrite_qwen_cp_norm.py` 把 32 个 RMSNorm 的 `ReduceSum` 改成两级：1024 项先变 8×128、128 项先变 8×16，每级归约后求和，并用 `Shape/Slice/Concat` 动态恢复原形状（转换器会折叠成静态常量）。改写是代数等价的。

```bash
.venv/bin/python -m scripts.rewrite_qwen_cp_norm \
  --source runs/inbox/qwen3-tts-0.6b/cp_step01_chunked.onnx \
  --target runs/inbox/qwen3-tts-0.6b/cp_step01_chunked.onnx \
  --work runs/qwen3-tts-0.6b/htp-single-step-chunked-custom
```

先用 12 个留出前缀在 FP32 下复验：12/12 code 一致，logits/KV 在 `atol=1e-4` 内。再用同一 27 个校准前缀重新做 W8A16 校准（`scripts/quantize_qwen_cp_step.py --calibrate`），套用同样的 norm guard，转换后在 SM6650 上跑同一批留出样本。三组结果使用相同前缀、mask、权重和 SDK。

| SM6650 W8A16（入口拆分 + 分层 mask） | greedy code | logits 平均绝对误差 | K 平均绝对误差 | V 平均绝对误差 |
| --- | ---： | ---： | ---： | ---： |
| 原 1024 项 ReduceSum（基线） | 3/12 | 1.800 | 0.144 | 0.106 |
| **分块归约（8 块）** | **6/12** | **0.418** | **0.029** | **0.044** |

同一份 tails 编码在同一版图上的 CPU Q/DQ 复算为 7/12、logits 0.436、K 0.033、V 0.044；设备与模拟的差距从 3.3 倍缩到同一量级，只有 1 个 code 不同，逐层 K/V 误差也不再随层数放大（第 0/1 层第二个 token 的 K 为 0.0030/0.0206）。把权重量化关掉、只保留 16 位激活，CPU 复算仍是 7/12（logits 0.414），说明剩下的是 16 位激活本身的噪声，不是 int8 权重。

**门槛与后续。** greedy 仍未通过（6/12）；这 12 个留出样本的最小 top-1/top-2 间隔是 **0.0178**，要全部复现需要 logits 误差约 0.005 量级。把权重升到 16 位不会改变结果；继续改编码只能换来零点几个 code，且会牺牲校准外样本的余量。要达到逐码一致，需要换数值方案（例如对 RMSNorm 和注意力分数单独用更高精度、或按 head 分组归一化），或者按线上采样规则做回放验收。因为 gate 未过，本轮没有做 15 次 vs 3 次宿主提交的延迟 A/B，也没有把首步接回三组五步。

工件：`runs/qwen3-tts-0.6b/htp-single-step-split-input-custom/`（编码审计、三份 CPU 复算、三轮真机探针与 `fp32-taps-*.npz`）、`runs/qwen3-tts-0.6b/htp-single-step-chunked-custom/`（改写后的 FP32 报告、AIMET 校准、DLC、真机 `numeric.json`）。12 个留出前缀仍来自真实 Talker ONNX 对确定性合成 codec prompt 的 forward，自然文本、参考音频和完整 TTS 尚未验收。

## 剩余误差归因：token0 流

同一份 tails 编码在 CPU Q/DQ 上做逐组反事实（`--disable-quant <regex>` 把匹配的激活量化器留在 FP32，其余不变）：

| 关掉的量化组 | greedy code | logits 平均绝对误差 |
| --- | ---: | ---: |
| 注意力分数 / Softmax（20 个量化器） | 7/12 | 0.434 |
| token0 的 norm 链 | 9/12 | — |
| token0 的残差 `Add`/`Add_1` | 7/12 | — |
| token0 的 MLP | 6/12 | — |
| **整个 token0 流（151 个量化器）** | **12/12** | 0.200 |

注意力路径几乎不影响结果，权重也不是瓶颈；token0（第 2–4 层）的残差幅值分布是 p50 4.6、p99 34、p99.9 563、max 14010，逐张量 16 位编码的步长因此是 0.43，典型元素只剩约 10 个量化级。范围被极少数离群元素撑开，这是 16 位 per-tensor 量化的结构性限制，不是某个算子实现的问题。

TF-enhanced 校准范围（`--quant-scheme tf_enhanced`）在同一批样本上只有 2/12，比 min-max 更差，不采用。把 token0 流（161 个激活）换成 float16 复算是 **11/12**、logits 0.183、K 0.019、V 0.011，数值上已经够用；但 AIMET 的 2.0.0 编码文件不写 float16 行（本次导出仍是 663 条 uint16 + 36 条 int8），混合精度 DLC 需要另找编码表达方式，这是下一步要先验证的转换问题。

## 宿主提交开销的实测（SM6650）

在跑融合图之前先把“每次提交的固定开销”量出来。`scripts/time_qwen_cp_dlc_android.py` 用同一条链路（`qnn-net-run --num_inferences N --profiling_level basic` → `qnn-profile-viewer`）取每次执行的 NETRUN 与后端计时，解析 `profile.csv` 里每个 inference 的 `EXECUTE` 行。

当前 W8A16 首步图（入口拆分 + 分块归约，12 次连续执行，SM6650）：

| 指标（每次提交） | p50 | p95 | 最小 | 最大 |
| --- | ---: | ---: | ---: | ---: |
| NETRUN 执行总时长 | 16.76 ms | 21.69 ms | 11.62 ms | 22.84 ms |
| 加速器执行（Accelerator） | 13.72 ms | 14.08 ms | 9.40 ms | 14.29 ms |
| RPC 往返 | 15.27 ms | 15.87 ms | 11.29 ms | 15.94 ms |

NETRUN 总时长减去加速器时间是每次提交的固定开销：**p50 3.05 ms**（其中 RPC 往返减去加速器为 1.66 ms）。这是 `qnn-net-run` 的量法，包含它自己每次读写张量文件的 I/O，比绑定缓冲区后的应用内 `QnnGraph_execute` 偏高，只能当上界。

按同一批数学量外推（15 步一帧、步间不共享提交）：

| 提交方式 | 估计整帧 | 相对 15 次提交 |
| --- | ---: | ---: |
| 15 次提交 | 251 ms | — |
| 3 次提交（五步一组） | 215 ms | −36 ms（−14%） |
| 1 次提交 | 209 ms | −43 ms（−17%） |

这里用的是**首步（两 token prefill）**的数学时间，第 2–15 步是单 token 解码、更便宜，真实帧里数学占比更低、固定开销占比更高，融合的相对收益会比上表更大；反过来，应用内绑定缓冲区会削掉文件 I/O 那部分，绝对收益会小一些。两个方向都还没有实测，必须用真正的融合 DLC 复核。

顺带确认了两件会挡住 A/B 的事：`static-decode-preflight/code_predictor.aimet-w8a16.dlc`（15 次提交的单步基线）在设备上 `createGraphsFromIrGraph failed`、`OpConfig` 校验失败，不能直接当基线；一算子小图也不 compose，说明固定开销只能从真实图的两档提交方式对比里测，不能用玩具图代替。要做真正的 15 vs 3 vs 1 对比，需要先把现有 HTP 适配（整数注意力、外部/分层 mask、逐 token 拆分、分块归约）移植到单 token 解码步和五步分组导出，让三档图都能在 SM6650 上起图。

### 单 token 解码步已经能起图，但数值还不对

`scripts/export_qwen_cp_decode.py` 从同一 pinned 模型导出第 1 个解码步（cache 长度 2）：去掉全零的解码 mask 与 NaN 守卫、把 GQA 的 `Expand` 换成 `Concat`、21 处 `ReduceMean` 换成两级分块 `ReduceSum`，其余结构与首步一致。FP32 对照原动态模型的同一 generation step 是 **12/12** code 一致（logits/KV 在 `atol=1e-4` 内）。

W8A16 用 27 个解码状态（首步输出 code 与 KV）校准，CPU Q/DQ 为 9/12、logits 0.177；转成 DLC 后在 SM6650 上能起图、能执行，但同一批输入的首个样本 code 从 483 变成 1666，logits 平均绝对误差 **3.14**、K 误差 0.20，比 CPU 模拟（0.18）大一个量级。也就是说解码步还有一个设备侧数值问题（候选：单 query 的注意力 `MatMul` 走 GEMV 路径、输入 KV 的量化、5 维 `Concat` 的排布），要单独定位后才能当部署件。这不影响下面对提交开销的测量，但意味着“融合图能不能用”还要过这一关。

### 提交开销：用真实的首步与解码步重算

| 每次提交（SM6650） | 首步（2 token prefill） | 解码步（1 token，cache 2） |
| --- | ---: | ---: |
| NETRUN 执行 p50 | 16.76 ms | 12.65 ms |
| 加速器执行 p50 | 13.72 ms | 10.83 ms |
| 固定开销（NETRUN − 加速器） | 3.05 ms | 1.82 ms |
| RPC − 加速器 | 1.66 ms | 1.48 ms |

一帧 = 1 次首步 + 14 次解码，15 次提交实测外推为 **193.9 ms**，其中数学 165.3 ms、固定开销 28.5 ms（按 RPC 口径 22.4 ms）。合并成 3 次提交约 170.7 ms（省 23 ms，12%），合并成 1 次约 166.8 ms（省 27 ms，14%）。再加上当前 15 次流程每步都要把逐渐变长的 KV 作为输入输出各传一遍（最多 160 KiB），图内保留 KV 还能省掉这部分拷贝，所以 3 次/1 次的真实收益应该略高于上表。这些仍是外推；3 个五步分组还没导出，等导出后在同 Context、同预热下测。

### 解码步的两个设备侧问题

**1. Int_32 索引输入不生效。** 用 `previous_code` = 0 / 1 / 5 / 1600 分别跑同一个 DLC，四个结果逐元素相同，都等于 FP32 用索引 0 的结果（差 5.8×10⁻⁴）。DLC 里该输入确实是 `Int_32`、`Gather` 也接在它上面，但值没有进入图。改成宿主直接传 embedding（`--embedding-input`，把 `Gather` 换成图输入 `previous_embedding [1,1,1024]`）后，同一批样本的 K/V 误差从 0.20/0.10 降到 **0.0072/0.0036**，说明主干已经对了；这也顺带避开了 int64→int32 的边界类型问题。

**2. 偏差集中在最终 RMSNorm。** 换成 embedding 输入后，设备 logits 误差 1.16（CPU Q/DQ 0.177）。逐张量看：最终 norm 输出差 **0.93**，head 的 logits 差 1.16，而主干 K/V 只有 0.007。按样本算设备/FP32 的逐元素中位数比值是 0.87–0.98，即归一化因子偏差 4–13%（FP32 与 CPU Q/DQ 都不偏）。最终 norm 的 Pow/norm_partial/norm_total 编码分别是 0.0243/0.0271/0.1075，目标和约 7028，量程看起来正确，所以更像是这一段在设备上的累加精度问题，而不是编码截断。

下一步：在 embedding 输入版上把 21 个 norm 输出和最终隐藏态一起 tap，确认是否只有最终 norm 偏（之前那次 22 tap 的跑测用的是坏掉的 int 输入，数值作废），再决定是对该段换 fp16 还是改分块层数。

### 解码步设备偏差已修：GQA 重复折叠的网格错位

把设备上的偏差追到第 4 层注意力内部后，逐张量看到：q/k norm、分数、Softmax 都与 FP32/CPU Q-DQ 同级，只有 **P@V 之前那次 GQA 头重复**出了问题。V 的 tap 显示缓存位置（0、1）整体偏移 **−0.621**，新 token（位置 2）不偏；而 (zero_point_in − zero_point_out) × scale = (30531 − 32768) × 0.000278 = −0.623。也就是转换器把这个重复折叠成了一次缓冲复用，却用下游（对称）网格去解释上游（非对称）网格的量化数据。

修复是在编码层面把重复的**上游**（KV 拼接与其后的重复）对齐到**下游消费者**的对称网格：`--align-repeats`（`scripts/audit_qwen_cp_encodings.py`）。先试过反向对齐（把下游改成上游的非对称网格），转换器能出 DLC 但 SM6650 起图失败，所以方向只能是“上游服从下游对称网格”。

| 解码步 W8A16（12 个留出样本） | greedy code | logits 平均绝对误差 | K | V |
| --- | ---: | ---: | ---: | ---: |
| 原始（Int_32 索引输入） | 0/12 | 4.59 | 0.177 | 0.099 |
| 改为 embedding 输入 | 5/12 | 1.162 | 0.0072 | 0.0036 |
| **再对齐重复网格** | **10/12** | **0.149** | 0.0072 | 0.0036 |
| CPU Q/DQ 对照 | 9/12 | 0.177 | — | — |

设备现在已经优于 CPU Q/DQ。把这套对齐套到首步图上结果**没有变化**（6/12、logits 0.418）：首步的 V 路径网格本来就一致，它的剩余误差仍是 token0 那条流的动态范围问题，不是这个机制。

`audit_qwen_cp_encodings.py` 新增两个可复用开关：`--align-views` 把 Cast/Reshape/Unsqueeze 这类视图张量对齐到上游网格，`--align-repeats` 把重复的上游对齐到下游对称网格；后者是这次真正生效的那个。

## 三组五步融合图:FP32 等价、可转换、可执行

`scripts/export_qwen_cp_groups.py` 按 0–5、5–10、10–15 建三组，每组五步共享同一份权重。适配与单步一致：每步的 GQA `Expand` 换成 `Concat`、解码步去掉全零 mask 与 NaN 守卫、21 处 `ReduceMean` 换成两级分块 `ReduceSum`。另外两处是必须的：第 1 组的两 token prefill 要带逐 token 残差/MLP 拆分（不带拆分时 Q/DQ 只有 0/60 个 code）；第 2、3 组首步改用 embedding 输入（Int_32 索引输入在设备上不生效）。

FP32 对照是同一个 pinned 模型的 15 次调用链（含每步产生的 code 与 KV）：三组各 27/27 校准、12/12 留出序列一致。W8A16 校准后再套用本轮的重复网格对齐，转换出的 DLC 各约 112 MB，SM6650 全部能起图、能执行。

| 组 | 5 次单独提交（exec p50） | 融合 1 次（exec p50） | 差 | 加速器（融合 vs 5 次） | device code | CPU Q/DQ code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01–05（prefill + 4 解码） | 67.36 ms | **67.12 ms** | −0.24 | 64.52 vs 57.04 ms | 23/60 | 21/60 |
| 06–10 | 63.25 ms | **59.36 ms** | −3.89 | 57.36 vs 54.15 ms | 38/60 | 38/60 |
| 11–15 | 63.25 ms | **60.64 ms** | −2.61 | 57.69 vs 54.15 ms | 47/60 | 47/60 |

整帧（1 次首步 + 14 次解码 vs 三组一次）：

| 提交方式 | 整帧（exec p50 相加） | 相对 15 次 |
| --- | ---: | ---: |
| 15 次（实测分步） | **193.9 ms** | — |
| 3 次（三组融合） | **187.1 ms** | −6.7 ms（−3.5%） |

**结论：五步粒度上融合不划算。** 省下的只是每次提交的固定开销（约 1.5–1.8 ms × 12 ≈ 18–21 ms），但融合图的加速器时间反而多出 14 ms（每步 12.9 ms，单步是 10.8–13.7 ms），净收益被吃掉一半以上。原因是 HTP 的每次 graphExecute 固定开销本来就只有 1.8–3 ms，而整帧的数学量是 165 ms；把 5 步塞进一张图并不会让这些算子变便宜，反而因为图更大、每步执行略慢。

数值上 device 与 CPU Q/DQ 逐组几乎一致（23/60 vs 21/60、38/60、47/60），说明图执行是忠实的，差距全部来自 16 位量化在 5 步链式决策上的累积：整帧 108/180 个 code 一致。按音频验收还需要解码器判断，但 40% 的 code 不同对音质风险不小；要么先解决 token0 流的精度（fp16 复算 11/12），要么按采样回放验收。

### 15 vs 3 vs 1 的最终对比

| 提交方式 | 整帧 p50 | p95 | 加速器 p50 | 每步加速器 |
| --- | ---: | ---: | ---: | ---: |
| 15 次（1 首步 + 14 解码，分布合成） | 184.4 ms | 192.6 ms | 165.3 ms | 11.0 ms |
| 3 次（三组五步） | 185.2 ms | 194.1 ms | 179.6 ms | 12.0 ms |
| 1 次（15 步展开，12 帧连续） | 206.0 ms | 208.6 ms | 203.1 ms | 13.5 ms |

结论是**融合没有收益，而且图越大每步越慢**：每步加速器时间从 11.0（单步提交）→ 12.0（五步组）→ 13.5 ms（十五步展开）单调上升。省下的宿主提交开销只有 1.8–3 ms/次，整帧 12–14 次也就 20–40 ms，但融合带来的每步执行损失是 15–38 ms，两者基本抵消，展开图还更差。原因不在 RPC：SM6650 上一次 graphExecute 的固定成本本来就只有整帧的 8–15%，而更大的图会挤占 DSP 的缓存/调度，让同样的算子变慢。

展开图有一次单帧测量是 **144.3 ms**（N=1，加速器 142.9）。另一次连续 12 帧的原始执行顺序从 201.7、206.2、206.0、188.8 ms 开始，范围 188.8–208.6 ms。早期计时 JSON 把样本排序后存储，原始 Trace 顺序无法支持单调升温的归因。单帧结果尚缺少配对复验。另外展开图 186 MB，首次 prepare 约 10 分钟（可离线做 context binary），这也是部署成本。

**精度**：展开图的 12 个样本共 **34/180** 个 code 一致，**0/12** 帧全对。样本 0 一致 **4/15**，第 4 步首次偏离。三组在各自喂参考状态的条件下共 108/180，解码单步 10/12。后续以 [真机 15 次单步接力](qwen3-tts-cp-htp.md) 为等价与性能基线。

### 早期跨会话筛选的观察

早期数据用于筛选融合形状和量化改图。后续同进程常驻图 A/A 与 A/B 给出产品验收口径。当前参考输出来自十五个分步 W8A16 图与整数 KV 交接。 [当前真机对照](qwen3-tts-cp-htp.md#保留显式-kv-重复的离线-o3-单图)

### 交替运行的单步与五步筛选

上一节的 1.8–3 ms 来自 `qnn-net-run` 的 NETRUN 与加速器计时差值，包含该工具的文件 I/O。`scripts/ab_qwen_cp_dlc_android.py` 在同一台设备上交替启动独立 `qnn-net-run` 进程，每轮交换顺序，统计丢弃首样本后的中位数。这项筛选与常驻图同进程整帧验收采用不同的计时边界。

用**同一输入契约**（`previous_embedding` + cache=2 的 KV）对比「1 个解码步」和「从同一起点开始的 5 步分组」：

| 配对实验（同一会话，2 轮 × 6 帧） | 中位耗时 | 折合每步 |
| --- | ---: | ---: |
| 1 步图（`decode1-emb.dlc`） | 12.26 ms | 12.26 ms |
| 5 步图（`group-02_06.dlc`） | 61.10 ms | **12.22 ms** |

每步成本完全相同。反解 1 步 = M + O、5 步 = 5M + O，得 **O ≈ 0.05 ms**。这只说明 **`qnn-net-run` 口径下单次 graphExecute 的 DSP 侧成本可以忽略**，不代表整帧层面融合没有收益：同进程、常驻 context 的对照（见 `docs/experiments/qwen3-tts-cp-htp.md`）里，十五步单图 wall p50 186.446 ms、execute 186.263 ms、host 0.183 ms，十五次分步 A 是 194.779 / 191.281 / 3.660 ms——单图 execute 少 5.0 ms、host 少 3.5 ms，整帧 p50 −4.28%、p95 −11.492 ms，A/A 波动 0.10%。两个口径的差异来自运行器：`qnn-net-run` 每次调用都重新组图并自带输入输出文件 I/O，把分步的真实 host/组图成本掩盖掉了。

### 什么能真正改变耗时

在同一个配对框架下又测了两条常见的“省算子/省带宽”路线：

| 变量 | 配对结果 | 说明 |
| --- | ---: | --- |
| 去掉 128 宽归约的分块（每步少 60 个算子，−12%） | **−0.1%** | 算子数不是瓶颈 |
| W8A8（8 位激活） | **−5.0%** | 61.26 → 58.20 ms/5 步；精度掉到 0/12 序列 |
| W4A16（4 位权重） | 未生效 | AIMET 写出 40 条 `int4` 权重行，但转换后 DLC 权重仍是 `sFxp_8`，4 位没有被 HTP 路径接受 |

结论：**每步耗时由权重流决定**（每步约 67 MB 的 int8 权重，5 层 × 13.4M 参数），与算子数量、激活位宽关系都很小。同帧 Optrace 也独立指向同一处：`weights_to_vtcm` 的 `dma_wait` 占 41.1%，其中 `down_proj` 与 `gate_proj` 合计约 68.6%。能减半权重流量的是 4 位权重，而当前 QAIRT 转换器在 HTP 上没接受 AIMET 的 int4 编码（DLC 权重仍是 `sFxp_8`），需要 HTP 的 4 位 op config 才能继续。

### 更正

早期 15 次和 3 次结果包含跨会话样本合成。206.0 ms 对应早期单图的独立会话，单帧另测到 144.3 ms。已有执行顺序无法归因到单调升温。使用 O3 的后续常驻整帧实验已测到单图 p50 优势。 [当前真机对照](qwen3-tts-cp-htp.md#保留显式-kv-重复的离线-o3-单图)

### 合并 gate/up 投影与 4 位权重的实测

**gate/up 合并**:`scripts/merge_qwen_cp_mlp.py` 把每层两个 3072×1024 权重拼成一个 1024×6144 张量,一次 MatMul 再 Slice 回 gate/up。FP32 逐码 **12/12** 一致(25 个 MLP 作用域),转换后 FullyConnected 从 180 降到 156,确认合并没被转换器拆回去。同会话配对 A/B:**61.30 vs 61.12 ms,−0.3%**。即 DMA 是带宽受限,不是描述符/延迟受限,合并没有收益。

**4 位权重**:AIMET 的 2.0.0 编码里 `output_dtype: int4` 会被转换器**静默忽略**(DLC 仍是 `sFxp_8`)。改用 1.0.0 schema(每行显式 `bw: 4`)后转换器接受:

| 形式 | DLC 体积 | 5 步耗时 | 数值(对照 FP32) |
| --- | ---: | ---: | --- |
| W8A16 基线 | 112 MB | 61.3 ms | logits 0.56 |
| W4 + `--pack_4_bit_weights` | **67.6 MB** | 起图失败 | `QNN_TENSOR_ERROR_INVALID_TENSOR_PARAM` |
| W4 不打包 | 112 MB(`sFxp_8` 容器 + 4 位编码) | **25.2 ms** | logits **8.78**(CPU Q/DQ 4 位是 2.16) |

两条路各差一步:打包版体积和理论带宽都对了,但 SM6650 建图时拒绝该张量参数;不打包版能跑且**快 2.4×**,但数值明显错(容器按 8 位读、编码按 4 位解),说明 4 位权重的打包布局还没对上。这是目前唯一能把权重流量减半的方向,值得继续。

### 4 位权重:能跑、快 1.8×,但精度不够;块量化上不了设备

上一轮我手写的 2.0.0→1.0.0 编码转换把无符号激活标成了对称(`is_sym: True`),导致 4 位路径数值崩到 logits 8.78——那是转换器的错,不是 4 位的错。改用 AIMET **原生 1.0.0 导出**(`--encoding-version 1.0.0`)后同一批权重恢复正常:

| 4 位变体 | DLC | 设备状态 | 5 步耗时 | device logits | 逐码(60) |
| --- | ---: | --- | ---: | ---: | ---: |
| per-channel,不打包 | 112 MB | 可执行 | **33.6 ms(1.8×)** | 2.42 | 10 |
| per-channel,`--pack_4_bit_weights` | 67.6 MB | 起图失败 | — | — | — |
| block-32,不打包 | 130 MB | finalize 失败(1002) | — | — | — |
| block-32,打包 | 85.5 MB | 起图失败 | — | — | — |
| W8A16 基线 | 112 MB | 可执行 | 61.3 ms | 0.56 | 约 38 |

CPU 模拟里块量化确实更准(block-32 的 logits 1.50、逐码 17/60,per-channel 是 2.16、11/60),但块量化在 SM6650 上要么 finalize 失败、要么打包后起图失败;能落地的只有 per-channel 不打包,而它的逐码只有 10/60,远低于 W8A16 的约 38/60,达不到“精度不变差”的门槛。

结论:4 位是唯一能把权重流量减半的路(实测 1.8×),但当前 SDK 只让 per-channel 版本执行,精度代价过大。下一步要么做**混合精度**(只对 Optrace 里 DMA 等待最重的 `down_proj`/`gate_proj` 用 4 位,其余保持 8 位),要么解决块量化的 finalize/打包失败。

### 选择性 4 位:精度-速度曲线

给量化脚本加了 `--w4-pattern`(按 MatMul 节点名只把匹配的权重降到 4 位,其余保持 8 位),在同一个五步分组上逐档实测(同契约、同会话):

| 权重精度 | 4 位权重数 | 5 步耗时 | device logits | 逐码(60) |
| --- | ---: | ---: | ---: | ---: |
| W8A16(基线,含重复对齐) | 0 | 61.3 ms | 0.56 | 约 38 |
| 仅 `down_proj` 4 位 | 5 | 54.8 ms(−10.6%) | 1.81 | 12 |
| 整个 FFN 4 位 | 15 | — | 1.76(模拟) | 16(模拟) |
| 全部权重 4 位 | 90 | 33.6 ms(−45%) | 2.42 | 10 |

曲线很陡:只要 FFN 里有一处 4 位,逐码就从约 38 掉到 12。原因是代码链式传递——前 5 步里任一 code 变化都会改变后续所有步的输入,`down_proj` 又直接进残差。所以在 per-channel 4 位这条路上拿不到「−20% 且逐码不退」的交点。

块量化 4 位在模拟中得到 logits 1.50、逐码 17/60，仍低于 W8A16。当前设备在 finalize 返回 1002，尚无可用于整帧验收的同配置结果。

### 块量化 4 位在 runtime 侧不支持(证据)

SM6650 上给块量化 DLC 抓 logcat,失败点很明确:

```
tcm_migration.cc:2217::ERROR:no properties registered for q::QNN_FullyConnected_w_blk_scale
graph_prepare.cc:4125::ERROR:Oops: Could not prepare op with id 0x1e68900000071
QnnDsp <E> Failed to finalize graph (id: 1) with err 1002
```

转换器产出了 `FullyConnected` + block scale 的算子类，本次 QAIRT 2.50.40 HTP prepare 日志表明该操作缺少 TCM 属性注册。五步 per-channel 4 位可运行，逐码结果见上表。现有 4 位结果只用于筛选，整帧精度继续以分步 W8A16 的 greedy code 验收。

### 注意力单独 4 位与 VTCM 配置

- 只把 q/k/v/o 投影降到 4 位(20 个权重):**51.0 ms(−16.7%)**,但 device logits 2.24、逐码约 15/60,仍然远低于 W8A16 的 38/60。至此 4 位在 FFN、注意力和全权重三个范围都试过,没有一个能守住精度。
- 给配对 A/B 工具加了 `--htp-a/--htp-b`(每臂独立的 HTP 图配置 + `libQnnHtpNetRunExtensions.so`),试 `vtcm_mb=2`(基线)vs `8`:走 `qnn-net-run --config_file` 时图直接起不来(`ComposeGraphs Failed`),该路径需要并行会话那套 x86 context 生成流程才能生效,本轮没打通。

**注意一个对比口径**:4 位实验用的是 AIMET 原生 1.0.0 编码,没有做 GQA 重复的网格对齐;W8A16 基线用了对齐后的 2.0.0 编码(0.56 vs 未对齐 0.78)。所以 4 位的 logits 里有一部分是对齐缺失,下一轮应先给 1.0.0 编码补上对齐再重测。

### 权重逻辑读取量和等效吞吐

按图结构估算，W8A16 每步涉及约 68.2 MB 权重。假定这些权重每步各读取一次，一帧 15 步的逻辑读取量约 **1022 MB**。用这个估算除以整帧延迟可得到等效吞吐。实际 DRAM 字节量还需要硬件计数。

| 整帧耗时 | 等效权重带宽 | 说明 |
| --- | ---: | --- |
| 194.8 ms(15 次分步) | 5.25 GB/s | 基线 |
| 186.4 ms（离线 batched GQA O3 单图） | 5.48 GB/s | 整帧实测 |
| 182.6 ms（离线 repeat-clip O3 单图） | 5.60 GB/s | 整帧实测 |
| 155 ms | 6.60 GB/s | 同逻辑读取量下的假设 |

真机 Optrace 的 `weights_to_vtcm` 等待占两种单图各自采集的 Dominant Path Cycles 的 41.1% 和 42.6%。这些结果支持把 FFN 的权重等待列为热点。当前数据支持计算等效吞吐，缺少测定硬件带宽上限所需的实测字节量。 [整帧实测和 Optrace](qwen3-tts-cp-htp.md#保留显式-kv-重复的离线-o3-单图)

### 目标判定

当前验收要求同进程常驻的十五步单图相对十五次分步 W8A16，p50 至少降 5%、收益超过 A/A 波动、p95 无回退，并逐帧匹配分步的 greedy code。离线 repeat-clip O3 已通过性能门槛，整帧精度为 69/96，需要继续定位首个失配。155 ms 留作带宽估算的参考点。 [当前验收证据](qwen3-tts-cp-htp.md#保留显式-kv-重复的离线-o3-单图)

### AdaRound 对 4 位权重的恢复量

用 AIMET 的 `Adaround.apply_adaround` 在单步解码图(`cp_decode1_emb.onnx`)上优化 35 个投影权重的取整方向,500 迭代/层,实测耗时 686 s。

| 精度 | greedy code | logits | 每步耗时 |
| --- | ---: | ---: | ---: |
| W8A16(同图) | 10/12 | 0.177 | 12.26 ms |
| 4 位,普通取整(模拟) | 3/12 | 1.266 | — |
| **4 位 + AdaRound(模拟)** | **6/12** | **1.067** | — |
| 4 位,普通取整(设备) | — | 1.625 | 7.61 ms |
| **4 位 + AdaRound(设备,权重已回写)** | — | **1.496** | **7.41 ms** |

AdaRound 确实带来可测收益(模拟 logits −16%、逐码 3→6;设备 −8%),但离 W8A16 的 0.177 还差一个量级。按实测速率,官方建议的 15k 迭代需要约 **5.7 小时/35 个权重**,而即便把 1.07 再降 6 倍才到 W8 水平——取整优化无法弥补 per-channel 4 位的量化噪声。

### 敏感层分析与混精度、AdaScale 的恢复量

在单步解码图上逐组把权重降到 4 位(其余保持 8 位),用同一批留出前缀量 Q/DQ:

### 网络调研与 HTP 目标是否影响 4 位

查到两条关键资料:

- ExecuTorch 的 QNN 量化指南:方案表里 `use_16a4w`(16 位激活 + 4 位每通道权重)标注 **min arch V68**,`use_16a4w_block`(LPBQ 块量化)标注 **min arch V73**,并建议 V73+ 用 `16a4w_block, group_size=32`;
- Qualcomm 支持论坛有一帖 **“Qnn FullyConnected not support LPBQ”**(QNN 2.41),与我们在 FC 上遇到的 `FullyConnected_w_blk_scale` 无属性一致。

同时“Linear 转 Conv2d”确实是业界做法,但那篇详细的中文实践是 **Apple ANE**(ANE 上 Linear 结果错误、必须换 Conv2d),不是 QNN。

于是按 HTP 目标重试(排除“转换时没声明后端”这个变量):

| 转换参数 | 结果 |
| --- | --- |
| `--target_backend HTP --target_soc_model SM6650` | 转换器报 **SOC model SM6650 is not supported** |
| `--target_backend HTP --target_soc_model SM8550`(同为 V73) | 同上,**SM8550 也不在支持列表** |
| `--target_backend HTP --target_soc_model SM8650`(V75) | 转换成功,但设备仍是 `QnnDsp 7004 / INVALID_TENSOR_PARAM` |
| 默认目标(之前的全部实验) | 同样的 7004 |

进一步用 SDK 自带的 `backend_info.is_soc_model_supported` 探测:`SM8650 True`、`SM8750 True`、**`SM8550 False`、`SM6650 False`**。也就是说这个 QAIRT 2.50.40 构建的后端感知只覆盖 V75/V79 级别,根本没有把 V73 的机型列进去——这与 ExecuTorch 文档写的「V73+ 支持 16a4w_block」不一致,属于 SDK 构建/版本的差异。

结论:4 位不可用不是算子选择问题(FC/1×1/1×2/3×3 Conv 全试过),而是**这个 SDK 构建在 V73 上没有把 4 位张量路径打开**;换个明确支持 V73 4 位的 QAIRT 版本才是正解。
