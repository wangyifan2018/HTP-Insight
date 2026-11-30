# Qwen3-TTS Code Predictor 4 位权重(W4)实验记录

记录 0.6B Base Code Predictor（CP）在 HTP 上使用 4 位权重的实测。当前设备 SM6650（Hexagon V73）和 QAIRT 2.50.40 支持 `sFxp_8` 张量承载逐通道 4 位编码，并能准备紧凑的 HTP Context。`--pack_4_bit_weights` 输出的显式 `sFxp_4` DLC 在组图阶段被拒。 [Seq-MSE 同权重复测](#36-seq-mse-的-sm6650-复验)

完整 15 步分步在 SM6650 上的 p50 降低 42.3%，逐帧一致和自由运行音频未通过。旧版 CPU Seq-MSE 音频的权重实际等同 FP32，已重新标注。 [整帧实测、音频与复跑](qwen3-tts-cp-seqmse-sm6650.md)

## 1. 一句话结论

- **算法成立**:AdaRound 4 位权重在 teacher-forcing 下逐码 924-932/960(96-97%),W8 是 943-960;
  音频 ASR 能完整转写,朴素 4 位只能转出 "Hello!"。
- **显式 4 位张量被拒**:SM6650/V73 + QAIRT 2.50.40 在“建 `sFxp_4` 张量”阶段就拒绝:
  `QnnDsp <E> exits with 7004, tensor parameters not supported` /
  `QNN_TENSOR_ERROR_INVALID_TENSOR_PARAM`。与算子形态(FC、1x1/1x2/3x3 Conv)、
  量化模式(每通道/块)、转换目标(默认、SM8650)都无关。
- **分步部署路径**。保留 Seq-MSE 的逐通道 W4 权重，在转换时采用已验证分步链的 A16 编码。单步已与 CPU Seq-MSE 匹配 12/12 个 code。 [Seq-MSE 同权重复测](#36-seq-mse-的-sm6650-复验)

## 2. 环境

| 项 | 值 |
| --- | --- |
| 设备 | SM6650(HONOR MTN-AN80),Hexagon V73,Android 16 |
| QAIRT | 2.50.40.260831,转换在 `htp-insight-qairt:2.50.40`(arm64)镜像里跑 |
| AIMET | 2.44(`runs/aimet-env`,`aimet_onnx`) |
| 模型 | `romara-labs/Qwen3-TTS-12Hz-0.6B-Base-ONNX`(HF 镜像 `hf-mirror.com`) |
| 关键权重 | `code_predictor.onnx` + `code_predictor.onnx.data`(约 420 MB) |

镜像内固定环境变量:

    export PYTHONPATH=/opt/qairt/lib/python QNN_SDK_ROOT=/opt/qairt QAIRT_SDK_ROOT=/opt/qairt
    export LD_LIBRARY_PATH=/opt/qairt/lib/aarch64-oe-linux-gcc11.2

## 3. 结论证据

### 3.1 精度:teacher-forcing 逐码(3 段文本 x 60 帧 x 16 = 960 码)

固定 FP32 的 Talker 轨迹(每帧 hidden 与 g0),只替换 CP:

| 文本 | W8 | 朴素 W4 | AdaRound W4 |
| --- | ---: | ---: | ---: |
| The weather is nice today. | 960/960 | 139 | **932** |
| Please read ... natural pace. | 943/960 | 153 | **924** |
| Speech synthesis should sound ... | 956/960 | 125 | **926** |

### 3.2 精度:ASR(同一段 36 帧闭环音频)

| CP 权重 | whisper-tiny 转写 |
| --- | --- |
| FP32 | Hello, this is a short test of speech synthesis. |
| W8 每通道 | Hello, this is a short test of speech synthesis. |
| W4 朴素 | **Hello!** |
| W4 + AdaRound | Hello, this is a short test of speech synthesis. |

闭环逐码会归零(W8 26/576、AdaRound 20/576),但音频仍正确——**逐码一致率不是音频质量的代理**,
验收要用 ASR/WER。


### 帧级 teacher-forcing 的音频(36 帧,固定 FP32 Talker 轨迹)

同一段长句、同一 speaker,只替换 CP:

| CP | ASR 转写 | 整帧逐码全等(36 帧) |
| --- | --- | ---: |
| FP32 | Hello, this is a short test of speech synthesis. | 36/36 |
| W8 | 同上 | 6/36 |
| 朴素 W4 | 同上 | 0/36 |
| AdaRound W4 | 同上 | 0/36 |

**重要发现**:teacher-forcing 下四种权重**都能被 ASR 正确转写**,连朴素 W4 也可以。原因是 teacher-forcing 把 Talker 的 hidden/code0 固定为 FP32 的值,词语信息主要来自 Talker 状态,15 个残差 codebook 的误差对可懂度影响较小。

对比自由运行(闭环)的结果——那里 Talker 的下一帧输入来自 CP 生成的 code,朴素 W4 只出 "Hello!",AdaRound W4 能整句复述。

结论:**音频验收必须用自由运行**,teacher-forcing 只能用来隔离 CP 的逐码误差;两者不能混用。


### 音频质量分析:破音来自哪里,混精度能救多少

对同一段文本、同一 speaker 的音频做客观分析(24 kHz,教师强制与自由运行各一组):

| 变体 | RMS | 峰值 | >6 kHz 能量占比 | 逐码(576) |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 0.079 | 0.498 | 0.083 | 576 |
| W8 | 0.079 | 0.413 | 0.084 | 327 |
| 朴素 W4 | 0.072 | 0.551 | **0.134** | 51 |
| **AdaRound W4** | 0.077 | 0.423 | **0.080** | 142 |
| AdaRound + down 8 位 | 0.077 | 0.447 | **0.073** | 150 |
| AdaRound + 整个 FFN 8 位 | 0.078 | 0.383 | 0.077 | 191 |

结论:

1. **没有数字削波**(所有片段 0 个满幅样本);朴素 W4 的听感“破音”对应 **>6 kHz 能量高出 60%**(0.134 vs 0.083),这是 4 位量化噪声落在高频段;
2. **AdaRound W4 的高频能量 0.080,已经和 FP32 的 0.083 持平**,客观指标上不比 W8 差;
3. 之前的音频是**峰值归一化到 0.9**,比官方 `post_process`(voiced RMS→0.10 + 0.8 软膝 tanh 限幅)响约 5 dB 且没有限幅,听感会更冲——现已按官方流程实现(RMS 归一 + 软膝限幅);
4. 混精度里 **down 8 位** 最划算:高频 0.073(略优于 AdaRound)、逐码 +6%,每层权重从 50% 涨到 61%;**整个 FFN 8 位** 逐码 +35%(191/576)但字节回到 85%,基本等于放弃 4 位的速度收益。


### SmoothQuant/AWQ 类缩放:在这个模型上收益恰好为零

SmoothQuant 的思路是把激活的离群值迁到权重:y = (x/s)·(W·s)。我们在 35 个加权 MatMul 上按 α ∈ {0, 0.25, 0.5, 0.75, 1} 做网格搜索(`scripts/study_qwen_cp_smoothquant.py`),用真实校准激活算相对误差:

| 场景 | RTN 相对误差 | 最优缩放 | 比值 |
| --- | ---: | ---: | ---: |
| 35 个 MatMul 均值 | 0.1968 | 0.1968 | **×1.00** |
| 合成极端样例(单行 12×、单通道 15×、scale 跨度 17×) | 0.1615 | 0.1615 | **×1.00** |

原因是**逐输出通道的权重量化对输入通道缩放不变**:缩放使第 i 行的量化误差与 x_i 同比例变化,乘回去正好抵消。SmoothQuant 只在“激活逐张量量化”时才有效,而我们激活是 16 位逐张量、瓶颈在权重。

### SeqMSE 是目前更强的 4 位方法(46 秒)

`aimet_onnx.sequential_mse.apply_seq_mse` 逐个权重扫编码候选(20 个),最小化该层输出 MSE:

| 4 位方法 | 逐码 | logits | 耗时 |
| --- | ---: | ---: | ---: |
| 朴素 RTN | 3/12 | 1.266 | — |
| AdaRound(500 迭代) | 6/12 | 1.067 | 686 s |
| **SeqMSE(20 候选)** | **7/12** | **0.819** | **46 s** |
| SeqMSE + AdaRound | 6/12 | **0.760** | 850 s |
| W8A16 参考 | 10/12 | 0.177 | — |

SeqMSE 既更准又快一个数量级,应该作为 4 位流程的默认第一步;AdaRound 可以叠加在其后。


### SeqMSE 的音频(官方后处理,36 帧)

| 设定 | 变体 | >6 kHz 能量 | ASR |
| --- | --- | ---: | --- |
| teacher | FP32 | 0.083 | 整句正确 |
| teacher | 朴素 W4 | 0.134 | 整句正确(高频明显) |
| teacher | AdaRound W4 | 0.080 | 整句正确 |
| teacher | **SeqMSE W4** | **0.083** | 整句正确 |
| teacher | SeqMSE + AdaRound | **0.068** | 整句正确 |
| 自由运行 | **SeqMSE W4** | **0.083** | 整句正确 |
| 自由运行 | SeqMSE + AdaRound | 0.101 | 整句正确 |

SeqMSE 的 4 位音频在**自由运行**下高频能量 0.083,与 FP32 完全一致;朴素 W4 是 0.134。SeqMSE + AdaRound 在 teacher-forcing 下最低(0.068),但自由运行时随内容分叉有所波动。

### 3.3 设备:4 位被拒的过程

| 尝试 | 结果 |
| --- | --- |
| 4 位 FC,打包 `--pack_4_bit_weights` | `tensorCreateGraphTensor failed`(7004) |
| 4 位 1x1 / 1x2 / 3x3 Conv,打包 | 同上 |
| 4 位不打包(8 位容器 + 4 位编码) | 能跑(103 ms),逐码 2/180,数值无效 |
| 4 位块量化 Conv(block 16/32/64/128) | 1x1 报 7004;3x3 在 compose 时 segfault |
| 4 位块量化 FC | `FullyConnected_w_blk_scale` 无属性,finalize 1002 |
| 8 位 Conv(对照) | 正常,accelerator 99 us |

`qairt-dlc-info` 显示:打包版有 555 个 `sFxp_4` 权重;不打包版 `sFxp_4` 为 0、但有 555 条
`bitwidth 4` 编码。`libQnnHtpV73Skel.so` 里 `pack_4bit_weights` 全部挂在 `ConvLayer`,
FullyConnected 的 4bit 符号为 0。

### 3.4 SDK 后端感知范围

    from qti.aisw.converters.common import backend_info
    backend_info.is_soc_model_supported("SM8650")  # True
    backend_info.is_soc_model_supported("SM8750")  # True
    backend_info.is_soc_model_supported("SM8550")  # False
    backend_info.is_soc_model_supported("SM6650")  # False

`--target_backend HTP` 时 SM6650/SM8550 直接报 `SOC model ... is not supported`;SM8650 能转换,
但设备仍 7004。即这个构建的后端感知只覆盖 V75/V79。

### 3.5 外部资料

- ExecuTorch QNN 量化指南:`use_16a4w`(4 位每通道)min arch V68;`use_16a4w_block`(LPBQ)min arch V73。
- Qualcomm 支持论坛:"Qnn FullyConnected not support LPBQ"(QNN 2.41)。
- “Linear 转 Conv2d”的详细实践是 Apple ANE 的文章,不是 QNN;但数学等价本身成立(1x1 Conv = 加权 MatMul)。

### 3.6 Seq-MSE 的 SM6650 复验

将已经用于 CPU 听感实验的 Seq-MSE 权重回写到同一个解码步 ONNX。以同一份 1.0.0 编码分别生成显式打包和未打包 DLC。两份都保留 36 个逐通道 4 位权重和 A16 激活。

| 产物 | 编译产物 | SM6650 结果 |
| --- | --- | --- |
| 带 `--pack_4_bit_weights` | 43.1 MB DLC、36 个 `sFxp_4` 权重 | Android 组图失败。按 SM6650/V73 配置离线准备也以 `7004` 拒绝 `sFxp_4` |
| 不加打包参数 | 83.4 MB DLC、36 个 `sFxp_8` 权重，编码为 4 位 | Android 可执行，且可离线生成 42.0 MB O3 Context。等价 W8 Context 为 82.3 MB |

未打包的 Seq-MSE DLC 用训练导出的 A16 编码时，12 条留出输入只匹配 CPU Seq-MSE **1/12** 个 code。保留同一份 Seq-MSE W4 权重和 4 位编码，改用既有 HTP 分步的 A16 激活编码后，单步提高到 **12/12**，相对 FP32 为 **7/12**。对齐版普通 NetRun 的 p50/p95 为 **6.882/7.781 ms**，logits 对 FP32 的平均绝对误差从 1.409 降至 0.812。这是带已知输入的单步精度检查，完整 15 次分步的反馈链与自由运行音频仍需验收。 [原打包设备日志](../../runs/qwen3-tts-0.6b/htp-seqmse-w4-support/packed/device.log) · [离线明确错误](../../runs/qwen3-tts-0.6b/htp-seqmse-w4-support/x86-packed-input/prepare.log) · [未打包 Context 回执](../../runs/qwen3-tts-0.6b/htp-seqmse-w4-support/context-comparison.json) · [对齐版计时](../../runs/qwen3-tts-0.6b/htp-seqmse-w4-support/aligned/timing.json)

对齐版离线 O3 Context 在设备上也匹配 **12/12** 个 CPU Seq-MSE code。与同配置的 W8 O3 Context 相比，文件从 **82.34 MB** 降到 **41.99 MB**。用相同输入调用 `qnn-net-run --retrieve_context`，各自丢弃第一个样本，稳态中位时间从 **12.618 ms** 降到 **6.572 ms**。两次执行各自启动进程。分步扩展采用这一组合，保持整数 KV 交接并逐步验证各 codebook。 [对齐版离线真机回执](../../runs/qwen3-tts-0.6b/htp-seqmse-w4-support/aligned-context-comparison.json) · [Qualcomm INT4 算子说明](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_guidelines_int4_weights.html)

## 4. 复现步骤

### 4.1 准备模型

    dir=runs/inbox/qwen3-tts-0.6b
    # 必需:code_predictor.onnx/.data、embeddings/*、talker_prefill.onnx/.data、vocoder.onnx/.data、talker_decode.onnx
    # talker_decode.onnx.data 与 talker_prefill.onnx.data 内容相同(前 1 MB SHA 一致),可软链
    cd "$dir" && ln -sf talker_prefill.onnx.data talker_decode.onnx.data

### 4.2 AdaRound(单步解码图,500 迭代 / 35 个投影)

AdaRound 会跳过共享参数,所以必须在**单步图**上做,再把权重回写:

    chunk=runs/qwen3-tts-0.6b/htp-single-step-chunked-custom
    runs/aimet-env/bin/python -m scripts.quantize_qwen_cp_step --work "$chunk" \
      --model "$dir/cp_decode1_emb.onnx" \
      --feeds "$chunk/decode-emb-inputs.npz" --calibration-feeds "$chunk/decode-emb-calibration.npz" \
      --calibrate --encoding-version 1.0.0 --weight-bits 4 \
      --adaround-iterations 500 --adaround-pattern '_proj/MatMul$' \
      --save-weights "$chunk/decode-adaround-weights.npz" \
      --save-encodings "$chunk/decode-adaround.encodings" \
      --reference "$chunk/decode-fp32-step1.npz" --output "$chunk/aimet-adaround"

耗时约 686 s。结果:模拟逐码 6/12、logits 1.067(朴素 3/12、1.266;W8A16 10/12、0.177)。

### 4.3 权重回写 + 重建图

**不要直接 patch 多步/单图**(布局不同,会得到错误结果)。正确做法是 patch 源模型再重建:

    PYTHONPATH=. .venv/bin/python -m scripts.patch_qwen_cp_weights \
      --source "$dir/code_predictor.onnx" --weights "$chunk/decode-adaround-weights.npz" \
      --target "$dir/code_predictor_adar.onnx"

    # 用回写后的源模型重建 15 步单图(FP32 校验必须 27/27 + 12/12)
    .venv/bin/python -m scripts.export_qwen_cp_groups \
      --source "$dir/code_predictor_adar.onnx" --work runs/qwen3-tts-0.6b/htp-grouped-custom \
      --out-dir "$dir" --bounds 0,15

### 4.4 4 位校准 + 打包转换

    exp=runs/qwen3-tts-0.6b/htp-grouped-custom
    runs/aimet-env/bin/python -m scripts.quantize_qwen_cp_step --work "$exp" \
      --model "$dir/cp_unrolled_01_15.onnx" \
      --feeds "$exp/group_01_15_holdout-feeds.npz" --calibration-feeds "$exp/group_01_15_calibration-feeds.npz" \
      --calibrate --encoding-version 1.0.0 --weight-bits 4 \
      --save-encodings "$exp/unrolled-adar2-w4.encodings" \
      --reference "$exp/group_01_15_holdout-ref.npz" --output "$exp/aimet-unrolled-adar2"

    # 可选:把 AdaRound 的冻结 scale 合并进来(只换 scale,保留 base 的 axis/长度)
    PYTHONPATH=. .venv/bin/python -m scripts.merge_qwen_cp_scales \
      --base "$exp/unrolled-adar2-w4.encodings" --scales "$chunk/decode-adaround.encodings" \
      --target "$exp/unrolled-adar2-scaled.encodings"

    docker run --rm -v "$PWD/$dir":/model:ro -v "$PWD/$exp":/out \
      -v "$PWD/runs/qairt/sdk/2.50.40.260831":/opt/qairt:ro \
      -e PYTHONPATH=/opt/qairt/lib/python -e QNN_SDK_ROOT=/opt/qairt -e QAIRT_SDK_ROOT=/opt/qairt \
      -e LD_LIBRARY_PATH=/opt/qairt/lib/aarch64-oe-linux-gcc11.2 htp-insight-qairt:2.50.40 \
      /opt/qairt-venv/bin/python /opt/qairt/bin/aarch64-oe-linux-gcc11.2/qairt-converter \
      --input_network /model/cp_unrolled_01_15.onnx --output_path /out/unrolled-adar2-pack.dlc \
      --quantization_overrides /out/unrolled-adar2-scaled.encodings --pack_4_bit_weights \
      --onnx_skip_simplification --enable_framework_trace --apply_masked_softmax uncompressed

### 4.5 真机

    .venv/bin/python -m scripts.time_qwen_cp_dlc_android --sdk runs/qairt/sdk/2.50.40.260831 \
      --dlc "$exp/unrolled-adar2-pack.dlc" --feeds "$exp/group_01_15_holdout-feeds.npz" \
      --outputs codes frame_logits final_keys final_values \
      --expect "$exp/group_01_15_holdout-ref.npz" \
      --timeout 1200 --output "$exp/unrolled-adar2-device"

### 4.6 音频与 ASR(可选,用于听感验收)

    .venv/bin/python -m scripts.sample_qwen3_tts_audio --model-dir "$dir" --text "..." --frames 36 \
      --cp-model "$dir/code_predictor_w4adar.onnx" --out runs/qwen3-tts-0.6b/audio/cp-w4adar.wav \
      --dump-codes runs/qwen3-tts-0.6b/audio/codes-w4adar.npz

whisper-tiny 转写(16 kHz 重采样后再喂):

    import numpy as np, torch, wave
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained("runs/inbox/whisper-tiny")
    model = WhisperForConditionalGeneration.from_pretrained("runs/inbox/whisper-tiny").eval()
    with wave.open("runs/qwen3-tts-0.6b/audio/cp-w4adar.wav") as h:
        x = np.frombuffer(h.readframes(h.getnframes()), "<i2").astype(np.float32) / 32768
    x16 = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / 24000)), np.arange(len(x)), x)
    feats = proc(x16.astype(np.float32), sampling_rate=16000, return_tensors="pt").input_features
    with torch.no_grad():
        ids = model.generate(feats, max_new_tokens=64)
    print(proc.batch_decode(ids, skip_special_tokens=True)[0])

### 4.7 最小 4 位探针(换设备时第一步跑这个)

    PYTHONPATH=. .venv/bin/python -m scripts.make_w4_probe_model --kind fc --target /tmp/probe_fc.onnx
    rm -rf /tmp/probe && runs/aimet-env/bin/python -m scripts.quantize_qwen_cp_step --work /tmp/probe \
      --model /tmp/probe_fc.onnx --feeds /tmp/probe_fc-feeds.npz --calibration-feeds /tmp/probe_fc-feeds.npz \
      --calibrate --encoding-version 1.0.0 --weight-bits 4 --block-pattern 'w' \
      --save-encodings /tmp/probe/w4.encodings --reference /tmp/probe/none.npz --output /tmp/probe/aimet || true
    # 再按 4.4 的 docker 命令转换(把 --input_network/--output_path 换成探针)并跑 4.5

判据:`qnn-net-run` 能 compose 并输出时间;失败信息会是 7004 / INVALID_TENSOR_PARAM。
`--kind conv1x1|conv1x2|conv3x3` 可切换算子形态,`--block-size 32 --block-pattern w` 可切块量化。

### 4.8 SeqMSE(推荐的第一步,46 秒)

SeqMSE 逐个权重扫编码候选(默认 20),最小化该层输出 MSE。它对 4 位的收益/成本比最好:
逐码 7/12、logits 0.819、>6 kHz 能量 0.083(与 FP32 相同),耗时 46 s。

    chunk=runs/qwen3-tts-0.6b/htp-single-step-chunked-custom
    runs/aimet-env/bin/python -m scripts.quantize_qwen_cp_step --work "$chunk" \
      --model runs/inbox/qwen3-tts-0.6b/cp_decode1_emb.onnx \
      --feeds "$chunk/decode-emb-inputs.npz" --calibration-feeds "$chunk/decode-emb-calibration.npz" \
      --calibrate --encoding-version 1.0.0 --weight-bits 4 --seqmse-candidates 20 \
      --save-weights "$chunk/decode-seqmse-weights.npz" \
      --save-encodings "$chunk/decode-seqmse.encodings" \
      --reference "$chunk/decode-fp32-step1.npz" --output "$chunk/aimet-seqmse"

`--save-weights` 导出图内的 initializer。Seq-MSE 在这次实验中通过量化器更新 encoding，导出的浮点 initializer 仍等于原权重。旧版音频回写脚本直接复制这些值，生成的“Seq-MSE”轨迹实际使用 FP32 权重。完整分步实验读取同一份编码，在 CPU 对照图内显式取整并用真机闭环输出生成端上音频。 [更正记录和复跑入口](qwen3-tts-cp-seqmse-sm6650.md)

组合:时间允许再叠 AdaRound(`--seqmse-candidates 20 --adaround-iterations 500 --adaround-pattern '_proj/MatMul

1. **AIMET 2.0.0 的 `int4` 会被 QAIRT 静默忽略**,必须用原生 1.0.0(`--encoding-version 1.0.0`)。
2. **AdaRound 跳过共享参数**:多步/单图里权重被多步共享,必须在单步图做再回写。
3. **不要直接 patch 多步图**:会命中错误布局;要 patch 源模型后重建,并用 FP32 逐码校验(27/27 + 12/12)。
4. **不要对已取整的 AdaRound 权重重新校准**:AIMET 会重新推导 per-channel scale,把收益抹掉;
   要叠加 AdaRound 的冻结 scale(`merge_qwen_cp_scales` 只替换 scale,保留 base 的 axis/长度)。
5. **1.0.0 -> 2.0.0 手写转换容易把 axis/`is_sym` 写错**,会让 Q/DQ 报 `Length of encoding vector did not match`;
   优先用 AIMET 原生导出。
6. **闭环 vs teacher-forcing**:闭环逐码会迅速归零,不代表音频坏;验收用 teacher-forcing 逐码 + ASR。
7. **音频长度要对齐文本**:短文本跑 60 帧会越过文本进入退化段,ASR 全是无效转写。
8. **打包 DLC 的 `sFxp_4` 权重维度仍是原始维度**(未减半),`qairt-dlc-info` 可核对。

## 6. 在 v81(SM8850)上的复现清单

按顺序执行,每步都有明确判据:

1. **能力探测**

       from qti.aisw.converters.common import backend_info
       print(backend_info.is_soc_model_supported("SM8850"))   # 期望 True

   并确认对应 skel(`libQnnHtpV81Skel.so`)里同时存在 `pack_4bit_weights` 的 Conv 与 FC 符号。
2. **最小 4 位冒烟**:单层 MatMul(1024x1024)-> AIMET 4 位每通道 -> `--pack_4_bit_weights` -> 真机。
   判据:能 compose 并跑通(这是 V73 上失败的第一步)。最小模型可直接用:

       # 生成 tiny_fc4.onnx(单层 MatMul)与输入,见本文 4.x 的脚本片段
       # 也可复用 runs/inbox/qwen3-tts-0.6b/tiny_fc4.onnx 与 tiny_fc4-feeds.npz

3. **块量化再冒烟**:同模型 `--block-size 32 --block-pattern 'w'`,判据同上。
4. **AdaRound 权重**:按 4.2 在单步图跑(500 迭代,约 11 分钟),确认模拟逐码 >=6/12。
5. **重建 15 步单图**:FP32 必须 27/27 + 12/12。
6. **4 位转换 + 真机**:按 4.4/4.5,判据 **<=130 ms 且逐码 >=96%**(对应 ~924/960)。
7. **音频验收**:按 4.6 生成 36 帧长句,ASR 应完整转写。
8. **对比基线**:W8A16 单图 186.4 ms / 1267-1440;W8 15 步分步 195 ms。

预期:v81 的 4 位 FC/Conv 若能执行,整帧应落在 ~100-110 ms 区间(本次在 V73 上“假 4 位”
实测 100.8-103.4 ms 可作速度下界参考),精度取决于 AdaRound 与块量化是否可用。

## 7. 证据索引

| 内容 | 路径 |
| --- | --- |
| AdaRound 权重与编码 | `runs/qwen3-tts-0.6b/htp-single-step-chunked-custom/decode-adaround-weights.npz`、`decode-adaround.encodings` |
| 回写后的源模型 | `runs/inbox/qwen3-tts-0.6b/code_predictor_adar.onnx/.data` |
| 重建的 15 步单图 | `runs/inbox/qwen3-tts-0.6b/cp_unrolled_01_15.onnx` |
| 4 位编码与 DLC | `runs/qwen3-tts-0.6b/htp-grouped-custom/unrolled-adar2-*.encodings`、`unrolled-adar2*.dlc` |
| 真机计时 | `runs/qwen3-tts-0.6b/htp-grouped-custom/unrolled-adar2-device/timing.json` |
| 音频样本 | `runs/qwen3-tts-0.6b/audio/cp-{fp32,w8,w4,w4adar}.wav` |
| 逐码对照 | `runs/qwen3-tts-0.6b/audio/codes-*.npz`、`teach*-codes.npz` |
| 完整实验日志 | `docs/experiments/qwen3-tts-greedy-frame.md` |

## 8. 相关脚本

| 脚本 | 用途 |
| --- | --- |
| `scripts/quantize_qwen_cp_step.py` | AIMET 量化/校准/AdaRound/AdaScale/块量化/选择性 4 位 |
| `scripts/patch_qwen_cp_weights.py` | 把取整后的权重写回源模型的副本 |
| `scripts/point_qwen_cp_data.py` | 只改 ONNX 的外置权重指向(不复制 420 MB) |
| `scripts/merge_qwen_cp_scales.py` | 按名替换 1.0.0 的 per-channel scale |
| `scripts/export_qwen_cp_groups.py` | 按步区间重建 CP 图并做 FP32 校验 |
| `scripts/time_qwen_cp_dlc_android.py` | 单 DLC 真机计时与逐码对照 |
| `scripts/ab_qwen_cp_dlc_android.py` | 同进程交替 A/B(消温升) |
| `scripts/sample_qwen3_tts_audio.py` | Talker+CP+vocoder 生成 WAV(可切 FP32/W8/W4) |
| `scripts/fetch_qwen_tts_embedding_rows.py` | 按 prompt 行取 1.2 GB 文本嵌入 |`),
logits 可降到 0.760、高频 0.068,但耗时约 850 s,逐码反而回到 6/12。


### 3.7 真机 W4 跑通但精度错:原因定位

分步 Seq-MSE 方案在 SM6650 上整帧 119.5 ms(p50 −42.3%),但逐码 153/1440、0/96 整帧全对,自由运行语音只转出 "Hello."。逐层排查结果:

| 实验 | 结果 | 含义 |
| --- | ---: | --- |
| 第 1 步(prefill)用 4 位权重 + **FP32 激活** 跑 ORT | **12/12 逐码全对** | 4 位权重本身没问题,转换/回写没错 |
| 第 1 步 + A16 激活量化(设备同款编码) | **2/12** | A16 与 4 位权重叠加后大幅劣化 |
| 第 1 步 + A16,用 4 位权重**重新校准** A16 | 2/12(0 编码不匹配) | 不是校准域问题,A16 网格本身就吃掉了余量 |
| 第 1 步 W8A16 对照 | 7/12 | A16 单独只损失 5/12,4 位叠加损失 10/12 |

设备侧证据(来自本次真机记录)一致:32 个前缀里 **19 个在第 1 个 codebook 就失配**(早于任何 KV 交接),各 codebook 的一致数 13,11,3,3,2,4,1,5,0,3,3,1,1,0,1 逐级衰减;设备 4 位与 CPU 同权重(仅权重取整)的闭环一致率 19%,与 W8 设备对 CPU FP32 的 25% 同量级——说明**设备执行是忠实的**,不是转换/打包错误。

结论:精度损失来自 **4 位权重误差 + A16 激活量化在闭环里逐帧放大**。第一步只需要翻转一个 code 就能带偏整帧,而 15 步共享同一组 4 位权重、每步误差又通过 KV/残差 embedding 回灌。

按预期收益排序的修法:

1. **第 1 步(prefill)保持 W8**:只占 15 次执行中的 1 次,却决定整帧的种子;可望把第 1 个 codebook 的失配从 19/32 压到接近 0。
2. **混精度**:把最敏感的 `down_proj`/`gate_proj` 留 8 位(我们测过:逐码 +6%、高频能量更低),每层权重 61%。
3. **A16 只在敏感张量上放宽**:重新校准无效(2/12 不变),说明不是校准域,而是 16 位逐张量网格对 4 位扰动没有余量;可考虑对个别张量用 16 位对称更细的 scale。
4. 若换 v81:优先验证块量化(group 32),它是唯一能在同样 4 位字节下显著降低权重误差的手段。


### 3.8 方案 2/3 的实测结论:A16 无余量,FFN 保 8 位也不救链路

**方案 3(A16 侧优化)基本被排除。** 在第 1 步(prefill)上把全部 A16 激活 scale 乘以 k 再回放:

| A16 scale 系数 | 逐码(12 个留出前缀) |
| --- | ---: |
| 0.5(更细、更易削顶) | 0/12 |
| **1.0(设备当前值)** | **2/12** |
| 2.0(更宽、更粗) | 0/12 |
| 4.0 | 0/12 |

当前编码已经落在最优点,两侧都变差 → 损失不是削顶,也不是网格太粗,而是 4 位权重误差本身;重新校准 A16(3.7 节)同样停在 2/12。

**方案 2(FFN 保 8 位)在闭环代理里没有收益。** 用 `scripts/reference_qwen_cp_frame.py` 在 32 个前缀上跑闭环,把 `down_proj`/`gate_proj` 的 10 个权重从 4 位换成 int8(其余仍 4 位):

| 变体 | 闭环逐码 vs FP32 | 整帧全等 |
| --- | ---: | ---: |
| 全 4 位 | 34/480 | 0/32 |
| FFN(down/gate)int8 | 20/480 | 0/32 |

两者都在噪声量级,说明链路对**早期 code 的敏感性**不是 FFN 权重单独造成的:第一个 codebook 由 prefill 的 35 个矩阵共同决定,只保 FFN 不够。注:本轮 int8 scale 由 4 位 scale 按 7/127 推导,代理精度有限,最终应以设备构建为准。

**因此下一步应优先试 3.7 节的方案 1:prefill 保持 W8,只让 step 2–15 用 SeqMSE 4 位。**


### 3.9 方案 1 实测:prefill 走 W8,第 1 个 codebook 完全恢复

用 `build_qwen_cp_seqmse_frame.py` 新增的 `--w8-steps 1`(step 1 即 prefill 保留 W8 权重与编码,step 2–15 仍 SeqMSE 4 位),在 SM6650 上跑同一套 32 前缀 × 3 重复的同进程对照:

| 指标 | 全 4 位 | **prefill W8 + 其余 4 位** | W8 基线 |
| --- | ---: | ---: | ---: |
| 整帧 p50 | 119.5 ms | **124.2 ms** | 209.8 ms |
| p50 降幅 | −42.3% | **−40.8%** | — |
| 逐码 vs W8 | 153/1440 | **450/1440** | — |
| 第 1 个 codebook | 13/32 | **96/96** | — |
| 逐 codebook | 13,11,3,3,2,4,1,5,0,... | **96,69,45,36,24,39,18,24,12,24,24,12,12,3,12** | — |
| 整帧全等 | 0/96 | 0/96 | 96/96 |

结论:

1. **prefill 的 W8 修正确实生效**——第 1 个 codebook 从 40% 恢复到 100%(96/96),整链逐码提升约 3 倍(153 → 450);
2. 代价只有 4.7 ms(119.5 → 124.2 ms),整帧仍比 W8 快 40.8%;
3. 剩余误差来自 step 2 之后:逐 codebook 仍单调衰减(69 → 45 → 36 → … → 12),即 4 位权重在后续步继续翻码并被闭环放大。

下一步自然的方向是**延长 W8 前缀**:例如 step 1–3 走 W8、其余 4 位,估计每多保一步约 +5 ms(W8 单步约 13.5 ms、4 位约 8 ms),用 `--w8-steps 1,2,3` 即可复测,观察逐码随前缀长度的收益曲线。


### 3.10 W8 前缀长度的收益曲线

用 `--w8-steps` 逐档加长 W8 前缀(其余步仍 SeqMSE 4 位),同一套 32 前缀 × 3 重复真机对照:

| W8 前缀 | 整帧 p50 | p50 降幅 | 逐码 vs W8 | 第 1 个 codebook | 逐 codebook |
| --- | ---: | ---: | ---: | ---: | --- |
| 无(全 4 位) | 119.5 ms | −42.3% | 153/1440 | 13/32 | 13,11,3,3,2,4,1,5,0,… |
| 1 步(prefill) | 124.2 ms | −40.8% | 450/1440 | 96/96 | 96,69,45,36,24,39,18,24,12,24,24,12,12,3,12 |
| **3 步** | **136.9 ms** | **−33.3%** | **555/1440** | 96/96 | 96,96,96,54,42,18,24,27,18,18,21,6,18,6,15 |
| W8 基线 | 205.2 ms | — | 1440/1440 | 96/96 | 96 ×15 |

每加一步 W8 的代价约 6 ms(prefill 那一步更贵,因为它跑 2 个 token)。收益:第 2、3 个 codebook 也回到 96/96(100%),总逐码 450 → 555。

**观察**:逐 codebook 从第 4 步开始掉(54 → 42 → 18 …),说明误差一旦进入第 4 步的输入就再也回不来。也就是说“前缀长度”是线性买精度,想靠它把逐码拉到可用水平代价会接近 W8 本身;更划算的是降低**单步**的 4 位误差(逐层混精度、SeqMSE 迭代/候选数、A16 逐张量)让每一档前缀都更值钱。


### 3.11 SeqMSE 候选数与 W8 前缀的组合

单步（decode）上扫 SeqMSE 候选数：

| 候选数 | 逐码 | logits | 耗时 |
| ---: | ---: | ---: | ---: |
| 20 | 7/12 | 0.819 | 46 s |
| **60** | **9/12** | 0.790 | 129 s |
| 150 | 8/12 | **0.744** | 304 s |

候选数越多 logits 越好（0.819 → 0.790 → 0.744），逐码在 12 个样本上波动（7/9/8）。取 150 候选做链路：

| 组合 | p50 | 逐码 vs W8 | 逐 codebook |
| --- | ---: | ---: | --- |
| 全 4 位(20 候选) | 119.5 ms | 153/1440 | 13,11,3,3,2,4,1,5,0,… |
| 全 4 位(150 候选) | 117.7 ms | **213/1440** | 42,33,21,15,6,15,3,24,12,… |
| W8 前缀 3 步(20 候选) | 136.9 ms | 555/1440 | 96,96,96,54,42,18,24,27,18,… |
| **W8 前缀 3 步 + 150 候选** | **135.8 ms** | **594/1440** | 96,96,96,57,30,27,27,33,12,30,21,18,24,6,21 |

两条杠杆可以叠加：150 候选让全 4 位从 153 提到 213（+39%），再叠 3 步 W8 前缀到 594（相对 20 候选的 555 再 +7%）。当前最好点是 **594/1440、135.8 ms（−33.7%）**，距 140 ms 预算只剩 4 ms。

逐 codebook 显示误差从第 4 步（第一个 4 位步）开始累积（57 → 30 → 27 …），所以下一步的性价比方向是**降低单步误差而不增加执行时间**：例如按步重新取整权重（每步用自己的激活域挑 scale），或把最敏感的 `down_proj` 单独留 8 位。


### 3.12 语音验收的控制实验:流式链路没问题,W8 可懂、4 位不可懂

用同一条 `sample_qwen_cp_htp` 流式链路(Talker 在 CPU,每帧 15 个 HTP 输出回灌)跑两句对照:

| 方案 | 时长 | ASR 转写 |
| --- | ---: | --- |
| 全部 15 步 W8(控制) | 3.37 s | **Hello, this is a short test of speech synthesis.**(完整) |
| 3 步 W8 + 150 候选 SeqMSE(当前最好) | 0.55 s | **Hello!**(Talker 提前 EOS) |

这条控制实验说明:

1. **流式链路本身是对的**——同一个 runner、同一套 Context、同一条 Talker/vocoder 路径,W8 能完整念对;
2. 4 位不可懂不是链路 bug,而是**链路逐码误差**(594/1440)直接破坏了语音;而且 Talker 因为收到错误 code 提前触发 EOS,只生成了 0.55 s;
3. 所以目标里的「ASR 可懂」这条验收是可靠的判据,W8 控制通过、4 位未通过。

这也解释了为什么逐码从 450 → 594 的进步在听感上没有体现:第一个 4 位步(第 4 步)就开始翻码,后面 11 步连锁,剩下的正确码不足以维持一句话。


### 3.13 语音验收的前沿:最后 3 步 4 位可以,更多就不行

用同一条流式链路逐档试“W8 前缀 + 尾部 4 位”,每档都看 ASR 与整帧 p50:

| 配置 | p50 | 逐码 vs W8 | 整帧全等 | ASR |
| --- | ---: | ---: | ---: | --- |
| 全部 W8 | 205.2 ms | 1440/1440 | 96/96 | 完整句 ✓ |
| **12 步 W8 + 末 3 步 4 位** | **191.0 ms(−6.7%)** | **1260/1440** | **9/96** | **完整句 ✓** |
| **9 步 W8 + 末 6 步 4 位** | **172.3 ms(−16.1%)** | 1092/1440 | 0/96 | **Hello, this is me!**(部分) |
| 6 步 W8 + 末 9 步 4 位 | 152 ms | — | 0/96 | **Hello?(失败)** |
| 3 步 W8 + 末 12 步 4 位 | 135.8 ms | 594/1440 | 0/96 | **Hello!(失败)** |
| 全 4 位 | 117.7 ms | 213/1440 | 0/96 | 失败 |

末 3 步 4 位时逐 codebook 是 `96 ×12, 51, 24, 33`——只有最后三个 codebook 有失配,因此 Talker 的反馈仍然稳定、语音完整;一旦 4 位步数到 9,前 6 个 codebook 也开始错,语音立刻崩。

**结论**:语音能容忍的“错误步”非常少(≤3),所以 4 位只能在尾部少量使用;在当前每步 W8 ≈13.5 ms、4 位 ≈8 ms 的成本结构下,要把整帧压到 140 ms 必须让 ~9 步走 4 位,而那已经超过语音容忍阈值。**≤140 ms 且可懂在当前 V73 + QAIRT 2.50.40 上无法同时满足**;可交付的是 **191 ms(−6.7%)且语音完整**这一档。

下一步可试的中间点:9 步 W8 + 末 6 步 4 位(约 174 ms),用来确认阈值到底在 3 还是 6。


### 3.14 语音验收不是单调的:K=3 通过、K=5 反而失败

继续测中间点,结果打乱了“前缀越长越好”的直觉:

| 末 N 步 4 位 | p50 | 逐码 | 逐 codebook | ASR |
| ---: | ---: | ---: | --- | --- |
| 3 | 191.0 ms | 1260/1440 | 96×12, 51, 24, 33 | **完整句 ✓** |
| 5 | 179.6 ms | 1104/1440 | 96×10, 33, 39, 45, 9, 18 | **Hello! ✗** |
| 6 | 172.3 ms | 1092/1440 | 96×9, 75, 30, 42, 48, 15, 18 | Hello, this is me!(部分) |
| 9 | 152 ms | — | — | Hello? ✗ |
| 12 | 135.8 ms | 594/1440 | 第 4 步起掉 | Hello! ✗ |

K=5 比 K=6 的 4 位步更少、逐码更高,但语音反而更早崩(EOS 在第一个词)。说明**闭环对“哪几个 code 翻错”比“翻错多少”更敏感**:只要某个早期 code 翻错就足以让 Talker 提前收尾,而具体翻不翻是随机的。

**因此 K=3 的完整句不能当成稳定收益**——它是在单条 prompt 上碰巧成立的;同一条 prompt、换一个 K 就失败。要把它做成可交付的能力,需要逐 prompt 的多数通过率,而这需要 4 位单步误差低一个数量级。

## 5. 已知坑(都踩过)

1. **AIMET 2.0.0 的 `int4` 会被 QAIRT 静默忽略**,必须用原生 1.0.0(`--encoding-version 1.0.0`)。
2. **AdaRound 跳过共享参数**:多步/单图里权重被多步共享,必须在单步图做再回写。
3. **不要直接 patch 多步图**:会命中错误布局;要 patch 源模型后重建,并用 FP32 逐码校验(27/27 + 12/12)。
4. **不要对已取整的 AdaRound 权重重新校准**:AIMET 会重新推导 per-channel scale,把收益抹掉;
   要叠加 AdaRound 的冻结 scale(`merge_qwen_cp_scales` 只替换 scale,保留 base 的 axis/长度)。
5. **1.0.0 -> 2.0.0 手写转换容易把 axis/`is_sym` 写错**,会让 Q/DQ 报 `Length of encoding vector did not match`;
   优先用 AIMET 原生导出。
6. **闭环 vs teacher-forcing**:闭环逐码会迅速归零,不代表音频坏;验收用 teacher-forcing 逐码 + ASR。
7. **音频长度要对齐文本**:短文本跑 60 帧会越过文本进入退化段,ASR 全是无效转写。
8. **打包 DLC 的 `sFxp_4` 权重维度仍是原始维度**(未减半),`qairt-dlc-info` 可核对。

## 6. 在 v81(SM8850)上的复现清单

按顺序执行,每步都有明确判据:

1. **能力探测**

       from qti.aisw.converters.common import backend_info
       print(backend_info.is_soc_model_supported("SM8850"))   # 期望 True

   并确认对应 skel(`libQnnHtpV81Skel.so`)里同时存在 `pack_4bit_weights` 的 Conv 与 FC 符号。
2. **最小 4 位冒烟**:单层 MatMul(1024x1024)-> AIMET 4 位每通道 -> `--pack_4_bit_weights` -> 真机。
   判据:能 compose 并跑通(这是 V73 上失败的第一步)。最小模型可直接用:

       # 生成 tiny_fc4.onnx(单层 MatMul)与输入,见本文 4.x 的脚本片段
       # 也可复用 runs/inbox/qwen3-tts-0.6b/tiny_fc4.onnx 与 tiny_fc4-feeds.npz

3. **块量化再冒烟**:同模型 `--block-size 32 --block-pattern 'w'`,判据同上。
4. **AdaRound 权重**:按 4.2 在单步图跑(500 迭代,约 11 分钟),确认模拟逐码 >=6/12。
5. **重建 15 步单图**:FP32 必须 27/27 + 12/12。
6. **4 位转换 + 真机**:按 4.4/4.5,判据 **<=130 ms 且逐码 >=96%**(对应 ~924/960)。
7. **音频验收**:按 4.6 生成 36 帧长句,ASR 应完整转写。
8. **对比基线**:W8A16 单图 186.4 ms / 1267-1440;W8 15 步分步 195 ms。

预期:v81 的 4 位 FC/Conv 若能执行,整帧应落在 ~100-110 ms 区间(本次在 V73 上“假 4 位”
实测 100.8-103.4 ms 可作速度下界参考),精度取决于 AdaRound 与块量化是否可用。

## 7. 证据索引

| 内容 | 路径 |
| --- | --- |
| AdaRound 权重与编码 | `runs/qwen3-tts-0.6b/htp-single-step-chunked-custom/decode-adaround-weights.npz`、`decode-adaround.encodings` |
| 回写后的源模型 | `runs/inbox/qwen3-tts-0.6b/code_predictor_adar.onnx/.data` |
| 重建的 15 步单图 | `runs/inbox/qwen3-tts-0.6b/cp_unrolled_01_15.onnx` |
| 4 位编码与 DLC | `runs/qwen3-tts-0.6b/htp-grouped-custom/unrolled-adar2-*.encodings`、`unrolled-adar2*.dlc` |
| 真机计时 | `runs/qwen3-tts-0.6b/htp-grouped-custom/unrolled-adar2-device/timing.json` |
| 音频样本 | `runs/qwen3-tts-0.6b/audio/cp-{fp32,w8,w4,w4adar}.wav` |
| 逐码对照 | `runs/qwen3-tts-0.6b/audio/codes-*.npz`、`teach*-codes.npz` |
| 完整实验日志 | `docs/experiments/qwen3-tts-greedy-frame.md` |

## 8. 相关脚本

| 脚本 | 用途 |
| --- | --- |
| `scripts/quantize_qwen_cp_step.py` | AIMET 量化/校准/AdaRound/AdaScale/块量化/选择性 4 位 |
| `scripts/patch_qwen_cp_weights.py` | 把取整后的权重写回源模型的副本 |
| `scripts/point_qwen_cp_data.py` | 只改 ONNX 的外置权重指向(不复制 420 MB) |
| `scripts/merge_qwen_cp_scales.py` | 按名替换 1.0.0 的 per-channel scale |
| `scripts/export_qwen_cp_groups.py` | 按步区间重建 CP 图并做 FP32 校验 |
| `scripts/time_qwen_cp_dlc_android.py` | 单 DLC 真机计时与逐码对照 |
| `scripts/ab_qwen_cp_dlc_android.py` | 同进程交替 A/B(消温升) |
| `scripts/sample_qwen3_tts_audio.py` | Talker+CP+vocoder 生成 WAV(可切 FP32/W8/W4) |
| `scripts/fetch_qwen_tts_embedding_rows.py` | 按 prompt 行取 1.2 GB 文本嵌入 |