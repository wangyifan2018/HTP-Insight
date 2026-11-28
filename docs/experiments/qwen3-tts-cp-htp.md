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
