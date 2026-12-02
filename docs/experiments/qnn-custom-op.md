# Android HTP 自定义算子

HTP Insight 的 CLI 可以用 QAIRT OpDef XML 生成源码骨架、调用 SDK Makefile 编译定制 kernel，并在 Android 设备上把 Detailed 或 Optrace 采集导入 Core。一个配置可以声明多个算子，通过重复 `--config` 也可以生成多个 package。Kernel 的行为、量化语义和资源选择由实现定义。

## 生成与构建

在能运行 QAIRT Python 模块的 Linux 环境中执行。本机 Apple Silicon 实测用 Linux arm64 容器执行生成器和转换器，用 Linux x86_64 容器执行 Hexagon 编译器。需要 QAIRT SDK 的 `include`、`lib/python` 和 `share/QNN/OpPackageGenerator`，以及目标 Hexagon Tools 和 Android NDK。构建使用 GNU Make 4。目标和工具链版本按 SDK 生成的 Makefile 配置，必要时用 `--define NAME=VALUE` 显式覆盖。

```sh
python -m scripts.qnn_op_package generate \
  --sdk "$QAIRT_SDK_ROOT" \
  --config examples/qnn_custom_op/insight-relu.xml \
  --output runs/custom-op/generated

package=runs/custom-op/generated/InsightReluPackage
cp examples/qnn_custom_op/InsightRelu.cpp "$package/src/ops/"
python -m scripts.qnn_op_package build \
  --sdk "$QAIRT_SDK_ROOT" --package "$package" \
  --target htp_aarch64 --target htp_v73
```

示例的 C++ 文件实现输入输出量化编码相同的四维 U8 ReLU。QAIRT 2.50.40 生成的 QHPI op 骨架与同版本公开头文件的部分类型和枚举不匹配。示例替换该实现文件并保留生成的 package interface。需要自定义转换期 shape inference 时，可加 `--converter` 生成对应骨架。

## 转换、校验与采集

```sh
.venv/bin/python -m examples.qnn_custom_op.prepare_inputs runs/custom-op/input
qairt-converter -i runs/custom-op/input/custom.onnx -o runs/custom-op/custom.dlc \
  --op_package_config examples/qnn_custom_op/insight-relu.xml \
  --preserve_io_datatype --enable_framework_trace
qairt-converter -i runs/custom-op/input/builtin.onnx -o runs/custom-op/builtin.dlc \
  --preserve_io_datatype --enable_framework_trace
qairt-dlc-info -i runs/custom-op/custom.dlc --dump_framework_trace \
  --save runs/custom-op/custom-framework.csv
```

在 `HTP_INSIGHT_DATA` 对应的 Inbox 登记源 ONNX，并将返回的 artifact ID 传给采集命令。实测的在线 DLC 路径同时加载 Android host prepare 版和 Hexagon 执行版。两个库可以使用相同的文件名。`CPU` 是 host prepare 的 package 注册目标，执行后端由 runner 固定为 QNN HTP。

```sh
.venv/bin/python -m scripts.run_android_qnn \
  --sdk "$QAIRT_SDK_ROOT" --htp-arch v73 \
  --model-id "$MODEL_ID" --model runs/custom-op/custom.dlc \
  --input input=runs/custom-op/input/input.raw --native-io \
  --op-package "$package/build/aarch64-android/libQnnInsightReluPackage.so:InsightReluPackageInterfaceProvider:CPU" \
  --op-package "$package/build/hexagon-v73/libQnnInsightReluPackage.so:InsightReluPackageInterfaceProvider:HTP" \
  --mode detailed --runs 110 --warmup 10
```

用返回的 `capture` 目录下 `Result_0/output_native.raw` 与 `expected.raw` 逐字节比较。原生 ReLU 对照使用同样的采样协议和输入，传入原生 ONNX ID、原生 DLC。

要追踪单算子的 DSP cycles，用目标设备上的 `qnn-context-binary-generator` 从同份 DLC 准备 Context。按相同方式注册两份库，其中 Android host 库由 `LD_LIBRARY_PATH` 找到，Hexagon 库由 `ADSP_LIBRARY_PATH` 找到。生成器以 `--profiling_level detailed --profiling_option optrace` 运行，Context 在 `--output_dir` 下，schematic 默认位于生成器的工作目录。采集再传入 `--mode optrace --model custom.bin --schematic custom_schematic.bin --trace-dlc custom.dlc --framework-csv custom-framework.csv`，本次成功用 HTP package 单独加载 Context。原始 Profile、HTP Graph、QHAS 附件和两种库的 SHA-256 由 Core 记录。 [Qualcomm Optrace 参数](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html)

## SM6650 真机验收

2026-12-02 在 Android SM6650 / Hexagon V73 上使用 QAIRT 2.50.40、Hexagon SDK 6.5.0 / Tools 19.0.07 和 Android NDK 28.2。两种 ReLU 的输入和输出均使用 U8、scale 0.125、zero-point 128。分别覆盖 256 个 U8 码值，两侧 **256/256** 逐码与参考一致。

| 证据 | 原生 ReLU | 自定义 QHPI ReLU |
| --- | ---: | ---: |
| Detailed NetRun p50，µs | 1941.5 | 1899.5 |
| Detailed NetRun p95，µs | 2289.65 | 2403.35 |
| Optrace 单次 HVX 操作，DSP cycles | 9574 | 45890 |
| 复采的单次 HVX 操作，DSP cycles | 12259 | 46792 |

Detailed 使用每版独立进程采集 110 次，丢弃首 10 次。NetRun 图执行口径包含工具与提交开销。Optrace 两轮分别以 1 次和 11 次执行启动，各导出一条可归因的 ReLU 操作实例。这些快照用于定位算子，端到端小幅变化需要进一步配对复测才能解释。首次验收使用逐元素标量实现，在两次 Optrace 中的成本均高于原生 kernel。

- 原生 Detailed `profile-5c9c201c22f964625165f687`，自定义 Detailed `profile-1786391289c669bd3cc10727`。
- 原生 Optrace `profile-681a6f4413c0e38fb4dd2f3b`，自定义 Optrace `profile-8598752c1aa23d8febb88b87`。自定义事件 `profile-8598752c1aa23d8febb88b87-e18` 的 HTP 类型为 `InsightReluPackage::InsightRelu`，QNN 名称为 `relu`，资源轨为 HVX。
- 本地回执在 [runs/custom-op](../../runs/custom-op/)，Profile 工作区在 [runs/custom-op/workspace](../../runs/custom-op/workspace/)。

## 创建算子优化对照

`scripts.benchmark_qnn_op` 在相同输入、设备、SDK 和性能模式下，轮换运行原生或自定义候选。每次启动单独的进程并采集一次 Optrace。每个输出都用 native raw 参考逐字节核对，指定的 HTP 操作需要恰好匹配一条有效事件并具有 ONNX 归因。报告包含各轮 DSP cycles、资源轨、相对第一个候选的配对中位数，以及回到 Core Profile/Event 的 ID 和原始采集回执路径。

先分别为各候选准备 Context 和对应 schematic。脚本接受以下结构，文件路径相对于实验 JSON，也可以使用绝对路径。

```json
{
  "inputs": {"input": "input.raw"},
  "expected_outputs": {"output_native.raw": "expected.raw"},
  "variants": [
    {
      "name": "native",
      "model_id": "model-<原生 ONNX 的 ID>",
      "context": "native/context.bin",
      "schematic": "native/builtin_schematic.bin",
      "dlc": "builtin.dlc",
      "framework_csv": "builtin-framework.csv",
      "htp_op": "q::ReluMinMax"
    },
    {
      "name": "hvx",
      "model_id": "model-<自定义 ONNX 的 ID>",
      "context": "hvx/context.bin",
      "schematic": "hvx/custom_schematic.bin",
      "dlc": "custom.dlc",
      "framework_csv": "custom-framework.csv",
      "htp_op": "InsightReluPackage::InsightRelu",
      "op_packages": [
        {
          "library": "hvx/libQnnInsightReluPackage.so",
          "provider": "InsightReluPackageInterfaceProvider"
        }
      ]
    }
  ]
}
```

```sh
.venv/bin/python -m scripts.benchmark_qnn_op runs/custom-op/benchmark.json \
  --output runs/custom-op/benchmark-report.json --htp-arch v73 \
  --sdk "$QAIRT_SDK_ROOT" --rounds 6 --perf-profile burst
```

示例源文件在 Hexagon 上默认启用 HVX，可用 `-DINSIGHT_RELU_SCALAR` 编译标量参照。单独保留两份 package 和各自的 Context 构建产物。对于生成的 V73 Makefile，可以用 `--define "HEXAGON_CXX_V73=$HEXAGON_CLANG -DINSIGHT_RELU_SCALAR" --rebuild` 重建标量版。输入生成器的 `--elements` 可调整张量大小，值按顺序循环覆盖 U8 编码范围。

## HVX 向量化实测

SM6650 / V73，QAIRT 2.50.40，Hexagon clang 19.0.07，`burst`。原生 ReLU、初始自定义标量 kernel、显式 HVX kernel 各采六轮，轮换进程启动顺序。每个尺寸、每轮、每版都逐字节匹配同一份 U8 参考。下表为指定 Optrace 操作的 DSP cycles 中位数。

| U8 元素数 | 原生 `q::ReluMinMax` | 自定义标量 | 自定义 HVX | HVX 相对标量 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 10,020.5 | 46,824.5 | 32,655 | −30.3% |
| 257 | 11,419 | 45,028 | 30,611 | −32.0% |
| 16,384 | 10,315.5 | 810,142.5 | 40,889.5 | −95.0% |

标量和向量候选保持相同 QHPI 接口和张量签名。两者都出现在 HVX 轨。用 `hexagon-llvm-objdump -d` 检查 `execute`，标量版每次迭代执行 `memub`、比较/选择、`memb`。向量版每次处理 128 个 U8 元素，生成 `vmemu`、`vmax` 和 `vmemu` 写回，剩余元素由标量循环处理。257 元素覆盖了非整向量长度。使用定长拷贝保留字节对齐支持，编译器生成的 `vmemu` 允许非对齐指针。 [Hexagon V73 HVX 手册](https://docs.qualcomm.com/doc/80-N2040-54/80-N2040-54_REV_AB_Qualcomm_Hexagon_V73_HVX_Programmers_Reference_Manual.pdf#page=108)

16,384 元素时，标量版的周期随每元素工作量显著增加。显式向量化压低了这部分成本，保留下来的周期差距需要独立验证。原生 HTP 实现的内部指令、缓存和调度成本在现有证据中无法拆分。每次 Optrace 来自一个独立进程中的一次推理，这组周期用于单算子对照，模型端到端延迟需在目标模型中重新采样。

另做六轮 256 元素配对探针，用编译时常量固定元素数和 zero-point。该探针在执行阶段只保留两次 raw 指针读取，编译器将两条向量迭代完全展开。通用向量版中位数为 34,745.5 cycles，固定配置为 16,883 cycles，逐字节校验全部通过。这项对照合并测量了元数据访问、校验和循环专门化的效果。固定配置仅保存在本地实验目录，仓库的向量实现继续从 QHPI 读取实际形状和量化编码。 [固定配置报告](../../runs/custom-op/optimization/256/fixed-report.json)

本地结果包含 [256 元素](../../runs/custom-op/optimization/256/report.json)、[257 元素](../../runs/custom-op/optimization/257/report.json) 和 [16,384 元素](../../runs/custom-op/optimization/16384/report.json) 的报告，以及 [标量反汇编](../../runs/custom-op/toolchain/scalar.asm) 和 [HVX 反汇编](../../runs/custom-op/optimization/hvx.asm)。
