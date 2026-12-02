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

Detailed 使用每版独立进程采集 110 次，丢弃首 10 次。NetRun 图执行口径包含工具与提交开销。Optrace 两轮分别以 1 次和 11 次执行启动，各导出一条可归因的 ReLU 操作实例。这些快照用于定位算子，端到端小幅变化需要进一步配对复测才能解释。自定义 kernel 当前采用基本逐元素循环，在两次 Optrace 中的成本均高于原生 kernel。

- 原生 Detailed `profile-5c9c201c22f964625165f687`，自定义 Detailed `profile-1786391289c669bd3cc10727`。
- 原生 Optrace `profile-681a6f4413c0e38fb4dd2f3b`，自定义 Optrace `profile-8598752c1aa23d8febb88b87`。自定义事件 `profile-8598752c1aa23d8febb88b87-e18` 的 HTP 类型为 `InsightReluPackage::InsightRelu`，QNN 名称为 `relu`，资源轨为 HVX。
- 本地回执在 [runs/custom-op](../../runs/custom-op/)，Profile 工作区在 [runs/custom-op/workspace](../../runs/custom-op/workspace/)。
