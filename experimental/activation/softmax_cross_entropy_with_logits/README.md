# SoftmaxCrossEntropyWithLogits

## 功能说明

SoftmaxCrossEntropyWithLogits 算子用于根据模型输出 logits 和 labels 计算交叉熵损失 `loss`，并输出 logits 的反向梯度 `backprop`。该实现基于 Ascend C AICore Kernel，目标是与昇腾内置 TBE 实现功能、精度和性能对齐。

计算逻辑采用 LogSumExp 稳定路径：

```text
softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
loss = -sum_i labels_i * log(softmax(x_i))
backprop = softmax(x_i) - labels_i
```

## 支持范围

| 项目 | 支持情况 |
| --- | --- |
| SoC | Ascend 910B |
| 数据类型 | `float32`、`float16`、`bfloat16` |
| 数据格式 | ND |
| 输入 shape | `features` 和 `labels` 同 shape，至少 2 维，最后一维为类别数 |
| 输出 shape | `loss` 为输入去掉最后一维，`backprop` 与输入同 shape |
| 广播 | 暂不支持 |
| int64 / double | 暂不支持 |

## 目录结构

```text
softmax_cross_entropy_with_logits/
├── docs/
│   ├── SoftmaxCrossEntropyWithLogits测试用例设计.md
│   └── SoftmaxCrossEntropyWithLogits算子自验证报告.xlsx
├── examples/
│   ├── test_aclnn_softmax_cross_entropy_with_logits_large.cpp
│   ├── test_aclnn_softmax_cross_entropy_with_logits_fp16_large.cpp
│   └── test_aclnn_softmax_cross_entropy_with_logits_bf16_large.cpp
├── op_graph/
├── op_host/
├── op_kernel/
└── tests/
```

## 编译与安装

在云 Lab 的 `ops-nn` 仓库根目录执行：

```bash
cd /mnt/workspace/gitCode/cann/ops-nn

bash build.sh \
  --pkg \
  --soc=ascend910b \
  --vendor_name=custom_nn \
  --ops=softmax_cross_entropy_with_logits \
  --experimental

./build_out/cann-ops-nn-custom-linux.aarch64.run
```

安装后配置运行环境：

```bash
source ${ASCEND_HOME_PATH}/bin/setenv.bash
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_nn:${ASCEND_CUSTOM_OPP_PATH}
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH}
```

## ACLNN 示例运行

```bash
cd /mnt/workspace/gitCode/cann/ops-nn

bash build.sh \
  --experimental \
  --run_example softmax_cross_entropy_with_logits eager cust \
  --vendor_name=custom_nn \
  --soc=ascend910b
```

当前提供三组 ACLNN large 示例，覆盖 `float32`、`float16`、`bfloat16`，shape 均为 `[40, 1000]`。

## 测试结论

自验证覆盖 `float32`、`float16`、`bfloat16` 三类输入，包含小 shape、典型大类别 shape 以及 4D 泛化 shape。精度测试均通过，性能按“Ascend C 耗时不超过 TBE 耗时 / 0.95”判定，已测 2D 场景均达标。

| shape | dtype | 精度 | TBE 耗时(us) | Ascend C 耗时(us) | 耗时比(AscendC/TBE) | 结论 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `[40,1000]` | float32 | 通过 | 5.84 | 5.88 | 100.68% | 达标 |
| `[1,2]` | float32 | 通过 | 2.86 | 2.94 | 102.80% | 达标 |
| `[8,4096]` | float32 | 通过 | 3.86 | 3.86 | 100.00% | 达标 |
| `[40,1000]` | float16 | 通过 | 8.32 | 8.32 | 100.00% | 达标 |
| `[1,2]` | float16 | 通过 | 2.74 | 2.52 | 91.97% | 达标 |
| `[8,4096]` | float16 | 通过 | 4.14 | 4.14 | 100.00% | 达标 |
| `[40,1000]` | bfloat16 | 通过 | 12.46 | 12.10 | 97.11% | 达标 |
| `[1,2]` | bfloat16 | 通过 | 3.04 | 3.12 | 102.63% | 达标 |
| `[8,4096]` | bfloat16 | 通过 | 3.98 | 4.00 | 100.50% | 达标 |
| `[2,4,8,128]` | float32 | 通过 | - | - | - | 泛化精度通过 |

## 交付件

- [自行设计测试用例文档](docs/SoftmaxCrossEntropyWithLogits测试用例设计.md)
- [测试自验证报告](docs/SoftmaxCrossEntropyWithLogits算子自验证报告.xlsx)
