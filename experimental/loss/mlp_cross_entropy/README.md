# MlpCrossEntropy

## 产品支持情况

| 产品 | 是否支持 |
| ---- | -------- |
| Ascend 910B (ascend910b) | √ |
| Ascend 910_93 (ascend910_93) | √ |

## 功能说明

分块 logits 的交叉熵损失与梯度。

公式：

```
loss = -log(softmax(logits)[target])；grad = softmax(logits) - onehot(target)。
```

## 参数说明

### 输入

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `logits` | 输入 | 3 维，[chunk, bs, vocab_split] | bf16 / float |
| `target` | 输入 | 1 维，[bs] | int32 |

### 输出

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `loss` | 输出 | 1 维，[bs] | bf16 / float |
| `grad` | 输出 | 3 维，[chunk, bs, vocab_split] | bf16 / float |

### 属性

| 参数名 | 类型 | 说明 | 默认值 |
| ------ | ---- | ---- | ------ |
| `split_num` | int | chunk 数量 | - |
| `bs` | int | batch * seq_len | - |
| `vocab_split_size` | int | 每 chunk 词表大小 | - |
| `use_online_softmax` | bool | 是否使用 online softmax | false |

## 约束说明

- 仅支持 910B / 910_93（arch22）
- target 固定 int32
- logits/grad 支持 bf16、fp32（含 fp32 输入 bf16 梯度输出组合）

## 算子实现说明

纯 AIV 向量算子：3-pass 或 online softmax，逐 bs 计算 loss 与 grad；tilingKey 编码 dtype 与 online 模式。（本次不提供 ICPU kernel UT）

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_cross_entropy.cpp](./examples/test_aclnn_mlp_cross_entropy.cpp)

- op_host infershape/dtype UT：`mlp_cross_entropy/tests/ut/op_host/test_mlp_cross_entropy_infershape.cpp`
- 编译与部署命令（cwd 为仓根目录）：

```bash
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_cross_entropy
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_cross_entropy
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_cross_entropy
```

## 贡献说明

本算子由内部算子仓 `mt_ops_all/training/mlp_chunk_output_layer` 迁移而来，kernel 计算逻辑保持不变，仅做结构适配。详见同目录 `MIGRATION_REPORT.md`。
