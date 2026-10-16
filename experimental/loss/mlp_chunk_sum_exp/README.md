# MlpChunkSumExp

## 产品支持情况

| 产品 | 是否支持 |
| ---- | -------- |
| Ascend 910B (ascend910b) | √ |
| Ascend 910_93 (ascend910_93) | √ |

## 功能说明

分块 logits 的局部 sum(exp(logits - max)) 及中间结果输出。

公式：

```
submax = logits - logits_max；exp_logits = exp(submax)；local_sum_exp = sum_vocab(exp_logits)。
```

## 参数说明

### 输入

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `logits` | 输入 | 2 维，[bs, vocab] | bf16 / float |
| `logits_max` | 输入 | 1 维，[bs] | bf16 / float |

### 输出

| 参数名 | 输入/输出 | 描述 | 数据类型 |
| ------ | --------- | ---- | -------- |
| `local_sum_exp` | 输出 | 1 维，[bs] | bf16 / float |
| `logits_submax` | 输出 | 2 维，[bs, vocab] | bf16 / float |
| `exp_logits` | 输出 | 2 维，[bs, vocab] | bf16 / float |

### 属性

| 参数名 | 类型 | 说明 | 默认值 |
| ------ | ---- | ---- | ------ |
| `bs` | int | batch * seq_len | - |
| `vocab_size` | int | 完整词表大小 | - |
| `split_num` | int | chunk 数量（vocab_size 须整除） | - |

## 约束说明

- 仅支持 910B / 910_93（arch22）
- vocab_size 必须能被 chunk_num 整除

## 算子实现说明

纯 AIV 向量算子：按 bs 切核，逐 chunk 搬入 logits、算 submax/exp 并累加；tilingKey 编码 dtype（bf16/fp32）。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_chunk_sum_exp.cpp](./examples/test_aclnn_mlp_chunk_sum_exp.cpp)

- op_host infershape/dtype UT：`mlp_chunk_sum_exp/tests/ut/op_host/test_mlp_chunk_sum_exp_infershape.cpp`
- 编译与部署命令（cwd 为仓根目录）：

```bash
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_chunk_sum_exp
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_chunk_sum_exp
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_chunk_sum_exp
```

## 贡献说明

本算子由内部算子仓 `mt_ops_all/training/mlp_chunk_output_layer` 迁移而来，kernel 计算逻辑保持不变，仅做结构适配。详见同目录 `MIGRATION_REPORT.md`。
