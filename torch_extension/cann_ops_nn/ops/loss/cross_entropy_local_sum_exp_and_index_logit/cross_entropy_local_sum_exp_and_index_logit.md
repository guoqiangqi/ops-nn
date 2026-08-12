# cann_ops_nn.cross_entropy_local_sum_exp_and_index_logit

## 产品支持情况

- <term>Ascend 950DT</term>：支持
- <term>Ascend 950PR</term>：支持
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
- <term>Atlas 推理系列产品</term>：不支持
- <term>Atlas 训练系列产品</term>：不支持

## 功能说明

- 接口功能：

  面向 vocab-parallel CrossEntropy 场景，融合本地 vocab shard 的 exp 计算、reduce sum、以及 target 对应 logit 的 gather 操作。用于大模型训练中 all_reduce(MAX) 之后、all_reduce(SUM) 之前的本地计算段。底层封装 `aclnnCrossEntropySumExpAndIndexLogit`。

- 计算逻辑：
  1. 计算 `target_mask` 和 `target_offset`：判断 target 是否在当前 rank 的 vocab 范围 `[vocab_start_index, vocab_end_index)` 内
  2. 计算 `predicted_logits`：从 `vocab_parallel_logits` 中按 target 索引取出对应 logit，减去 `global_logits_max`；若 target 不在当前 rank，则置 0
  3. 计算 `exp_logits`：`exp(vocab_parallel_logits - global_logits_max)`
  4. 计算 `sum_exp_logits`：对 `exp_logits` 沿最后一维（vocab 维度）求和

## 函数原型

```python
torch.ops.cann_ops_nn.cross_entropy_local_sum_exp_and_index_logit(
    vocab_parallel_logits,
    target,
    global_logits_max,
    vocab_start_index,
    vocab_end_index,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `vocab_parallel_logits` | Tensor | 必选 | 当前 TP rank 本地 vocab shard 的 logits。 | `torch.float32`、`torch.bfloat16` | 2 维 `[N, V_local]` 或 3 维 `[S, B, V_local]` |
| `target` | Tensor | 必选 | 全局 vocab 索引。 | `torch.int32` | 与 `vocab_parallel_logits.shape[:-1]` 一致 |
| `global_logits_max` | Tensor | 必选 | all_reduce(MAX) 后的全局最大 logit。 | 与 `vocab_parallel_logits` 一致 | 与 `target` 一致 |
| `vocab_start_index` | int | 必选 | 当前 rank vocab 起始索引（包含）。 | - | - |
| `vocab_end_index` | int | 必选 | 当前 rank vocab 结束索引（不包含）。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `predicted_logits` | Tensor | target 对应的 logit 减去 global_max，target 不在当前 rank 时对应位置为 0。 | `torch.float32` | 与 `target` 一致 |
| `sum_exp_logits` | Tensor | 本地 `exp(logits - global_max)` 沿最后一维求和。 | `torch.float32` | 与 `target` 一致 |
| `exp_logits` | Tensor | `exp(vocab_parallel_logits - global_logits_max)`。 | `torch.float32` | 与 `vocab_parallel_logits` 一致 |
| `target_offset` | Tensor | `target - vocab_start_index`，target 不在当前 rank 时对应位置为 0。 | `torch.int32` | 与 `target` 一致 |
| `target_mask` | Tensor | 标识 target 是否不在当前 rank（1 表示不在，0 表示在）。 | `torch.int32` | 与 `target` 一致 |

## 约束说明

- 该接口支持单算子模式和 TorchAir 图模式调用。
- `vocab_parallel_logits` 和 `global_logits_max` 的数据类型必须一致（均为 `float32` 或均为 `bfloat16`）。
- `target` 必须为 `int32` 类型，值域为非负整数（全局 vocab 索引）。
- `vocab_parallel_logits.shape[:-1]` 必须与 `target.shape` 完全一致，`global_logits_max.shape` 必须与 `target.shape` 完全一致。
- `vocab_end_index - vocab_start_index` 必须等于 `vocab_parallel_logits.size(-1)`，且满足 `vocab_end_index > vocab_start_index`。
- `bfloat16` 输入时，`V_local` 必须为 16 的倍数（UB 32 字节对齐）；`float32` 输入时，`V_local` 必须为 8 的倍数。
- 所有浮点输出固定为 `float32`，所有整型输出固定为 `int32`。
- 中间计算强制使用 `float32` 精度（`bfloat16` 输入自动升精度）。
- 非连续输入 Tensor 由框架自动转为连续 ND 布局。

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  # 假设 4 个 TP rank，当前为 rank 1，vocab 总大小 8192，每个 rank 分配 2048
  N = 128
  V_local = 2048
  vocab_start = 2048  # rank 1 的 vocab 起始索引
  vocab_end = 4096    # rank 1 的 vocab 结束索引

  vocab_parallel_logits = torch.randn(N, V_local, dtype=torch.float32).npu()
  target = torch.randint(0, 8192, (N,), dtype=torch.int32).npu()
  global_logits_max = torch.randn(N, dtype=torch.float32).npu()

  predicted_logits, sum_exp_logits, exp_logits, target_offset, target_mask = \
      torch.ops.cann_ops_nn.cross_entropy_local_sum_exp_and_index_logit(
          vocab_parallel_logits, target, global_logits_max,
          vocab_start, vocab_end)

  print(predicted_logits.shape)  # [N]
  print(sum_exp_logits.shape)    # [N]
  print(exp_logits.shape)        # [N, V_local]
  print(target_offset.shape)     # [N]
  print(target_mask.shape)       # [N]
  ```

- 图模式（torchair）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, vocab_parallel_logits, target, global_logits_max):
          return torch.ops.cann_ops_nn.cross_entropy_local_sum_exp_and_index_logit(
              vocab_parallel_logits, target, global_logits_max,
              vocab_start_index, vocab_end_index)

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  ```
