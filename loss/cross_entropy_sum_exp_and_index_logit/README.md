# CrossEntropySumExpAndIndexLogit

| 产品 | 是否支持 |
|:----------------------------|:-----------:|
|<term>Ascend 950PR/Ascend 950DT</term>|      √     |
|<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>|    ×     |
|<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>|    ×     |
|<term>Atlas 200I/500 A2 推理产品</term>|      ×     |
|<term>Atlas 推理系列产品</term>|      ×     |
|<term>Atlas 训练系列产品</term>|      ×     |

## 功能说明

- 算子功能：面向 vocab 并行（Tensor Parallel）场景的 CrossEntropy 本地计算融合算子。融合 `all_reduce(MAX)` 之后、`predicted_logits`/`sum_exp_logits` 的 `all_reduce(SUM)` 之前的本地子图：一次性完成当前 rank 上目标 logit 的 gather、`exp(logits - global_max)`、沿 vocab 维求和，以及 vocab 越界 mask/offset 的生成，降低小算子 launch、GM 读写和中间 tensor materialization 开销。

- 计算公式：
  设当前 rank 本地 vocab shard 为 `vocab_parallel_logits`，全局最大 logit 为 `global_logits_max`，vocab 分片范围为 `[vocab_start_index, vocab_end_index)`。对每个 token `i`：

  $$
  target\_mask[i] = \begin{cases} 1, & target[i] < vocab\_start\_index \text{ 或 } target[i] \geq vocab\_end\_index \\ 0, & \text{otherwise} \end{cases}
  $$

  $$
  target\_offset[i] = \begin{cases} 0, & target\_mask[i] = 1 \\ target[i] - vocab\_start\_index, & target\_mask[i] = 0 \end{cases}
  $$

  $$
  predicted\_logits[i] = \begin{cases} 0, & target\_mask[i] = 1 \\ vocab\_parallel\_logits[i, target\_offset[i]] - global\_logits\_max[i], & target\_mask[i] = 0 \end{cases}
  $$

  $$
  exp\_logits[i, j] = \exp\big(vocab\_parallel\_logits[i, j] - global\_logits\_max[i]\big)
  $$

  $$
  sum\_exp\_logits[i] = \sum_{j=0}^{V\_local-1} exp\_logits[i, j]
  $$

## 函数原型

```
torch.ops.custom.npu_cross_entropy_sum_exp_and_index_logit(vocab_parallel_logits, target, global_logits_max, vocab_start_index, vocab_end_index) -> (Tensor, Tensor, Tensor, Tensor, Tensor)
```

## 参数说明

>**说明：**<br>
>
>- 各参数维度含义：N（`prod(target.shape)`）表示展平后的 token 总数、V_local 表示当前 rank 本地 vocab 分片长度。二维输入 shape 为 `[N, V_local]`，三维输入 shape 为 `[S, B, V_local]`（此时 `N = S * B`）。

-   **vocab_parallel_logits**（`Tensor`）：必选参数，当前 TP rank 本地 vocab shard logits。支持非连续的 Tensor，数据格式支持 $ND$，数据类型支持 `float32`、`bfloat16`。shape 支持二维 `[N, V_local]` 或三维 `[S, B, V_local]`，`shape[:-1]` 需与 `target.shape` 一致。

-   **target**（`Tensor`）：必选参数，全局 vocab 索引。支持非连续的 Tensor，数据格式支持 $ND$，数据类型支持 `int32`。shape 需与 `vocab_parallel_logits.shape[:-1]` 一致，取值为非负整数。

-   **global_logits_max**（`Tensor`）：必选参数，`all_reduce(MAX)` 后的全局最大 logit。支持非连续的 Tensor，数据格式支持 $ND$，数据类型支持 `float32`、`bfloat16`（需与 `vocab_parallel_logits` 一致）。shape 需与 `target` 相同。

-   **vocab_start_index**（`int`）：必选参数，当前 rank vocab 分片起始索引（全局）。

-   **vocab_end_index**（`int`）：必选参数，当前 rank vocab 分片结束索引（全局），需满足 `vocab_end_index > vocab_start_index` 且 `vocab_end_index - vocab_start_index == V_local`。

## 返回值说明

按位置顺序返回 5 个 Tensor：`(predicted_logits, sum_exp_logits, exp_logits, target_offset, target_mask)`。

-   **predicted_logits**（`Tensor`）：target 对应的 logit 减去 global_max 的结果，对应公式中的 $predicted\_logits$。数据类型为 `float32`，数据格式为 $ND$，shape 与 `target` 相同；target 不在当前 rank 分片内时对应位置为 0。

-   **sum_exp_logits**（`Tensor`）：本地 `exp(logits - global_max)` 沿最后一维求和的结果，对应公式中的 $sum\_exp\_logits$。数据类型为 `float32`，数据格式为 $ND$，shape 与 `target` 相同。

-   **exp_logits**（`Tensor`）：`exp(logits - global_max)`，对应公式中的 $exp\_logits$。数据类型为 `float32`，数据格式为 $ND$，shape 与 `vocab_parallel_logits` 相同。

-   **target_offset**（`Tensor`）：`target - vocab_start_index`，对应公式中的 $target\_offset$。数据类型为 `int32`，数据格式为 $ND$，shape 与 `target` 相同；target 不在当前 rank 分片内时置 0。

-   **target_mask**（`Tensor`）：vocab 越界掩码，1 表示 target 不在当前 rank 分片内、0 表示在内，对应公式中的 $target\_mask$。数据类型为 `int32`，数据格式为 $ND$，shape 与 `target` 相同。

## 约束说明

-   该接口支持图模式。
-   `vocab_parallel_logits` 与 `global_logits_max` 的数据类型必须一致（同为 `float32` 或同为 `bfloat16`）。
-   浮点输出（predicted_logits/sum_exp_logits/exp_logits）固定为 `float32`，整型输出（target_offset/target_mask）固定为 `int32`。
-   所有输出 Tensor 需在调用前预先分配内存。
-   `vocab_parallel_logits` 仅支持二维 `[N, V_local]` 或三维 `[S, B, V_local]`，且 `shape[:-1]` 与 `target.shape`、`global_logits_max.shape` 完全一致。
-   `vocab_end_index - vocab_start_index` 必须等于 `vocab_parallel_logits.size(-1)`（即 V_local）。
-   V_local 对齐约束：`bfloat16` 输入时 V_local 需为 16 的倍数，`float32` 输入时 V_local 需为 8 的倍数（保证 UB 32 字节对齐）。
-  算子不涉及空tensor输入。

### 确定性计算

- 算子支持确定性实现：`sum_exp_logits` 沿 V_local 维的累加在单核内完成（无跨核规约、无 AtomicAdd），累加顺序固定，相同输入多次调用结果一致。

### 规格约束

| 规格项 | 规格 | 规格说明 |
|:--- |:--- |:--- |
| N | 1~32K | `prod(target.shape)`，即展平后 token 总数。|
| V_local | 16~200K | 当前 rank 本地 vocab 分片长度；bfloat16 需为 16 的倍数、float32 需为 8 的倍数。|

### 典型值

| 规格项 | 典型值 |
|:--- |:--- |
| N | 1024/2048/4096 |
| V_local | 37888（推荐）|
