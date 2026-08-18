# CrossEntropySumExpAndIndexLogit

## 产品支持情况

| 产品 | 是否支持 |
|:----------------------------|:-----------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：面向 vocab 并行（Tensor Parallel）场景的 CrossEntropy 本地计算融合算子。对按 vocab 维切分后的 TP rank 本地 logits，在 `all_reduce(MAX)` 之后、`predicted_logits` / `sum_exp_logits` 的 `all_reduce(SUM)` 之前，一次性完成 logits 平移（减全局最大值）、target 越界 mask 判定、本地 target offset 计算、target 对应 logit 的 gather，以及 `exp` 与沿 vocab 维的本地求和，降低小算子 launch、GM 读写和中间 tensor materialization 开销。面向超大词表大模型训练场景。

- 计算公式：设当前 rank 本地 vocab shard 为 `vocab_parallel_logits`，全局最大 logit 为 `global_logits_max`，vocab 分片范围为 `[vocab_start_index, vocab_end_index)`。对每个 token `i`、每个本地 vocab 位置 `j`：

  **1. target mask：**

  $$
  target\_mask[i] = \begin{cases} 1, & target[i] < vocab\_start\_index \text{ 或 } target[i] \geq vocab\_end\_index \\ 0, & \text{otherwise} \end{cases}
  $$

  **2. 本地 target offset：**

  $$
  target\_offset[i] = \begin{cases} 0, & target\_mask[i] = 1 \\ target[i] - vocab\_start\_index, & target\_mask[i] = 0 \end{cases}
  $$

  **3. predicted logit gather（logits 平移）：**

  $$
  predicted\_logits[i] = \begin{cases} 0, & target\_mask[i] = 1 \\ vocab\_parallel\_logits[i, target\_offset[i]] - global\_logits\_max[i], & target\_mask[i] = 0 \end{cases}
  $$

  **4. 指数计算：**

  $$
  exp\_logits[i, j] = \exp\big(vocab\_parallel\_logits[i, j] - global\_logits\_max[i]\big)
  $$

  **5. 本地求和：**

  $$
  sum\_exp\_logits[i] = \sum_{j=0}^{V\_local-1} exp\_logits[i, j]
  $$

- 特殊处理说明：中间计算强制使用 FLOAT（`BFLOAT16` 输入自动升精度），exp 操作数已减去全局最大值以抑制上溢，下溢按 FLOAT 自然返回 0。本算子不涉及除法，无需除零保护。`sum_exp_logits` 沿 V_local 维的累加在单核内完成（无跨核规约、无 AtomicAdd），累加顺序固定，相同输入多次调用结果一致，为确定性实现。

## 参数说明

<table style="table-layout: fixed; width: 100%">
  <thead>
    <tr>
      <th style="white-space: nowrap">参数名</th>
      <th style="white-space: nowrap">输入/输出/属性</th>
      <th style="white-space: nowrap">描述</th>
      <th style="white-space: nowrap">数据类型</th>
      <th style="white-space: nowrap">数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>vocab_parallel_logits</td>
      <td>输入</td>
      <td>当前 TP rank 的本地 vocab shard logits，对应公式中的 vocab_parallel_logits。支持非连续 Tensor。</td>
      <td>FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>输入</td>
      <td>全局 vocab 索引，对应公式中的 target。取值为非负整数。支持非连续 Tensor。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>global_logits_max</td>
      <td>输入</td>
      <td>all_reduce(MAX) 后得到的全局最大 logit，对应公式中的 global_logits_max。数据类型需与 vocab_parallel_logits 一致。支持非连续 Tensor。</td>
      <td>FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>vocab_start_index</td>
      <td>属性</td>
      <td>当前 rank vocab 分片起始索引（全局），对应公式中的 vocab_start_index。需满足 vocab_end_index &gt; vocab_start_index。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>vocab_end_index</td>
      <td>属性</td>
      <td>当前 rank vocab 分片结束索引（全局），对应公式中的 vocab_end_index。需满足 vocab_end_index - vocab_start_index == vocab_parallel_logits.size(-1)。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>predicted_logits</td>
      <td>输出</td>
      <td>target 对应的 logit 减去全局最大值的结果，对应公式中的 predicted_logits。target 不在当前 rank 分片内时对应位置为 0。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sum_exp_logits</td>
      <td>输出</td>
      <td>本地 exp(logits - global_max) 沿最后一维的求和，对应公式中的 sum_exp_logits。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>exp_logits</td>
      <td>输出</td>
      <td>exp(vocab_parallel_logits - global_logits_max)，对应公式中的 exp_logits。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target_offset</td>
      <td>输出</td>
      <td>target - vocab_start_index，对应公式中的 target_offset。target 不在当前 rank 分片内时置 0。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target_mask</td>
      <td>输出</td>
      <td>vocab 越界掩码，1 表示 target 不在当前 rank 分片内、0 表示在内，对应公式中的 target_mask。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 确定性计算：算子默认为确定性实现，`sum_exp_logits` 沿 V_local 维的累加在单核内完成（无跨核规约、无 AtomicAdd），累加顺序固定，相同输入多次调用结果一致。
- `vocab_parallel_logits` 仅支持二维 `[N, V_local]` 或三维 `[S, B, V_local]`（此时 `N = S * B`），`shape[:-1]` 需与 `target.shape`、`global_logits_max.shape` 完全一致。
- `vocab_end_index - vocab_start_index` 必须等于 `vocab_parallel_logits.size(-1)`（即 V_local）。
- target 取值需为非负整数（全局 vocab 索引）；不在 `[vocab_start_index, vocab_end_index)` 范围内的 target 会被 mask（target_mask=1，predicted_logits 及 target_offset 对应位置置 0）。
- V_local 对齐约束：BFLOAT16 输入时 V_local 需为 16 的倍数，FLOAT 输入时 V_local 需为 8 的倍数（保证 UB 32 字节对齐）。
- 所有输出 Tensor 需在调用前预先分配内存。
- `vocab_parallel_logits` 与 `global_logits_max` 的数据类型必须一致（同为 FLOAT 或同为 BFLOAT16）。
- 浮点输出（predicted_logits/sum_exp_logits/exp_logits）固定为 FLOAT，整型输出（target_offset/target_mask）固定为 INT32。
- 中间计算强制 FLOAT（BFLOAT16 输入自动升精度）。
- 非连续输入 Tensor 由 OpDef 的 AutoContiguous 机制在框架侧自动转为连续 ND 布局，kernel 侧不感知。
- 该接口支持图模式。

### 规格约束

| 规格项 | 规格 | 规格说明 |
|:--- |:--- |:--- |
| N | 1~32K | prod(target.shape)，即展平后 token 总数。 |
| V_local | 16~200K | 当前 rank 本地 vocab 分片长度；BFLOAT16 需为 16 的倍数、FLOAT 需为 8 的倍数。 |

### 典型值

| 规格项 | 典型值 |
|:--- |:--- |
| N | 1024/2048/4096 |
| V_local | 37888（推荐） |

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|:--- |:--- |:--- |
| aclnn接口 | [test_aclnn_cross_entropy_sum_exp_and_index_logit.cpp](examples/arch35/test_aclnn_cross_entropy_sum_exp_and_index_logit.cpp) | 通过 [aclnnCrossEntropySumExpAndIndexLogit](docs/aclnnCrossEntropySumExpAndIndexLogit.md) 接口方式调用算子。 |
| GE图模式 | [test_geir_cross_entropy_sum_exp_and_index_logit.cpp](examples/arch35/test_geir_cross_entropy_sum_exp_and_index_logit.cpp) | 通过 [算子IR](op_graph/cross_entropy_sum_exp_and_index_logit_proto.h) 构图方式调用算子。 |
| PyTorch API | - | 通过 [torch.ops.cann_ops_nn.cross_entropy_sum_exp_and_index_logit](torch_extension/cross_entropy_sum_exp_and_index_logit.py) 接口调用算子。 |

## 参考资源

- [aclnnCrossEntropySumExpAndIndexLogit 接口文档](docs/aclnnCrossEntropySumExpAndIndexLogit.md)
