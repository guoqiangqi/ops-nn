# cross_entropy_sum_exp_and_index_logit

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：本算子为 vocab 并行（Tensor Parallel）场景下 CrossEntropy 本地计算段的融合算子。对按 vocab 维切分后的 TP rank 本地 logits，在 `all_reduce(MAX)` 之后、`predicted_logits` / `sum_exp_logits` 的 `all_reduce(SUM)` 之前，一次性完成 logits 平移（减全局最大值）、target 越界 mask 判定、本地 target offset 计算、target 对应 logit 的 gather，以及 `exp` 与沿 vocab 维的本地求和，降低小算子 launch、GM 读写和中间 tensor materialization 开销。面向超大词表大模型训练场景。

- 计算公式：

  设当前 rank 本地 vocab shard 为 `vocab_parallel_logits`，全局最大 logit 为 `global_logits_max`，vocab 分片范围为 `[vocab_start_index, vocab_end_index)`。对每个 token `i`、每个本地 vocab 位置 `j`：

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

```python
torch.ops.cann_ops_nn.cross_entropy_sum_exp_and_index_logit(vocab_parallel_logits, target, global_logits_max, vocab_start_index, vocab_end_index) -> (Tensor, Tensor, Tensor, Tensor, Tensor)
```

## 参数说明

>**说明：**<br>
>
>- 各参数维度含义：N（`prod(target.shape)`）表示展平后的 token 总数、V_local 表示当前 rank 本地 vocab 分片长度。二维输入 shape 为 `[N, V_local]`，三维输入 shape 为 `[S, B, V_local]`（此时 `N = S * B`）。

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>vocab_parallel_logits</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>当前 TP rank 的本地 vocab shard logits，公式中的 vocab_parallel_logits。支持非连续 Tensor，数据格式 ND。不支持空 Tensor。</td>
        <td>float32、bfloat16</td>
        <td>2维 [N, V_local] 或 3维 [S, B, V_local]，shape[:-1] 需与 target.shape 一致</td>
    </tr>
    <tr>
        <td>target</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>全局 vocab 索引，公式中的 target。支持非连续 Tensor，数据格式 ND，取值为非负整数。不支持空 Tensor。</td>
        <td>int32</td>
        <td>shape 与 vocab_parallel_logits.shape[:-1] 一致，展平后 N 范围 [1, 32K]</td>
    </tr>
    <tr>
        <td>global_logits_max</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>all_reduce(MAX) 后得到的全局最大 logit，公式中的 global_logits_max。支持非连续 Tensor，数据格式 ND。不支持空 Tensor。</td>
        <td>float32、bfloat16（需与 vocab_parallel_logits 一致）</td>
        <td>shape 与 target 一致</td>
    </tr>
    <tr>
        <td>vocab_start_index</td>
        <td>int</td>
        <td>必选</td>
        <td>当前 rank vocab 分片起始索引（全局），公式中的 vocab_start_index。</td>
        <td>INT</td>
        <td>-</td>
    </tr>
    <tr>
        <td>vocab_end_index</td>
        <td>int</td>
        <td>必选</td>
        <td>当前 rank vocab 分片结束索引（全局），公式中的 vocab_end_index。需满足 vocab_end_index > vocab_start_index 且 vocab_end_index - vocab_start_index == V_local。</td>
        <td>INT</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## 返回值说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>输出名</th>
    <th>输出类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>predicted_logits</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>target 对应的 logit 减去 global_max 的结果，公式中的 predicted_logits。target 不在当前 rank 分片内时对应位置为 0。</td>
        <td>float32</td>
        <td>同 target.shape</td>
    </tr>
    <tr>
        <td>sum_exp_logits</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>本地 exp(logits - global_max) 沿最后一维的求和，公式中的 sum_exp_logits。</td>
        <td>float32</td>
        <td>同 target.shape</td>
    </tr>
    <tr>
        <td>exp_logits</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>exp(vocab_parallel_logits - global_logits_max)，公式中的 exp_logits。</td>
        <td>float32</td>
        <td>同 vocab_parallel_logits.shape</td>
    </tr>
    <tr>
        <td>target_offset</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>target - vocab_start_index，公式中的 target_offset。target 不在当前 rank 分片内时置 0。</td>
        <td>int32</td>
        <td>同 target.shape</td>
    </tr>
    <tr>
        <td>target_mask</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>vocab 越界掩码，1 表示 target 不在当前 rank 分片内、0 表示在内，公式中的 target_mask。</td>
        <td>int32</td>
        <td>同 target.shape</td>
    </tr>
</tbody>
</table>

## 约束说明

- `vocab_parallel_logits` 仅支持 2 维 `[N, V_local]` 或 3 维 `[S, B, V_local]`，且 `shape[:-1]` 与 `target.shape`、`global_logits_max.shape` 完全一致。
- `vocab_parallel_logits` 与 `global_logits_max` 的数据类型必须一致（同为 `float32` 或同为 `bfloat16`）。
- `vocab_end_index - vocab_start_index` 必须等于 `vocab_parallel_logits.size(-1)`（即 V_local），且 `vocab_end_index > vocab_start_index`。
- target 为 `int32`，值域为非负整数（全局 vocab 索引）；不在 `[vocab_start_index, vocab_end_index)` 范围内的 target 会被 mask（target_mask=1，predicted_logits 及 target_offset 对应位置置 0）。
- V_local 对齐约束：`bfloat16` 输入时 V_local 需为 16 的倍数，`float32` 输入时 V_local 需为 8 的倍数（保证 UB 32 字节对齐）。
- N（`prod(target.shape)`）范围：[1, 32K]；V_local 范围：[16, 200K]。
- 算子不涉及空 Tensor 输入。
- 浮点输出（predicted_logits/sum_exp_logits/exp_logits）固定为 `float32`，整型输出（target_offset/target_mask）固定为 `int32`；中间计算强制 `float32`（`bfloat16` 输入自动升精度）。
- 所有输出 Tensor 由接口自动分配，无需在调用前预先分配内存。
- 该接口支持单算子模式和 TorchAir 图模式调用。

## 确定性计算

默认支持确定性计算。`sum_exp_logits` 沿 V_local 维的累加在单核内完成（无跨核规约、无 AtomicAdd），累加顺序固定为低地址到高地址，相同输入多次调用结果一致。

## 调用示例

- 单算子模式调用（eager）

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    # 参数设置（二维 [N, V_local]）
    N = 4096
    V_local = 37888
    vocab_start_index = 0
    vocab_end_index = V_local

    # 生成随机数据，并发送到 npu
    vocab_parallel_logits = torch.randn(N, V_local, dtype=torch.bfloat16).npu()
    target = torch.randint(vocab_start_index, vocab_end_index, (N,), dtype=torch.int32).npu()
    # global_logits_max 通常来自跨 rank all_reduce(MAX)，此处用本地 max 模拟
    global_logits_max = vocab_parallel_logits.to(torch.float32).max(dim=-1)[0].to(torch.bfloat16).contiguous()

    # 调用 cross_entropy_sum_exp_and_index_logit 算子
    predicted_logits, sum_exp_logits, exp_logits, target_offset, target_mask = \
        torch.ops.cann_ops_nn.cross_entropy_sum_exp_and_index_logit(
            vocab_parallel_logits,
            target,
            global_logits_max,
            vocab_start_index,
            vocab_end_index,
        )
    ```

- 图模式（torchair）调用

    ```python
    import torch
    import torch_npu
    import torchair
    import cann_ops_nn


    class NetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(
            self,
            vocab_parallel_logits,
            target,
            global_logits_max,
            vocab_start_index,
            vocab_end_index,
        ):
            return torch.ops.cann_ops_nn.cross_entropy_sum_exp_and_index_logit(
                vocab_parallel_logits,
                target,
                global_logits_max,
                vocab_start_index,
                vocab_end_index,
            )


    def cross_entropy_sum_exp_and_index_logit_test():
        # 参数设置（二维 [N, V_local]）
        N = 256
        V_local = 16
        vocab_start_index = 0
        vocab_end_index = V_local

        vocab_parallel_logits = torch.randn(N, V_local, dtype=torch.float32).npu()
        target = torch.randint(vocab_start_index, vocab_end_index, (N,), dtype=torch.int32).npu()
        global_logits_max = vocab_parallel_logits.max(dim=-1)[0].contiguous()

        model = NetModel()
        config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
        predicted_logits, sum_exp_logits, exp_logits, target_offset, target_mask = model(
            vocab_parallel_logits,
            target,
            global_logits_max,
            vocab_start_index,
            vocab_end_index,
        )


    if __name__ == "__main__":
        cross_entropy_sum_exp_and_index_logit_test()
    ```
