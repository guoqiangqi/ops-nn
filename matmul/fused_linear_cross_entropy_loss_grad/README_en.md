# FusedLinearCrossEntropyLossGrad

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                   |    √     |
| <term>Atlas A3 products</term>       |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                   |    ×     |
| <term>Atlas inference products</term> |    ×     |
| <term>Atlas training products</term> |    ×     |

## Function

- Description: This operator is part of the cross-entropy loss computation module in the vocabulary parallel scenario. It solves the memory and computation efficiency problems with an ultra-large vocabulary. The current part implements gradient computation, which is used to compute the gradients of the leaf nodes `input` and `weight`.
  It requires the related outputs of `aclnnFusedLinearOnlineMaxSum` and `aclnnFusedCrossEntropyLossWithMaxSum`, as well as the global communication result related to `logits`, as inputs of this interface.
- Formula:

&emsp;&emsp;High-performance mode, with softmaxOptional not nullptr:

$$
\text{softmax} \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = \mathbf{1} - \text{target\_mask}.view(-1) \in \mathbb{R}^{BT}
$$

$$
\text{softmax}[\text{arange\_1d}, \text{masked\_target}] \leftarrow \text{softmax}[\text{arange\_1d}, \text{masked\_target}] - \text{softmax\_update}
$$

$$
\text{softmax} \leftarrow \text{softmax} \odot \text{grad}.unsqueeze(-1) \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{softmax} \cdot \text{weight} \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{softmax}^T \cdot \text{input} \in \mathbb{R}^{V \times H}
$$

&emsp;&emsp;Memory-saving mode, with softmaxOptional as nullptr:

$$
\text{vocab\_parallel\_logits} = \text{input} \cdot \text{weight}^T \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{logits\_sub} = \text{vocab\_parallel\_logits} - \text{logits\_max}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} = \exp(\text{logits\_sub}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} \gets \frac{\text{exp\_logits}}{\text{sum\_exp\_logits}.unsqueeze(-1)} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_logits} = \text{exp\_logits} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_2d} = \text{grad\_logits}.view(-1, \text{partition\_vocab\_size}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \quad \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = 1 - \text{target\_mask}.view(-1) \quad \in \mathbb{R}^{BT}
$$

$$
\text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] \gets \text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] - \text{softmax\_update}
$$

$$
\text{grad\_logits} \gets \text{grad\_logits} \odot \text{grad}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{grad\_logits} \cdot \text{weight} \quad \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{grad\_logits}^T \cdot \text{input} \quad \in \mathbb{R}^{V \times H}
$$

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1300px"><colgroup>
    <col style="width: 150px">
    <col style="width: 90px">
    <col style="width: 280px">
    <col style="width: 420px">
    <col style="width: 220px">
    <col style="width: 140px">
    </colgroup>
    <thead>
      <tr>
        <th>Parameter</th>
        <th>Type</th>
        <th>Description</th>
        <th>Usage</th>
        <th>Data Type</th>
        <th>Format</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>grad</td>
        <td>Input</td>
        <td>grad in the formula, i.e. the upstream gradient of the loss w.r.t. logits.</td>
        <td><ul><li>Shape [BT], where BT is the total number of tokens in the batch.</li><li>Empty tensor supported (BT=0, non-empty outputs are zero-filled).</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>input</td>
        <td>Input</td>
        <td>input in the formula, i.e. the hidden states of the language model.</td>
        <td><ul><li>Shape [BT, H]; H is the hidden size. H &lt;= 65535 for non-empty computation.</li><li>Data type must match weight (FLOAT16 or BFLOAT16).</li><li>Empty tensor supported.</li></ul></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>weight</td>
        <td>Input</td>
        <td>weight in the formula, i.e. the LM head weight.</td>
        <td><ul><li>Shape [V, H]; V is the vocab shard size. High-performance mode (softmax non-null) requires 128 &lt;= V &lt;= 65280, and the effective upper bound is further limited by UB capacity (see Constraints); memory-saving mode has no such limit.</li><li>Data type must match input.</li><li>Empty tensor supported.</li></ul></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>target_mask</td>
        <td>Input</td>
        <td>target_mask in the formula, per-row mask indicating whether the row's target belongs to the current vocab shard.</td>
        <td><ul><li>BOOL: element-wise, length must equal BT.</li><li>UINT8: bit-packed, length * 8 must be no less than BT; row i maps to bit (i % 8) of targetMask[i / 8], LSB first.</li><li>1 means the target is out of this shard (one-hot subtraction skipped); 0 means the local index in maskedTarget is used.</li></ul></td>
        <td>BOOL, UINT8</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>masked_target</td>
        <td>Input</td>
        <td>masked_target in the formula, per-row local target index within the current vocab shard.</td>
        <td><ul><li>Length must equal BT.</li><li>Unmasked rows must satisfy 0 &lt;= maskedTarget[i] &lt; V; masked rows do not use the index. Out-of-range indices are defensively skipped (no clamping).</li></ul></td>
        <td>INT64, INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>logits_max</td>
        <td>Input</td>
        <td>logits_max in the formula, global max of logits obtained via collective communication, for numerical stability in memory-saving mode.</td>
        <td><ul><li>Shape [BT].</li><li>Used only in memory-saving mode (softmax is null) and required there; pass nullptr in high-performance mode.</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>sum_exp_logits</td>
        <td>Input</td>
        <td>sum_exp_logits in the formula, global sum of exponentials obtained via collective communication, for normalization in memory-saving mode.</td>
        <td><ul><li>Shape [BT].</li><li>Used only in memory-saving mode (softmax is null) and required there; pass nullptr in high-performance mode.</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>softmax</td>
        <td>Input</td>
        <td>softmax in the formula, the probability matrix output by the preceding <a href="aclnnFusedCrossEntropyLossWithMaxSum_en.md">aclnnFusedCrossEntropyLossWithMaxSum</a> operator (optional).</td>
        <td><ul><li>Shape [BT, V].</li><li>Non-null selects the high-performance mode (forward recomputation skipped); null selects the memory-saving mode (softmax recomputed from input, weight, logits_max, sum_exp_logits).</li><li>Note: in high-performance mode this input buffer is updated in place per the formula; callers must not reuse its content.</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>input_grad_out</td>
        <td>Output</td>
        <td>grad_input in the formula, gradient w.r.t. the leaf input.</td>
        <td><ul><li>Shape [BT, H], same as input.</li><li>Data type same as input.</li></ul></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>weight_grad_out</td>
        <td>Output</td>
        <td>grad_weight in the formula, gradient w.r.t. the leaf weight.</td>
        <td><ul><li>Shape [V, H], same as weight.</li><li>Data type same as weight.</li><li>Zero-filled when BT=0 (not uninitialized memory).</li></ul></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>label_smoothing</td>
        <td>Attr</td>
        <td>Label smoothing factor; only 0.0 is supported in this version (parameter reserved to align with the forward interface signature).</td>
        <td><ul><li>Optional, default 0.0; non-zero values are undefined.</li></ul></td>
        <td>FLOAT</td>
        <td>-</td>
      </tr>
  </tbody></table>

## Constraints

- Let BT be the length of grad, H the second dimension of input, and V the first dimension of weight. The shapes of input and inputGradOut are [BT, H], and the shapes of weight and weightGradOut are [V, H].
- targetMask supports BOOL and UINT8. BOOL represents one mask value per row, and its length must equal BT. UINT8 is bit-packed, and its length multiplied by 8 must be at least BT. Row i uses bit (i % 8) of targetMask[i / 8], with the least significant bit (LSB) first.
- targetMask=1 means that the row's target is outside the current vocabulary shard and skips the one-hot subtraction of 1. When targetMask=0, 1 is subtracted at the local index in maskedTarget. Masking does not skip subsequent gradient scaling or matrix multiplication. In the formulas, target_mask denotes the unpacked per-row mask.
- The length of maskedTarget must equal BT. Unmasked rows must satisfy `0 <= maskedTarget[i] < V`. Masked rows do not use their target indices. The kernel only skips out-of-range indices defensively; it does not clamp them or treat them as valid targets.
- For non-empty computation, both modes require H <= 65535. Only high-performance mode (softmaxOptional is not nullptr) additionally requires BT <= 65536, 128 <= V <= 65280, and `2 * align_up(4 * V, 64) <= UBBytes - 32`. UBBytes is the per-core UB capacity in bytes, and align_up rounds up to a multiple of 64 bytes. Therefore, the effective upper bound of V also depends on UB capacity. Memory-saving mode is not subject to these high-performance BT/V bounds or this UB formula.
- These dimension and UB conditions do not guarantee successful tiling; Matmul tiling and platform resource limitations still apply.
- After parameter validation succeeds, if input or weight is empty, only non-empty outputs are zero-filled. No computation is scheduled when both outputs are empty. Use the actual workspaceSize returned by the first-phase API.

## Invocation Description

| Invocation method   | Invocation sample                              | Description                                |
|-----------|-------------------------------------|-------------------------------------|
| aclnn invocation | [test_aclnn_fused_linear_cross_entropy_loss_grad](./examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp) | Invokes the FusedLinearCrossEntropyLossGrad operator through the [aclnnFusedLinearCrossEntropyLossGrad](./docs/aclnnFusedLinearCrossEntropyLossGrad_en.md) interface. |
| PyTorch interface | - | Invokes the FusedLinearCrossEntropyLossGrad operator through the torch_npu interface [npu_fused_linear_cross_entropy_loss_with_max_sum_backward](https://gitee.com/ascend/pytorch/raw/master/plugins/third_party/op_plugin/ops/opapi/FusedLinearCrossEntropyLossKernelNpuOpApi.cpp). **torch_npu 2.12.0 or later is required**. For usage, see the torch_npu section in the [sample](./examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp) and the official torch_npu documentation. |
