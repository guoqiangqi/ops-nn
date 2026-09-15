# ClaGateBackward

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------- | ------|
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×    |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×    |
| <term>Atlas 推理系列产品</term>                             |    ×    |
| <term>Atlas 训练系列产品</term>                              |    ×    |

## 功能说明

- 算子功能：CLA（Cross-Layer Attention）+ gated SWA 结构的 **gate 融合反向**。给定输出投影
  反传到 gate merge 的高精度梯度 `grad_merged`，以及前向保存的两路 Attention 输出
  （`global_attn`、`local_attn`）和两路 gate logits（`global_gate_logits`、`local_gate_logits`），
  一次算子下发同时计算：

  1. 两路 Attention 分支的梯度（逐元素，广播乘）；
  2. 两路 gate logits 的梯度（head_dim 内归约 + sigmoid 导数）。


- 计算公式：

  设 `T` 为本 rank token 数，`N` 为 attention head 数，`D` 为 value head dim，$\sigma$ 为 sigmoid 函数。

  $$
  s_g=\sigma(z_g),\qquad s_l=\sigma(z_l)
  $$

  $$
  \frac{\partial L}{\partial O_g}=G\odot s_g,\qquad \frac{\partial L}{\partial O_l}=G\odot s_l
  $$

  $$
  \frac{\partial L}{\partial z_g}=\Bigl(\sum_d G\odot O_g\Bigr)\odot s_g\odot(1-s_g),\qquad
  \frac{\partial L}{\partial z_l}=\Bigl(\sum_d G\odot O_l\Bigr)\odot s_l\odot(1-s_l)
  $$

  其中上游梯度 $G=\partial L/\partial O$ 为 `grad_merged`，$z_g$、$z_l$ 为 gate logits，
  $O_g$、$O_l$ 为两路 Attention 输出；`sum_d` **只沿 head_dim `D` 归约**，不能跨 token 或
  head 归约。归约在 FP32 累加。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1200px"><colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 640px">
  <col style="width: 180px">
  <col style="width: 90px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad_merged</td>
      <td>输入</td>
      <td>输出投影反传到 gate merge 的梯度，即公式中的 <code>G</code>。shape 为 [T, N, D]，需与 global_attn、local_attn 完全相同。支持非连续 Tensor，不支持空 Tensor。</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>global_attn</td>
      <td>输入</td>
      <td>前向 Global/CLA 分支 Attention 输出，即公式中的 <code>O_g</code>。shape 为 [T, N, D]，与 grad_merged 完全相同。支持非连续 Tensor，不支持空 Tensor。</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>local_attn</td>
      <td>输入</td>
      <td>前向 Local/SWA 分支 Attention 输出，即公式中的 <code>O_l</code>。shape 为 [T, N, D]，与 grad_merged 完全相同。支持非连续 Tensor，不支持空 Tensor。</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>global_gate_logits</td>
      <td>输入</td>
      <td>前向 Global gate 的 logits（Sigmoid 前值），即公式中的 <code>z_g</code>。shape 为 [T, N]，其 T、N 与三路 TND 输入前两维一致。支持非连续 Tensor，不支持空 Tensor。</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>local_gate_logits</td>
      <td>输入</td>
      <td>前向 Local gate 的 logits（Sigmoid 前值），即公式中的 <code>z_l</code>。shape 为 [T, N]，与 global_gate_logits 完全相同。支持非连续 Tensor，不支持空 Tensor。</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_global_attn_out</td>
      <td>输出</td>
      <td>Global Attention 分支梯度，即公式中的 <code>∂L/∂O_g</code>。shape 为 [T, N, D]，与 global_attn 一致。</td>
      <td>与 global_attn 保持一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_local_attn_out</td>
      <td>输出</td>
      <td>Local Attention 分支梯度，即公式中的 <code>∂L/∂O_l</code>。shape 为 [T, N, D]，与 local_attn 一致。</td>
      <td>与 local_attn 保持一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_global_gate_logits_out</td>
      <td>输出</td>
      <td>Global gate logits 梯度，即公式中的 <code>∂L/∂z_g</code>。shape 为 [T, N]，与 global_gate_logits 一致。</td>
      <td>与 global_gate_logits 保持一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_local_gate_logits_out</td>
      <td>输出</td>
      <td>Local gate logits 梯度，即公式中的 <code>∂L/∂z_l</code>。shape 为 [T, N]，与 local_gate_logits 一致。</td>
      <td>与 local_gate_logits 保持一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_attn_layout</td>
      <td>可选属性</td>
      <td>输入 tensor 的排布格式字符串。当前仅支持 "TND"。默认值为 "TND"。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- `grad_merged`、`global_attn`、`local_attn` 支持三维 `[T, N, D]`，其中 `D` 取值仅支持 128 或 256。

## 调用说明

- <term>Ascend 950PR/Ascend 950DT</term>：

  | 调用方式 | 调用样例 | 说明 |
  |---------|---------|------|
  | aclnn API | [test_aclnn_cla_gate_backward](./examples/test_aclnn_cla_gate_backward.cpp) | 通过[aclnnClaGateBackward](./docs/aclnnClaGateBackward.md)接口方式调用ClaGateBackward算子。 |
  | PyTorch API | - | 通过[cla_gate_backward](./docs/torchapi_cla_gate_backward.md)接口调用ClaGateBackward算子。 |
