# aclnnClaGateBackward

## 概述

CLA（Cross-Layer Attention）+ gated SWA 结构的 gate 融合反向算子。输入输出投影反传到 gate
merge 的高精度梯度 `grad_merged`，以及前向保存的两路 Attention 输出与两路 gate logits，
一次下发完成两路分支梯度（逐元素广播乘）与两路 gate logits 梯度（head_dim 内归约 +
sigmoid 导数）的计算。本接口不做梯度量化。

计算公式如下：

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

其中 $G=\partial L/\partial O \in \mathbb{R}^{T\times N\times D}$ 为上游梯度，
$z_g, z_l \in \mathbb{R}^{T\times N}$ 为 gate logits，
$\sigma$ 为 sigmoid 函数；$\sum_d$ 只沿 head_dim $D$ 归约，不能跨 token 或 head 归约。

## aclnnClaGateBackward

- **参数说明：**

  <table style="table-layout: fixed; width: 1200px"><colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 500px">
    <col style="width: 130px">
    <col style="width: 270px">
    </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad_merged</td>      <td>输入</td>
      <td>输出投影反传到 gate merge 的梯度，公式中的 G。shape 为 [T, N, D]。支持非连续 Tensor。</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>global_attn</td>
      <td>输入</td>
      <td>前向 Global/CLA 分支 Attention 输出。shape 为 [T, N, D]。</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>local_attn</td>
      <td>输入</td>
      <td>前向 Local/SWA 分支 Attention 输出。shape 为 [T, N, D]。</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>global_gate_logits</td>
      <td>输入</td>
      <td>前向 Global gate logits（Sigmoid 前值）。shape 为 [T, N]。</td>
      <td>与 grad_merged 一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>local_gate_logits</td>
      <td>输入</td>
      <td>前向 Local gate logits（Sigmoid 前值）。shape 为 [T, N]。</td>
      <td>与 grad_merged 一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_attn_layout</td>
      <td>属性</td>
      <td>输入 tensor 的排布格式字符串。当前仅支持 "TND"（ND 存储，逻辑 T,N,D），默认 "TND"。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>grad_global_attn_out</td>
      <td>输出</td>
      <td>Global Attention 分支梯度，公式中的 ∂L/∂O_g。shape 为 [T, N, D]。</td>
      <td>与 grad_merged 一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_local_attn_out</td>
      <td>输出</td>
      <td>Local Attention 分支梯度，公式中的 ∂L/∂O_l。shape 为 [T, N, D]。</td>
      <td>与 grad_merged 一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_global_gate_logits_out</td>
      <td>输出</td>
      <td>Global gate 投影反向输入，公式中的 ∂L/∂z_g。shape 为 [T, N]。</td>
      <td>与 gate logits 一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_local_gate_logits_out</td>
      <td>输出</td>
      <td>Local gate 投影反向输入，公式中的 ∂L/∂z_l。shape 为 [T, N]。</td>
      <td>与 gate logits 一致</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- **返回值：**

  `aclnnStatus`：返回状态码，具体请参考 aclnn 返回码说明。

- **约束说明：**

  - 5 个输入的 `N`、`D` 维度必须一致；三路 TND 输入 shape 必须完全相同；
  - gate logits 输入 shape 必须为 [T, N]；
  - `input_attn_layout` 属性仅支持 `"TND"`（ND 存储，逻辑 T,N,D）；
  - 本接口不做梯度量化，输出 dtype 与对应输入一致；
  - 计算确定性，同输入同输出。

- **支持的芯片：**

  Ascend 950PR/Ascend 950DT（A5）。

- **调用示例：**

  ```python
  import torch
  import torch_npu
  from cann_ops_nn.ops.activation import cla_gate_backward

  # 反向融合算子：一次下发算出 4 个梯度
  grad_global_attn_out, grad_local_attn_out, grad_global_gate_logits_out, grad_local_gate_logits_out = \
      cla_gate_backward(
          grad_merged, global_attn, local_attn,
          global_gate_logits, local_gate_logits,
          input_attn_layout="TND",
      )
  ```
