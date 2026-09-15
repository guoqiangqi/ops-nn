# cla_gate_backward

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

- 接口功能：

  CLA（Cross-Layer Attention）+ gated SWA 结构的 gate 融合反向算子。给定输出投影反传到 gate merge 的高精度梯度 `grad_merged`，以及前向保存的两路 Attention 输出（`global_attn`、`local_attn`）和两路 gate logits（`global_gate_logits`、`local_gate_logits`），一次算子下发同时计算两路 Attention 分支的梯度（逐元素广播乘）与两路 gate logits 的梯度（head_dim 内归约 + sigmoid 导数）。

- 计算公式：

  设 `T` 为 token 数，`N` 为 attention head 数，`D` 为 value head dim，$\sigma$ 为 sigmoid 函数。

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

  其中 $G=\partial L/\partial O$ 为上游梯度 `grad_merged`，$z_g$、$z_l$ 为 gate logits，$O_g$、$O_l$ 为两路 Attention 输出；$\sum_d$ **只沿 head_dim `D` 归约**，不能跨 token 或 head 归约。归约在 FP32 累加。

## 函数原型

```python
cann_ops_nn.cla_gate_backward(
    grad_merged,
    global_attn,
    local_attn,
    global_gate_logits,
    local_gate_logits,
    *,
    input_attn_layout="TND",
) -> (Tensor, Tensor, Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `grad_merged` | Tensor | 必选 | 输出投影反传到 gate merge 的梯度，对应公式中的 $G$。支持非连续 Tensor，不支持空 Tensor。 | `torch.float16`、`torch.bfloat16` | 3维 `[T, N, D]`，`D` 仅支持 128 或 256 |
| `global_attn` | Tensor | 必选 | 前向 Global/CLA 分支 Attention 输出，对应公式中的 $O_g$。支持非连续 Tensor，不支持空 Tensor。 | `torch.float16`、`torch.bfloat16` | 3维 `[T, N, D]`，与 `grad_merged` 完全一致 |
| `local_attn` | Tensor | 必选 | 前向 Local/SWA 分支 Attention 输出，对应公式中的 $O_l$。支持非连续 Tensor，不支持空 Tensor。 | `torch.float16`、`torch.bfloat16` | 3维 `[T, N, D]`，与 `grad_merged` 完全一致 |
| `global_gate_logits` | Tensor | 必选 | 前向 Global gate logits（Sigmoid 前值），对应公式中的 $z_g$。支持非连续 Tensor，不支持空 Tensor。 | `torch.float16`、`torch.bfloat16` | 2维 `[T, N]`，`T`、`N` 与三路 TND 输入的前两维一致 |
| `local_gate_logits` | Tensor | 必选 | 前向 Local gate logits（Sigmoid 前值），对应公式中的 $z_l$。支持非连续 Tensor，不支持空 Tensor。 | `torch.float16`、`torch.bfloat16` | 2维 `[T, N]`，与 `global_gate_logits` 完全一致 |
| `input_attn_layout` | str | 可选 | 输入 tensor 的排布格式字符串，当前仅支持 `"TND"`。默认值 `"TND"`。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `grad_global_attn_out` | Tensor | 必选 | Global Attention 分支梯度，对应公式中的 $\partial L/\partial O_g$。 | 与 `global_attn` 一致 | 与 `global_attn` 一致 |
| `grad_local_attn_out` | Tensor | 必选 | Local Attention 分支梯度，对应公式中的 $\partial L/\partial O_l$。 | 与 `local_attn` 一致 | 与 `local_attn` 一致 |
| `grad_global_gate_logits_out` | Tensor | 必选 | Global gate logits 梯度，对应公式中的 $\partial L/\partial z_g$。 | 与 `global_gate_logits` 一致 | 与 `global_gate_logits` 一致 |
| `grad_local_gate_logits_out` | Tensor | 必选 | Local gate logits 梯度，对应公式中的 $\partial L/\partial z_l$。 | 与 `local_gate_logits` 一致 | 与 `local_gate_logits` 一致 |

## 约束说明

- 该接口支持训练场景下使用。
- 该接口支持单算子模式调用。
- 算子不支持空 Tensor；支持非连续 Tensor。
- `D` 取值仅支持 128 或 256。

## 确定性计算

- 默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  # 构造输入：三路 TND 输入 [T, N, D]，两路 gate logits [T, N]，dtype 必须一致
  grad_merged = torch.randn(8, 64, 256, dtype=torch.bfloat16).npu()
  global_attn = torch.randn(8, 64, 256, dtype=torch.bfloat16).npu()
  local_attn = torch.randn(8, 64, 256, dtype=torch.bfloat16).npu()
  global_gate_logits = torch.randn(8, 64, dtype=torch.bfloat16).npu()
  local_gate_logits = torch.randn(8, 64, dtype=torch.bfloat16).npu()

  grad_global_attn_out, grad_local_attn_out, grad_global_gate_logits_out, grad_local_gate_logits_out = \
      cann_ops_nn.cla_gate_backward(
          grad_merged, global_attn, local_attn,
          global_gate_logits, local_gate_logits,
          input_attn_layout="TND",
      )
  print(grad_global_attn_out.shape, grad_global_attn_out.dtype)
  print(grad_local_attn_out.shape, grad_local_attn_out.dtype)
  print(grad_global_gate_logits_out.shape, grad_global_gate_logits_out.dtype)
  print(grad_local_gate_logits_out.shape, grad_local_gate_logits_out.dtype)
  ```
