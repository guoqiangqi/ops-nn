# npu_fused_linear_cross_entropy_loss_with_max_sum_backward

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

词汇表并行场景下交叉熵损失的梯度计算接口，用于计算叶子节点`input`和`weight`的梯度。作为`npu_fused_linear_cross_entropy_loss_with_max_sum`的反向接口，需要配合前向接口的输出（`logits_max`、`sum_exp_logits`或`softmax`）以及其他梯度信息使用。

支持两种模式：

- 高性能模式：传入前向接口的`softmax`输出。
- 省显存模式：不传入`softmax`，改为传入前向接口的`logits_max`和`sum_exp_logits`，本接口内部重算softmax。

完整数学语义见 [aclnnFusedLinearCrossEntropyLossGrad](aclnnFusedLinearCrossEntropyLossGrad.md)。

## 函数原型

```python
torch_npu.npu_fused_linear_cross_entropy_loss_with_max_sum_backward(
    grad, input, weight, target_mask, masked_target,
    label_smoothing=0.0, logits_max=None, sum_exp_logits=None, softmax=None)
    -> (Tensor input_grad, Tensor weight_grad)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| grad | Tensor | 必选 | 当前节点的梯度。支持空tensor。 | torch.float32 | (BT,) |
| input | Tensor | 必选 | 矩阵乘的输入矩阵，第1维长度与输入grad的长度相同。支持空tensor。 | torch.float16、torch.bfloat16 | (BT, H) |
| weight | Tensor | 必选 | 矩阵乘的权重矩阵，shape第1维长度不小于128，第2维长度与输入input的第2维长度相同。 | torch.float16、torch.bfloat16 | (V, H) |
| target_mask | Tensor | 必选 | 中间变量，代表对应词ID是否在目标范围内。 | torch.uint8 | (BT,) |
| masked_target | Tensor | 必选 | 中间变量，代表对应词ID映射到当前设备词汇表分片的局部索引，无效目标会被掩码target_mask处理，shape长度与输入grad相同。 | torch.int64、torch.int32 | (BT,) |
| label_smoothing | float | 可选 | 标签平滑系数，用于缓解过拟合。目前仅支持取值为0。默认值0.0。 | - | - |
| logits_max | Tensor | 可选 | 中间变量，全局logits的最大值。省显存模式下与sum_exp_logits同时必选。 | torch.float32 | (BT,) |
| sum_exp_logits | Tensor | 可选 | 中间变量，处理后的logits。省显存模式下与logits_max同时必选。 | torch.float32 | (BT,) |
| softmax | Tensor | 可选 | 中间变量，前向矩阵乘的结果。高性能模式下必选。 | torch.float32 | (BT, V) |

## 返回值说明

| 输出名 | 输出类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| input_grad | Tensor | 必选 | 对应叶子节点input的梯度。 | torch.float16、torch.bfloat16 | (BT, H) |
| weight_grad | Tensor | 必选 | 对应叶子节点weight的梯度。 | torch.float16、torch.bfloat16 | (V, H) |

## 约束说明

- `softmax`与`logits_max`/`sum_exp_logits`互斥：`softmax`传入None时，`logits_max`和`sum_exp_logits`必须同时传入非None；`softmax`传入非None时，`logits_max`和`sum_exp_logits`必须传入None，否则返回错误码161001。
- `label_smoothing`目前仅支持取值为0。
- `input`和`weight`的数据类型必须相同，必须同时为torch.float16或torch.bfloat16。
- `weight`的shape第1维长度（V）不小于128。
- `input`第1维长度与`grad`、`target_mask`、`masked_target`、`logits_max`、`sum_exp_logits`的长度相同；`input`第2维长度与`weight`第2维长度相同。
- `grad`支持空tensor。

## 确定性计算

默认支持确定性计算。

## 调用示例

高性能模式（传入前向的softmax输出）：

```python
import torch
import torch_npu

BT, H, V = 8192, 4096, 19392
grad = torch.randn(BT, dtype=torch.float32, device="npu:0")
input = torch.randn(BT, H, dtype=torch.float16, device="npu:0")
weight = torch.randn(V, H, dtype=torch.float16, device="npu:0")
target_mask = torch.randint(0, 2, (BT,), dtype=torch.uint8, device="npu:0")
masked_target = torch.randint(0, V, (BT,), dtype=torch.int64, device="npu:0")
# softmax 来自前向接口 npu_fused_linear_cross_entropy_loss_with_max_sum 的输出
softmax = torch.randn(BT, V, dtype=torch.float32, device="npu:0")

input_grad, weight_grad = torch_npu.npu_fused_linear_cross_entropy_loss_with_max_sum_backward(
    grad, input, weight, target_mask, masked_target, softmax=softmax)
assert input_grad.shape == (BT, H)
assert weight_grad.shape == (V, H)
```

省显存模式（传入前向的logits_max和sum_exp_logits，本接口内部重算softmax）：

```python
import torch
import torch_npu

BT, H, V = 8192, 4096, 19392
grad = torch.randn(BT, dtype=torch.float32, device="npu:0")
input = torch.randn(BT, H, dtype=torch.float16, device="npu:0")
weight = torch.randn(V, H, dtype=torch.float16, device="npu:0")
target_mask = torch.randint(0, 2, (BT,), dtype=torch.uint8, device="npu:0")
masked_target = torch.randint(0, V, (BT,), dtype=torch.int64, device="npu:0")
# logits_max 和 sum_exp_logits 来自前向接口 npu_fused_linear_cross_entropy_loss_with_max_sum 的输出
logits_max = torch.randn(BT, dtype=torch.float32, device="npu:0")
sum_exp_logits = torch.rand(BT, dtype=torch.float32, device="npu:0") + 1.0

input_grad, weight_grad = torch_npu.npu_fused_linear_cross_entropy_loss_with_max_sum_backward(
    grad, input, weight, target_mask, masked_target,
    logits_max=logits_max, sum_exp_logits=sum_exp_logits)
assert input_grad.shape == (BT, H)
assert weight_grad.shape == (V, H)
```
