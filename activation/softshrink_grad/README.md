# SoftShrinkGrad

## 算子说明

SoftShrinkGrad 算子完成 SoftShrink 激活函数的反向梯度计算。

### 数学公式

```
output_y[i] = input_grad[i]  if |input_x[i]| > lambd
output_y[i] = 0              otherwise
```

含 NaN 保护：当 `input_x` 为 NaN 时，梯度直接传递（与 PyTorch 行为对齐）。

## 支持平台

| 芯片类型 | 支持 |
|---------|------|
| Ascend 950 | 是 |

## 参数说明

| 参数名 | 类型 | 方向 | dtype | 说明 |
|--------|------|------|-------|------|
| input_grad | Tensor | 输入 | float16, float32, bfloat16 | 上游梯度 |
| input_x | Tensor | 输入 | float16, float32, bfloat16 | 前向输入 |
| output_y | Tensor | 输出 | float16, float32, bfloat16 | 输出梯度 |
| lambd | float | 属性 | - | 阈值参数，默认 0.5，>= 0 |

## 约束说明

- `input_grad` 与 `input_x` 的 dtype 和 shape 必须一致
- `output_y` 的 dtype 和 shape 与 `input_grad` 一致
- `lambd >= 0`
- 支持 0-8 维 ND 格式

## ACLNN 接口

- `aclnnSoftshrinkBackward` — 详见 [docs/aclnnSoftshrinkBackward.md](docs/aclnnSoftshrinkBackward.md)

## 调用示例

- 单算子（aclnn）调用示例：[examples/test_aclnn_softshrink_grad.cpp](examples/test_aclnn_softshrink_grad.cpp)
