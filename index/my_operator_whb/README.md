# MyOperatorWhb

## 功能描述

MyOperatorWhb 算子执行 element-wise 的加法或乘法运算：

- 当 `x2 = 0` 时：`y = x1 + x3`（加法模式）
- 当 `x2 = 1` 时：`y = x1 * x3`（乘法模式）

其中 `x3` 为标量（shape 为 1 的一维张量），`x1` 和 `y` 为同 shape 的张量。

## 输入

| 参数名 | 类型 | 描述 | 是否必选 |
|--------|------|------|----------|
| x1 | Tensor | 输入张量，支持数据类型：float32, float16 | 是 |
| x3 | Tensor | 标量输入，shape 必须为 [1]，数据类型与 x1 一致 | 是 |

## 属性

| 属性名 | 类型 | 描述 | 默认值 |
|--------|------|------|--------|
| x2 | Int | 0-加法模式，1-乘法模式 | 0 |

## 输出

| 参数名 | 类型 | 描述 |
|--------|------|------|
| y | Tensor | 输出张量，shape 与 x1 一致，数据类型与 x1 一致 |

## 支持的芯片类型

- Ascend910D1
- Ascend910B1

## 调用示例

```python
import torch
import torch_npu

# 创建输入张量
x1 = torch.randn(1024, dtype=torch.float32).npu()
x3 = torch.tensor([2.0], dtype=torch.float32).npu()

# 加法模式
y = torch_npu.my_operator_whb(x1, x3, x2=0)

# 乘法模式
y = torch_npu.my_operator_whb(x1, x3, x2=1)
```

## 约束

- x1 和 x3 的数据类型必须一致，支持 float32 和 float16
- x3 的 shape 必须为 [1]
- y 的 shape 与 x1 相同