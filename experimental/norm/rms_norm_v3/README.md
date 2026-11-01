# RmsNormV3

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |

## 功能说明

- 算子功能：

  本算子为 elementwise surrogate 实现（无 weight 参数）：out = x / sqrt(x^2 + eps)，逐元素 RMS 归一化代理。

## 参数说明

| 参数名 | 输入/输出 | 类型 | 说明 |
|:------|:--------:|:----:|:-----|
| x     | 输入     | tensor | 输入张量，支持 float16 / float / bfloat16，ND 格式 |
| out   | 输出     | tensor | 输出张量，shape/dtype 与 x 相同 |

## 约束说明

- 输入张量必须连续（AutoContiguous）。

## 支持的型号

- Atlas A2 训练系列产品（ascend910b / ascend910_93）

## 调用示例

参见 examples/test_aclnn_rms_norm_v3.cpp 与 docs/aclnnRmsNormV3.md。
