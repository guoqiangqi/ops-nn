# HuberLossV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |

## 功能说明

- 算子功能：

  out = 0.5*d^2 if |d|<delta else delta*(|d|-0.5*delta), d=x-y。

## 参数说明

| 参数名 | 输入/输出 | 类型 | 说明 |
|:------|:--------:|:----:|:-----|
| x     | 输入     | tensor | 输入张量，支持 float16 / float / bfloat16，ND 格式 |
| y     | 输入     | tensor | 目标张量，shape/dtype 与 x 相同，ND 格式 |
| param | 输入     | float  | 标量计算参数 delta，含义见计算公式 |
| out   | 输出     | tensor | 输出张量，shape/dtype 与 x 相同 |

## 约束说明

- 输入张量必须连续（AutoContiguous）。

## 支持的型号

- Atlas A2 训练系列产品（ascend910b / ascend910_93）

## 调用示例

参见 examples/test_aclnn_huber_loss_v2.cpp 与 docs/aclnnHuberLossV2.md。
