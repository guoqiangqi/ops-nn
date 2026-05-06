# HardSwishV2

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :--- |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |

## 功能说明

- 算子功能：对输入张量 `x` 逐元素计算 HardSwishV2 激活函数。
- 计算公式：`y = x * min(max(x + 3, 0), 6) / 6`。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| `self` | 输入 | 输入张量 `x` | `float`、`half`、`bfloat16` | `ND` |
| `out` | 输出 | 输出张量 `y` | `float`、`half`、`bfloat16` | `ND` |

## 约束说明

- 输入和输出的 shape 必须一致。
- 当前版本不支持 broadcast。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| `aclnn` 接口 | [test_aclnn_hard_swish_v2.cpp](examples/test_aclnn_hard_swish_v2.cpp) | 通过 `aclnnHardSwishV2` 接口调用 HardSwishV2。 |
