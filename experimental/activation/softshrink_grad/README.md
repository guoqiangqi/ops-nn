# SoftShrinkGrad

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

## 功能说明

SoftShrinkGrad 用于 SoftShrink 激活函数反向传播。算子根据前向输入 `input_x` 是否落在阈值区间外，决定上游梯度 `input_grad` 是否继续传递。

```text
output_y_i = input_grad_i, if input_x_i > lambd or input_x_i < -lambd
output_y_i = 0,            otherwise
```

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| input_grad | 输入 | 上游梯度 | fp16、fp32、bf16 | ND |
| input_x | 输入 | SoftShrink 前向输入 | fp16、fp32、bf16 | ND |
| lambd | 属性 | 阈值，默认 0.5 | float | - |
| output_y | 输出 | 反向梯度输出 | fp16、fp32、bf16 | ND |

## 约束说明

- `input_grad` 与 `input_x` 的 dtype、shape 必须一致。
- 支持连续 ND 张量，不支持 broadcast。
- 当 `input_x == lambd` 或 `input_x == -lambd` 时输出 0。

## 实现说明

Host 侧按输入元素数生成多核连续切分，并根据 dtype 设置 tiling key。Kernel 侧使用 TQue 双缓冲和 `DataCopyPad` 处理非 32B 对齐尾块；fp16/bf16 路径提升到 fp32 进行阈值比较，保证边界行为与参考实现一致。
