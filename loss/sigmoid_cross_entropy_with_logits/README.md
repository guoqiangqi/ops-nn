# SigmoidCrossEntropyWithLogits

## 功能说明

- 接口功能：计算输入 logits 与标签 target 之间的 Sigmoid Cross Entropy 损失。

- 计算公式：

  $$
  \text{loss} = \max(\text{predict}, 0) - \text{predict} \times \text{target} + \log(1 + \exp(-|\text{predict}|))
  $$

  其中：
  - predict 为输入的 logits
  - target 为标签值
  - loss 为计算得到的损失值

- **参数说明：**

  | 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度(shape) |
  |--------|-----------|------|----------|----------|-------------|
  | predict | 输入 | 预测值 logits | FLOAT16、FLOAT、BFLOAT16 | ND | - |
  | target | 输入 | 标签值 | 与 predict 一致 | ND | 与 predict 一致 |
  | loss | 输出 | 损失值 | 与 predict 一致 | ND | 与 predict 一致 |

## 支持的芯片

- ascend950

## 约束说明

- predict 和 target 必须具有相同的数据类型和形状
- 支持 float16、float32、bfloat16 数据类型

## 第三方框架兼容性

- 兼容 TensorFlow 的 SigmoidCrossEntropyWithLogits 算子
