# SigmoidCrossEntropyWithLogits

## 产品支持情况

| 产品                                        | 是否支持 |
| ------------------------------------------- | -------- |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | ✔        |

## 功能说明

- 算子功能：计算输入 logits 和 labels 之间的 sigmoid 交叉熵损失。该算子将 sigmoid 激活函数与交叉熵损失计算融合为一个操作，直接接受未标准化的 logits 作为输入，输出每个位置的交叉熵损失值。常用于多标签分类任务。

### 计算公式
数值稳定版本的计算公式如下：
`loss = max(x, 0) - x * z + log(1 + exp(-abs(x)))`

### 参数说明

| 参数名       | 输入/输出 | 描述                                                         | 数据类型       | 数据格式 |
| :----------- | :-------- | :----------------------------------------------------------- | :------------- | :------- |
| logits            | 输入      | 未标准化的预测值，任意维度 Tensor | FLOAT16、FLOAT | ND       |
| labels            | 输入      | 标签值，与 logits 同 shape，取值范围为 [0, 1] | FLOAT16、FLOAT | ND       |
| loss           | 输出      | 交叉熵损失值，shape 取决于 reduction 模式     | FLOAT16、FLOAT | ND       |
| reduction | 属性      | 归约方式：0 表示 none（逐元素输出）                                      | INT            | -        |

## 约束说明

1. logits 和 labels 必须具有相同的 shape
2. labels 的取值应在 [0, 1] 范围内
3. 支持任意维度 Tensor（不限于 4D）
4. 当前版本仅支持 FLOAT16 和 FLOAT 数据类型
5. reduction 参数取值目前只为 0

### 调用说明

| 调用方式  | 调用样例                   | 说明                                                |
| :-------- | :------------------------- | :-------------------------------------------------- |
| aclnn调用 | `test_aclnn_sigmoid_cross_entropy_with_logits` | 通过 `aclnnSigmoidCrossEntropyWithLogits` 接口调用 SigmoidCrossEntropyWithLogits算子 |
| 图模式    | -                          | 通过算子 IR 构图方式调用SigmoidCrossEntropyWithLogits算子          |