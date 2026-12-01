# BinaryCrossEntropyGrad

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2系列产品|√|

## 功能说明

- 算子功能：计算二元交叉熵损失函数对输入的梯度，用于反向传播

- 计算公式：

给定模型预测值 (logits)、真实标签 (labels)、上游梯度 (grad) 及权重 (weight)，算子逐元素计算关于预测值的梯度 (Z)：
$$
z_i= weight_i * grad_i * （logits_i - labels_i）
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"> <colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr> </thead>
  <tbody>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>上游梯度输入，公式中的grad_i。</td>
      <td>FLOAT、FLOAT16、INT32、INT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>logits</td>
      <td>输入</td>
      <td>模型预测的logits值，公式中的logits_i。</td>
      <td>FLOAT、FLOAT16、INT32、INT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>labels</td>
      <td>输入</td>
      <td>真实标签值，公式中的labels_i。</td>
      <td>FLOAT、FLOAT16、INT32、INT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>输入</td>
      <td>样本权重，公式中的weight_i。该输入为必需输入。</td>
      <td>FLOAT、FLOAT16、INT32、INT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>z</td>
      <td>输出</td>
      <td>计算得到的梯度输出。</td>
      <td>FLOAT、FLOAT16、INT32、INT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>属性</td>
      <td>归约模式：0=none（无归约），1=sum（求和），2=mean（平均）。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    </tbody>
    </table>

## 约束说明

1. `logits`、`labels`、`weight` 和输出 `z` 的 shape 必须完全一致，不支持广播；这些 Tensor 的数据类型也必须一致，支持 FLOAT、FLOAT16、INT32 和 INT16。
2. 当 `reduction=0`（`none`）时，`grad` 的 shape 必须与 `logits` 一致；当 `reduction=1`（`sum`）或 `reduction=2`（`mean`）时，`grad` 必须为只含一个元素的标量 Tensor，该元素作为上游标量梯度。
3. `reduction` 仅支持 `0`（`none`）、`1`（`sum`）和 `2`（`mean`），默认值为 `0`。`mean` 模式按 `logits` 的元素总数进行缩放。
4. `weight` 为必需输入，不能省略。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_binary_cross_entropy_grad_v2.cpp](./examples/test_aclnn_binary_cross_entropy_grad_v2.cpp) | 通过[test_aclnn_binary_cross_entropy_grad_v2]接口方式调用BinaryCrossEntropyGrad算子。 |
