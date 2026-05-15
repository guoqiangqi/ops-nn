# AveragePoolingGrad

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品|√|

## 功能说明

- 算子功能：求average_pooling函数的梯度。

- 计算公式：

$$
dx = dy \times \frac{1}{kernelSize}
$$

其中：
- `dy`：上游梯度输入
- `dx`：梯度计算结果输出
- `kernelSize`：池化窗口面积 kH × kW（算子属性，默认 9 = 3×3）

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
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
    </tr></thead>
  <tbody>
    <tr>
      <td>dy</td>
      <td>输入</td>
      <td>前向传播的上游梯度输入。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dx</td>
      <td>输出</td>
      <td>梯度计算结果输出，shape与dy一致。</td>
      <td>fp32/fp16/bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>kernelSize</td>
      <td>属性</td>
      <td>池化窗口面积 kH × kW，默认值为9（对应3×3池化）。</td>
      <td>int64_t</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

1. 输入 `dy` 及输出 `dx` 的数据类型必须一致，支持 fp32、fp16。
2. 输出 `dx` 的 shape 与输入 `dy` 的 shape 一致。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_average_pooling_grad.cpp](./examples/test_aclnn_average_pooling_grad.cpp) | 通过[aclnnAveragePoolingGrad](./docs/aclnnAveragePoolingGrad.md)接口方式调用AveragePoolingGrad算子。 |
