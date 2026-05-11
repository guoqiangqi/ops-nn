# AvgPoolGrad

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
|Ascend 950PR/Ascend 950DT|√|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|√|
|Atlas 200I/500 A2推理产品|×|
|Atlas 推理系列产品|√|
|Atlas 训练系列产品|√|
## 功能说明

- 算子功能：平均池化算子的反向传播，计算平均池化正向传播的输入梯度。
- 计算公式：
  输入input（$N,C,H,W$）、输出out（$N,C,H_{out},W_{out}$）、 原始输入的形状（$N,C,H_{orig},W_{orig}$）和池化步长（$strides$）、池化窗口大小($kH,kW$)的关系是
  以下是将池化/卷积输出形状的计算关系
  1. **VALID 填充**（无填充）

  $$
  H_{\text{out}} = \left\lceil \frac{H_{\text{in}} - k_h + 1}{s_h} \right\rceil
  $$

  $$
  W_{\text{out}} = \left\lceil \frac{W_{\text{in}} - k_w + 1}{s_w} \right\rceil
  $$

  2. **SAME 填充**（输出尺寸由步长决定）

  $$
  H_{\text{out}} = \left\lceil \frac{H_{\text{in}}}{s_h} \right\rceil
  $$

  $$
  W_{\text{out}} = \left\lceil \frac{W_{\text{in}}}{s_w} \right\rceil
  $$


## 参数说明

<table style="undefined;table-layout: fixed; width: 1250px"><colgroup>
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 500px">
  <col style="width: 250px">
  <col style="width: 200px">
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
      <td>x</td>
      <td>输入</td>
      <td>输入tensor，公式中的input</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>orig_input_shape</td>
      <td>输入</td>
      <td>原始输入的形状，公式中的`origInputShape`</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出tensor，公式中的output, 形状等于orig_input_shape</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>属性</td>
      <td>表示池化窗口大小，公式中的`kernelSize`。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>属性</td>
      <td>表示池化操作的步长，公式中的`stride`。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding</td>
      <td>属性</td>
      <td>表示算子填充模式，可选值为`SAME`或`VALID`。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>可选属性</td>
      <td>表示输入的数据类型，默认为NHWC</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

无。

## 调用说明

无。
