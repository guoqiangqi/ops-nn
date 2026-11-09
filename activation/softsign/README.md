# Softsign

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：完成 Softsign 激活函数计算，对输入张量的每个元素逐元素计算 softsign 值。
- 计算公式：

  $$
  y = \frac{x}{1 + |x|}
  $$

  其中 $x$ 为输入张量，$y$ 为输出张量。对有限输入，输出值域为 $(-1, 1)$；当输入绝对值大到 $1+|x|$ 按输入数据类型舍入后等于 $|x|$ 时，输出恰为 $\pm 1.0$；输入为 $\pm\infty$ 或 NaN 时，输出为 NaN。

- 数值特性：公式天然数值稳定，分母 $1 + |x| \geq 1$，无除零风险，无需 epsilon 保护。

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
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
    <td>公式中的输入 x，任意形状张量（含0维标量）。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>公式中的输出 y，shape 和 dtype 与输入 x 完全一致。有限输入下值域为 (-1, 1)；绝对值极大的有限输入（1+|x| 按输入数据类型舍入后等于 |x|）输出恰为 ±1.0；±Inf 或 NaN 输入输出为 NaN。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- 数据类型限制：仅支持FLOAT、FLOAT16、BFLOAT16，不支持DOUBLE。
- FP16/BF16精度说明：FP16和BF16类型在内部将输入Cast到FP32进行中间计算，再Cast回原始类型输出；其中分母 1+|x| 在FP32中计算后，先舍入回原始类型精度、再升回FP32参与除法，与TensorFlow按原始类型精度计算分母的语义对齐。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| ---- | ---- | ---- |
| 图模式调用 | [test_geir_softsign](./examples/arch35/test_geir_softsign.cpp) | 通过[算子IR](./op_graph/softsign_proto.h)构图方式调用Softsign算子。 |
