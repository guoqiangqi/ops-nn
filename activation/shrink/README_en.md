# Shrink

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     √    |
|  <term>Atlas inference products</term>     |     √    |
|  <term>Atlas training products</term>    |     √    |

## Function

- **Operator function**: performs a non-linear shrink transformation on the input tensor, and maps elements to three regions (positive region, negative region, and dead zone) according to the relationship between the input value and the threshold `lambd`. It is often used for weight regularization in sparsified model inference and training.

- **Formula**:

  $$
  out_i=\begin{cases}
  self_i-bias, & self_i > lambd \\
  self_i+bias, & self_i < -lambd \\
  0, & -lambd \leq self_i \leq lambd
  \end{cases}
  $$

  Here, `lambd` is the threshold parameter (default 0.5), and `bias` is the offset parameter (default 0.0). When `lambd < 0`, it is internally clamped to 0.

## Parameters

<table style="table-layout: fixed; width: 1500px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 300px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
  <tr>
    <th>Parameter name</th>
    <th>Input/Output/Attribute</th>
    <th>Description</th>
    <th>Data type</th>
    <th>Data format</th>
  </tr></thead>
<tbody>
  <tr>
    <td>input_x</td>
    <td>Input</td>
    <td>Input tensor, corresponding to self in the formula. The region of each element is determined by comparing the element value with lambd.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lambd</td>
    <td>Attribute</td>
    <td>Threshold parameter, corresponding to lambd in the formula. When self_i>lambd, the element enters the positive region; when self_i&lt;-lambd, the element enters the negative region. The default value is 0.5. When lambd&lt;0, it is internally clamped to 0.</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>bias</td>
    <td>Attribute</td>
    <td>Offset parameter, corresponding to bias in the formula. bias is subtracted in the positive region and added in the negative region. The default value is 0.0.</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>output_y</td>
    <td>Output</td>
    <td>Output tensor, corresponding to out in the formula. Its dtype and shape are exactly the same as those of input_x.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
</tbody></table>

## Constraints

None

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_shrink](./examples/test_aclnn_shrink.cpp) | Invokes the Shrink operator through the [aclnnShrink](./docs/aclnnShrink_en.md) interface. |
| Graph-mode invocation | - | Invokes the Shrink operator through graph construction with the [operator IR](./op_graph/shrink_proto.h). |
