# SwishGrad

## 产品支持情况


| 产品                                                               | 是否支持 |
| ------------------------------------------------------------------ | :------: |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品                        |    √    |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件 |    √    |

## 功能说明

- 算子功能：计算swish的梯度。
- 计算公式：

$$
y = sigmoid(scale*x) + x*sigmoid'(scale*x)
$$
$$
sigmoid = sigmoid*(1 - sigmoid)
$$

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
      <td>grad</td>
      <td>输入</td>
      <td>待进行swishgrad计算的入参，公式中的grad。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0、FRACTAL_NZ</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待进行swishgrad计算的入参，公式中的x。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0、FRACTAL_NZ</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输入</td>
      <td>待进行swishgrad计算的入参，公式中的y。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0、FRACTAL_NZ</td>
    </tr>
    <tr>
      <td>grad_x</td>
      <td>输出</td>
      <td>待进行swishgrad计算的出参，公式中的grad_x。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0、FRACTAL_NZ</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明


| 调用方式  | 调用样例                                                    | 说明                                                                   |
| --------- | ----------------------------------------------------------- | ---------------------------------------------------------------------- |
| aclnn调用 | [test_aclnn_swish_grad](./examples/test_aclnn_swish_grad.cpp) | 通过[aclnnSwishGrad](./docs/aclnnSwishGrad.md)接口方式调用SwishGrad算子。 |
