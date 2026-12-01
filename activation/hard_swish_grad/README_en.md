# HardSwishGrad

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     √    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>    |     √    |

## Function

- Operator function: Backpropagation of the HardSwish activation function, completing the gradient computation of the tensor self.
- Formula:

  $$
  out_{i} = gradOutput_{i} \times gradSelf_{i}
  $$

  The calculation formula of gradSelf is:

  $$
  gradSelf_{i} = \begin{cases}
  0, & self_{i} \lt -3, \\
  self_{i} / 3 + 0.5, & -3 \le self_{i} \le 3, \\
  1, & self_{i} \gt 3
  \end{cases}
  $$

## Parameters

  <table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>grad_output</td>
      <td>Input</td>
      <td>Supports empty tensors. Denotes the gradient of the forward output of the HardSwish activation function, gradOutput in the formula. Its shape and data type must be the same as those of self and grad_input, and its rank must be 0 to 8.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND, NCHW, NHWC</td>
    </tr>
    <tr>
      <td>self</td>
      <td>Input</td>
      <td>Supports empty tensors. Denotes the tensor used to compute the activation function, self in the formula. Its shape and data type must be the same as those of grad_output and grad_input, and its rank must be 0 to 8.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND, NCHW, NHWC</td>
    </tr>
    <tr>
      <td>grad_input</td>
      <td>Output</td>
      <td>Supports empty tensors. Denotes the gradient value of the HardSwish forward input, that is, the result after differentiating the input. Its shape and data type must be the same as those of grad_output and self, and its rank must be 0 to 8.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND, NCHW, NHWC</td>
    </tr>
  </tbody></table>

## Constraints

- The data types of grad_output, self, and grad_input must be the same. Only FLOAT, FLOAT16, and BFLOAT16 are supported.
- The shapes of grad_output, self, and grad_input must be exactly the same. Broadcasting is not supported.
- Inputs and outputs support ranks 0 to 8 and empty tensors.
- The aclnn interface supports ND, NCHW, and NHWC formats. The tensor formats must be the same within one invocation.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn interface | [test_aclnn_hard_swish_backward](examples/test_aclnn_hard_swish_backward.cpp) | Calls the HardSwishGrad operator through the [aclnnHardswishBackward](docs/aclnnHardswishBackward_en.md) interface. |
