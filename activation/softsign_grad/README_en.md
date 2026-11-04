# SoftsignGrad

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT Series</term>   |     √    |
|  <term>Atlas A3 Series</term>   |     ×    |
|  <term>Atlas A2 Series</term>     |     ×    |
|  <term>Atlas 200I/500 A2 Inference</term>    |     ×    |
|  <term>Atlas Inference Series</term>     |     ×    |
|  <term>Atlas Training Series</term>    |     ×    |

## Function Description

- Operator function: Computes the backward gradient of the Softsign activation function. Given upstream gradients and forward input features, calculates the output gradient element-wise.
- Formula:

  $$
  output_i = \frac{gradients_i}{(1 + |features_i|)^2}
  $$

  where:
  - gradients: upstream gradient tensor
  - features: input feature tensor of the Softsign forward function
  - output: computed gradient output tensor

## Parameters

<table style="table-layout: auto; width: 100%">
  <thead>
    <tr>
      <th style="white-space: nowrap">Parameter</th>
      <th style="white-space: nowrap">Input/Output</th>
      <th style="white-space: nowrap">Description</th>
      <th style="white-space: nowrap">Data Type</th>
      <th style="white-space: nowrap">Format</th>
      <th style="white-space: nowrap">Non-contiguous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>gradients</td>
      <td>Input</td>
      <td>Upstream gradient tensor, corresponding to gradients in the formula. Supports 0-8 dimensional tensors, dynamic shapes, and empty tensors. Shape must be exactly the same as features.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>×</td>
    </tr>
    <tr>
      <td>features</td>
      <td>Input</td>
      <td>Input feature tensor of the Softsign forward function, corresponding to features in the formula. Supports 0-8 dimensional tensors, dynamic shapes, and empty tensors. Shape must be exactly the same as gradients.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>×</td>
    </tr>
    <tr>
      <td>output</td>
      <td>Output</td>
      <td>Computed gradient output tensor, corresponding to output in the formula. Shape is the same as the inputs; data type is consistent with the inputs.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>×</td>
    </tr>
  </tbody></table>

## Constraints

- The data types of gradients and features must be identical, and only FLOAT, FLOAT16, BFLOAT16 are supported.
- The shapes of gradients and features must be exactly the same; broadcasting is not supported.
- Non-contiguous tensors (transposed, sliced views with strides, etc.) are not supported. The current version does not guarantee explicit interception or automatic conversion of non-contiguous inputs; callers should ensure contiguous dense-layout tensors are passed in.
- Only 0-8 dimensional tensors are supported. Dimension count, format (ND only), and dtype violations are rejected at graph compilation/tiling stage (kernel is not executed).
- FP16/BF16 inputs are internally promoted to FP32 for computation; results are converted back to the original precision.

## Usage

| Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph Mode  | [test_geir_softsign_grad.cpp](examples/test_geir_softsign_grad.cpp) | Invoke the [SoftsignGrad operator](op_graph/softsign_grad_proto.h) via graph mode. |
