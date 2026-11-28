# SoftmaxCrossEntropyWithLogits

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     √    |
|  <term>Atlas training products</term>    |     √    |

## Function

- Description: computes the cross entropy loss of softmax and cross entropy, and provides the backward gradient of the input logits.
- Formula:

  $$
  \text{loss} = - \sum_i y_i \cdot \log(\text{softmax}(x_i))
  $$

$$
\text{backprop} = \text{softmax}(x_i) - y_i
$$

Here $x_i$ corresponds to the input features, and $y_i$ corresponds to the input labels.

## Parameters

<table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr></thead>
  <tbody>
      <tr>
      <td>features</td>
      <td>Input</td>
      <td>Output logits of the model, that is, x_i in the formula. For the aclnn API, the shape is 2D [N, C]. In GE graph mode (Graph Engine), 2D and 4D are supported.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>labels</td>
      <td>Input</td>
      <td>Input labels, that is, y_i in the formula. The data type is the same as that of features. For the aclnn API, the shape must be exactly the same as that of features. In GE graph mode, the shape is the same as that of features, or one side of a corresponding dim is 1 for broadcasting.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>loss</td>
      <td>Output</td>
      <td>Cross entropy loss of softmax and cross entropy, that is, loss in the formula. For the aclnn API and for 2D inputs in GE graph mode, the shape is 1D [N]. For 4D inputs in GE graph mode, the shape is 4D [d0, 1, d2, d3], with the class dim d1 reduced and set to 1.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>backprop</td>
      <td>Output</td>
      <td>Backward gradient of the input logits, that is, backprop in the formula. For the aclnn API, the shape is the same as that of features. In GE graph mode, the shape is the broadcast result of features and labels.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
  </table>

## Constraints

- aclnn API: features and labels must both be 2D ([N, C]) and have exactly the same shape; otherwise, error code 161002 is returned.
- GE graph mode: 2D and 4D inputs are supported. features and labels are broadcast when the sizes of a corresponding dim are equal or one of them is 1. Shape inference accepts only the (2, 2), (2, 1), (1, 2), and (4, 4) rank combinations of features and labels; any other combination (including a rank greater than 4, or shapes that do not meet the broadcast rule) fails shape inference.
- Execution support: shape inference for 4D inputs in GE graph mode currently has no matching execution-side implementation. DT_DOUBLE declared in the operator IR also has no matching execution-side implementation. The data types that can actually be executed are FLOAT, FLOAT16, and BFLOAT16.
- Empty input: when features is an empty Tensor (zero elements), the SoftmaxCrossEntropyWithLogits computation is skipped and the aclnn API returns success. When the shape is [N, 0] and N is greater than 0, all N elements of loss are set to 0 and backprop is an empty Tensor. When N is 0, both loss and backprop are empty Tensors.
- Dynamic shape: in GE graph mode, 2D inputs may use -1 to mark an unknown dim. An unknown dim does not take part in broadcast validation, and the corresponding dim in the inference result is also -1. Dynamic shape is not supported for 4D inputs.
- Data format: only ND is supported.

## Invocation Description

  | Invocation method   | Sample code           | Description                                         |
  | ---------------- | --------------------------- | --------------------------------------------------- |
  | aclnn API | [test_aclnn_softmax_cross_entropy_with_logits](examples/test_aclnn_softmax_cross_entropy_with_logits.cpp) | Calls the SoftmaxCrossEntropyWithLogits operator through the [aclnnSoftmaxCrossEntropyWithLogits](docs/aclnnSoftmaxCrossEntropyWithLogits_en.md) interface. |
  | GE graph mode | - | Calls the SoftmaxCrossEntropyWithLogits operator by constructing a graph through the [operator IR](op_graph/softmax_cross_entropy_with_logits_proto.h). |
