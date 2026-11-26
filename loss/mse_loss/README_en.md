# MseLoss

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     √    |
|  <term>Atlas training products</term>    |     √    |

## Function

- Operator function: Computes the mean squared error between each element of the input and the target.

- Formula:

  When `reduction` is `none`:

  $$
    \ell(x, y) = L = \{l_1,\dots,l_N\}^\top, \quad
    l_n = \left( x_n - y_n \right)^2,
  $$

  where `x` is predict, `y` is label, and `N` is the number of elements. If `reduction` is not `none`, then:

  $$
    \ell(x, y) =
    \begin{cases}
        \operatorname{mean}(L), &  \text{if reduction} = \text{'mean';}\\
        \operatorname{sum}(L),  &  \text{if reduction} = \text{'sum'.}
    \end{cases}
  $$

## Parameters

<table style="table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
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
      <td>predict</td>
      <td>Input</td>
      <td>Input x in the formula, representing the predicted value.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>label</td>
      <td>Input</td>
      <td>Input y in the formula, representing the target value.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output ℓ(x,y) in the formula. When reduction is none, the shape is the same as that of predict; when reduction is mean or sum, it is a 0-dimensional scalar.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>Optional attribute</td>
      <td>Specifies the reduction to apply to the output. The value can be none, mean, or sum, and the default value is "mean". none indicates that no reduction is applied, mean indicates that the sum of the output is divided by the number of elements in the output, and sum indicates that the output is summed.</td>
      <td>String</td>
      <td>-</td>
    </tr>
  </tbody></table>

- <term>Atlas inference products</term>, <term>Atlas training products</term>: BFLOAT16 is not supported by the aclnn APIs.

## Constraints

- The data types of predict and label must comply with the data type derivation rules.
- In GE graph mode, the shapes of predict and label must be exactly the same; the aclnn APIs allow the shapes of predict and label to comply with the broadcast relationship.
- The input dimension cannot exceed 8.
- When reduction is mean or sum, the output y is a 0-dimensional scalar.
- Empty tensor: in GE graph mode, an empty-tensor predict or label with reduction set to none is not supported (compilation fails with "elewiseTiling dim can not be 0"); for the aclnnMseLoss API, when the input is an empty tensor, the output is NaN if reduction is mean, 0 if reduction is sum, and writing out a valid result is not guaranteed if reduction is none (known issue under tracking); the aclnnMseLossOut API returns success without performing computation when the input is an empty tensor, and out keeps its original value.
- FP16 and BF16 inputs are promoted to FP32 for computation inside the operator and then written back as the output data type; for the output semantics of non-finite inputs such as inf, refer to the constraints in the aclnn API documentation.

## Invocation Description

| Invocation method | Sample code | Description |
|--------------|--------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_mse_loss](./examples/arch35/test_aclnn_mse_loss.cpp) | Invokes the MseLoss operator through the [aclnnMseLoss](./docs/aclnnMseLoss_en.md) interface. |
| aclnn API | [test_aclnn_mse_loss_out](./examples/arch35/test_aclnn_mse_loss_out.cpp) | Invokes the MseLoss operator through the [aclnnMseLossOut](./docs/aclnnMseLossOut_en.md) interface. |
| GE graph mode | - | Invokes the MseLoss operator by building a graph with the [operator IR](./op_graph/mse_loss_proto.h). |
