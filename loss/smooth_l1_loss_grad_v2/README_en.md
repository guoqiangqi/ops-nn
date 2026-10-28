# SmoothL1LossBackward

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

- Operator function: computes the backpropagation of the [aclnnSmoothL1Loss](../smooth_l1_loss_v2/docs/aclnnSmoothL1Loss_en.md) API.
- Formula:

  The backpropagation of SmoothL1Loss can be computed by differentiation. For the first case of SmoothL1Loss, that is, |x-y|<beta, the derivative is:
  $$
  \frac{\partial SmoothL1Loss(x,y)}{\partial x} = \frac{x-y}{beta}
  $$

  For the second case of SmoothL1Loss, that is, |x-y|≥beta, the derivative is:
  $$
  \frac{\partial SmoothL1Loss(x,y)}{\partial x} = sign(x - y)
  $$

  where x is self, y is target; beta is the threshold that switches between the L1 and L2 losses (corresponding to the operator attribute sigma), and it must be non-negative. sign(x) denotes the sign function of x, that is:
  $$
  sign(x) =\begin{cases}
  1,& if　x>0 \\
  0,& if　x=0 \\
  -1,& if　x<0
  \end{cases}
  $$

## Parameters

<table style="table-layout: auto; width: 100%">
  <thead>
    <tr>
      <th style="white-space: nowrap">Parameter</th>
      <th style="white-space: nowrap">Input/Output/Attribute</th>
      <th style="white-space: nowrap">Description</th>
      <th style="white-space: nowrap">Data Type</th>
      <th style="white-space: nowrap">Format</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>gradOut</td>
      <td>Input</td>
      <td>Incoming gradient, the `SmoothL1Loss` in the formula, an aclTensor on the Device side. The shape must satisfy the <a href="../../docs/en/context/broadcast_relationship.md">broadcast relationship</a> with self and target; the data type must satisfy the data type deduction rules with the data types of self and target (see <a href="../../docs/en/context/deduction_relationship.md">mutual deduction relationship</a>); <a href="../../docs/en/context/non_contiguous_tensor.md">non-contiguous tensors</a> are supported.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>self</td>
      <td>Input</td>
      <td>The `x` in the formula, an aclTensor on the Device side. The shape must satisfy the <a href="../../docs/en/context/broadcast_relationship.md">broadcast relationship</a> with gradOut and target; the data type must satisfy the data type deduction rules with the data types of gradOut and target (see <a href="../../docs/en/context/deduction_relationship.md">mutual deduction relationship</a>); <a href="../../docs/en/context/non_contiguous_tensor.md">non-contiguous tensors</a> are supported.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>Input</td>
      <td>The `y` in the formula, an aclTensor on the Device side. The shape must satisfy the <a href="../../docs/en/context/broadcast_relationship.md">broadcast relationship</a> with gradOut and self; the data type must satisfy the data type deduction rules with the data types of gradOut and self (see <a href="../../docs/en/context/deduction_relationship.md">mutual deduction relationship</a>); <a href="../../docs/en/context/non_contiguous_tensor.md">non-contiguous tensors</a> are supported.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>Input</td>
      <td>Computation attribute that specifies the reduction applied to the output, an integer on the Host side. Supported values: 0('none') | 1('mean') | 2('sum'). 'none' means no reduction is applied, 'mean' means the sum of the output is divided by the number of elements in the output, and 'sum' means the output is summed.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>Input</td>
      <td>Computation attribute that specifies the value at which the loss changes between L1 and L2, i.e., the threshold beta in the formula (corresponding to the operator attribute sigma). The value must be non-negative.</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradInput</td>
      <td>Output</td>
      <td>Computation output. The shape is the <a href="../../docs/en/context/broadcast_relationship.md">broadcast result</a> of gradOut, self, and target (the backward output of this operator is not reduced by reduction); <a href="../../docs/en/context/non_contiguous_tensor.md">non-contiguous tensors</a> are supported.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Ascend 950PR&950DT products</term>: BFLOAT16, FLOAT16, and FLOAT32 are supported.

## Constraints

- Empty tensor:
    - aclnn API path: when any input (gradOut, self, or target) is an empty tensor, aclnnSmoothL1LossBackwardGetWorkspaceSize returns success directly with workspaceSize being 0, and no computation is performed.
    - When reduction is 'mean' and predict (self) is an empty tensor, the operator reports an invalid-input error internally.
    - GEIR/kernel direct-invocation path: zero-length inputs are rejected at the tiling stage (with an error message like "The 0 input's dim index(0) must be a positive number"), which is a layered behavior difference from the aclnn API path.
- Dynamic shape and dynamic rank:
    - The operator definition enables dynamic compilation, dynamic rank, and dynamic shape capabilities; the host inference stage accepts unknown-dimension markers (-1/-2).
    - The tiling stage requires every dimension to be a positive number; inputs whose dimensions are less than or equal to 0 after concretization are rejected.
- Rank upper bound: the rank of each input/output tensor is at most 8; rank-0 scalar inputs are normalized as {1}.
- Data format: only ND is supported.
- Precision and special values:
    - FLOAT16 and BFLOAT16 inputs are promoted to FLOAT32 for computation inside the operator and written back as the output data type.
    - When the input contains NaN/Inf, the output propagates according to floating-point semantics.
    - When beta (sigma) is 0, the current implementation outputs NaN in the |x-y| < beta segment. This is a known defect (to be fixed separately) and is recorded here as-is; it is not a usage commitment.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_smooth_l1_loss_backward.cpp](examples/arch35/test_aclnn_smooth_l1_loss_backward.cpp) | Invokes the SmoothL1LossBackward operator through the [aclnnSmoothL1LossBackward](docs/aclnnSmoothL1LossBackward_en.md) API. |
