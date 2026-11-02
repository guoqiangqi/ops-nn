# InplaceApplyAdagradDA

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
|:---|:---:|
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

- **Operator function**: Perform a single-step parameter update of the Adagrad Dual Averaging optimizer. The operator combines the adaptive learning rate mechanism of Adagrad with the sparsity-inducing property of Dual Averaging, and updates the model parameters and gradient accumulators **in place** based on the current gradient (inplace semantics). The computation semantics are aligned with the `tf.raw_ops.ApplyAdagradDA` API in TensorFlow.

- **Formula**:

  $$
  \begin{aligned}
  g_{out}   &= g_{acc} + grad \\
  gg_{out}  &= gg_{acc} + grad^2 \\
  T         &= float(global\_step) \\
  tmp       &= sign(g_{out}) \cdot \max(|g_{out}| - l1 \cdot T,\ 0) \quad &\text{if } l1 > 0 \\
  tmp       &= g_{out} \quad &\text{if } l1 \le 0 \\
  var_{out} &= \frac{-lr \cdot tmp}{l2 \cdot T \cdot lr + \sqrt{gg_{out}}}
  \end{aligned}
  $$

  Here `lr` is the learning rate, `l1` is the L1 regularization coefficient, `l2` is the L2 regularization coefficient, and `global_step` is the number of training steps. Sparse truncation is performed only when `l1 > 0`. NaN/Inf inputs are outside the numerical range guaranteed by this operator, and the propagation result depends on the semantics of the underlying vector instructions.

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
    <td>var</td>
    <td>Input / Output (inplace)</td>
    <td>Weight parameter to be updated, corresponding to var in the formula. The kernel updates it in place, and the single-output view of GE IR shares device memory with input var.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>gradient_accumulator</td>
    <td>Input (inplace update)</td>
    <td>Gradient accumulator, corresponding to g_acc in the formula. The shape/dtype must be the same as those of var. The kernel explicitly writes back to the input GM address.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>gradient_squared_accumulator</td>
    <td>Input (inplace update)</td>
    <td>Squared gradient accumulator, corresponding to gg_acc in the formula. The shape/dtype must be the same as those of var. The kernel explicitly writes back to the input GM address.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad</td>
    <td>Input</td>
    <td>Current gradient tensor, corresponding to grad in the formula. The shape/dtype must be the same as those of var.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>Input</td>
    <td>Learning rate, corresponding to lr in the formula. A 1-element scalar tensor with shape={1}, and its dtype must be the same as that of var.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>l1</td>
    <td>Input</td>
    <td>L1 regularization coefficient, corresponding to l1 in the formula. A 1-element scalar tensor with shape={1}, and its dtype must be the same as that of var.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>l2</td>
    <td>Input</td>
    <td>L2 regularization coefficient, corresponding to l2 in the formula. A 1-element scalar tensor with shape={1}, and its dtype must be the same as that of var.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>global_step</td>
    <td>Input</td>
    <td>Number of training steps, corresponding to global_step in the formula. A 1-element scalar tensor with shape={1}. Regardless of whether the other inputs are FLOAT or FLOAT16, INT32 and INT64 are supported.</td>
    <td>INT32, INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>Attribute</td>
    <td>Indicates whether to lock during the update. Default value: false. The current implementation does not support true, and an error is reported in the tiling phase when true is passed in.</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>var (output)</td>
    <td>Output</td>
    <td>Updated var tensor, which shares device memory with input var (inplace).</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>gradient_accumulator (output)</td>
    <td>Output</td>
    <td>Updated gradient accumulator tensor, which shares device memory with input gradient_accumulator (inplace).</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>gradient_squared_accumulator (output)</td>
    <td>Output</td>
    <td>Updated squared gradient accumulator tensor, which shares device memory with input gradient_squared_accumulator (inplace).</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
</tbody></table>

## Constraints

- The data types of var/gradient_accumulator/gradient_squared_accumulator/grad/lr/l1/l2 must be the same.
- The value of gradient_squared_accumulator should be non-negative (it participates in the sqrt computation).
- The values of lr/l2/global_step should be positive.
- 0D to 8D ND inputs are supported, and dynamic shapes are supported.

## Invocation Description

| Invocation method | Invocation sample | Description |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| Graph mode | [test_geir_inplace_apply_adagrad_da](./examples/arch35/test_geir_inplace_apply_adagrad_da.cpp) | Invoke the InplaceApplyAdagradDA operator through graph construction using the [operator IR](./op_graph/inplace_apply_adagrad_da_proto.h). |
