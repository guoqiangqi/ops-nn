# InplaceApplyAddSign

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

InplaceApplyAddSign is an equivalent implementation of TensorFlow `ResourceApplyAddSign` on Ascend and belongs to the training optimizer operator family. The operator updates the trainable variable var and the first momentum m using the AddSign algorithm. In each training step, the operator computes an adaptive step size based on sign consistency with the current gradient grad, updates var and m, and returns the updated values through the outputs var and m. The operator applies to training scenarios that use the AddSign optimizer, such as CV, NLP, recommendation systems, and generative models.

Formula:

$$
m_{out} = beta \times m + (1 - beta) \times grad
$$

$$
var_{out} = var - lr \times (alpha + sign\_decay \times sign(grad) \times sign(m_{out})) \times grad
$$

Here `sign(x)` is the sign function: +1 when x>0, -1 when x<0, 0 when x==0, and 0 for NaN inputs, consistent with the Ascend device-side sign implementation. The updated var and m are returned through the outputs. lr, alpha, sign_decay, and beta are scalar inputs (shape () or (1,)) and participate in the computation as scalar values.

## Parameters

<table style="table-layout: fixed; width: 1500px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 600px">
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
</tr>
</thead>
<tbody>
<tr>
<td>var</td>
<td>Input</td>
<td>Trainable variable to be updated, corresponding to var in the formula. Non-contiguous tensor inputs are automatically converted to contiguous tensors by the framework before execution.</td>
<td>BFLOAT16, FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>m</td>
<td>Input</td>
<td>First momentum buffer, corresponding to m in the formula. Non-contiguous tensor inputs are automatically converted to contiguous tensors by the framework before execution.</td>
<td>BFLOAT16, FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>lr</td>
<td>Input</td>
<td>Learning rate, corresponding to lr in the formula. Scalar input with shape () or (1,). Non-contiguous tensor inputs are automatically converted to contiguous tensors by the framework before execution.</td>
<td>BFLOAT16, FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>alpha</td>
<td>Input</td>
<td>Baseline increment of the step size, corresponding to alpha in the formula. Scalar input with shape () or (1,). Non-contiguous tensor inputs are automatically converted to contiguous tensors by the framework before execution.</td>
<td>BFLOAT16, FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>sign_decay</td>
<td>Input</td>
<td>Decay weight of sign consistency, corresponding to sign_decay in the formula. Scalar input with shape () or (1,). Non-contiguous tensor inputs are automatically converted to contiguous tensors by the framework before execution.</td>
<td>BFLOAT16, FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>beta</td>
<td>Input</td>
<td>Momentum decay coefficient, corresponding to beta in the formula. Scalar input with shape () or (1,). Non-contiguous tensor inputs are automatically converted to contiguous tensors by the framework before execution.</td>
<td>BFLOAT16, FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>grad</td>
<td>Input</td>
<td>Gradient of the current step, corresponding to grad in the formula. Non-contiguous tensor inputs are automatically converted to contiguous tensors by the framework before execution.</td>
<td>BFLOAT16, FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>use_locking</td>
<td>Optional attribute</td>
<td>Indicates whether to lock the update of var and m. Default value: false. In Ascend single-operator execution mode, true and false behave in the same way.</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>var</td>
<td>Output</td>
<td>Updated trainable variable, corresponding to var_out in the formula, with the same shape and data type as the input var.</td>
<td>BFLOAT16, FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>m</td>
<td>Output</td>
<td>Updated first momentum, corresponding to m_out in the formula, with the same shape and data type as the input m.</td>
<td>BFLOAT16, FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
</tbody>
</table>

## Constraints

- In Ascend single-operator execution mode, the use_locking attribute behaves in the same way for true and false. It is used only to align the API with TensorFlow.
- The three tensor inputs var, m, and grad must have the same shape and data type.
- lr, alpha, sign_decay, and beta must be scalars with the same data type as var: both rank=0 scalars and scalar tensors with shape (1,) are accepted.
- The dimension range of tensor inputs is 0D to 8D.
- The total number of elements in var must not exceed 4294967295 (2^32-1); otherwise the operator rejects execution.
- Empty tensors with zero elements are supported for var, m, and grad; in this case the operator returns directly without updating any element.
- Dynamic shape construction is supported: unknown dimensions are marked with -1 and unknown rank with (-2,); the unknown markers are propagated to the outputs as-is at graph construction time, and inputs whose bound shapes still contain unresolved negative dimensions are rejected by the operator.
- The updated values are returned through the outputs var and m; an output can be bound to the same device memory as its corresponding input, in which case the update is equivalent to an in-place update.
- FLOAT16 and BFLOAT16 inputs are promoted to FLOAT32 for internal computation, and the results are cast back to the original data type using the IEEE 754 round-to-nearest-even (RNE) rule.
- Inputs that violate the preceding constraints are rejected during graph construction or compilation.

## Invocation Description

| Invocation method | Invocation sample | Description |
|----------|----------|------|
| Graph-mode invocation | [test_geir_inplace_apply_add_sign](./examples/arch35/test_geir_inplace_apply_add_sign.cpp) | Invoke the InplaceApplyAddSign operator through graph construction using the [operator IR](./op_graph/inplace_apply_add_sign_proto.h). Static shape scenarios are covered. |
