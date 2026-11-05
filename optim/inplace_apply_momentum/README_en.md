# InplaceApplyMomentum

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term>| × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

> Note: InplaceApplyMomentum currently has the AICore information library configured only for the <term>Ascend 950PR&950DT products</term>. Other products are not adapted yet.

## Function

- Operator function: updates the variable "var" according to the momentum scheme. If use_nesterov=True is set, Nesterov momentum is used.

- Formula:

  $$
  accum = accum \times momentum + grad
  $$

  - If use_nesterov = True:

    $$
    var = var - (grad \times lr + accum \times momentum \times lr)
    $$

  - If use_nesterov = False:

    $$
    var = var - lr \times accum
    $$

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
    <td>Input</td>
    <td>Parameter tensor to be updated. It should come from Variable.</td>
    <td>FLOAT16, FLOAT, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>Input</td>
    <td>Gradient accumulation value. It should come from Variable. Its shape and dtype must be consistent with var.</td>
    <td>FLOAT16, FLOAT, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>Input</td>
    <td>Learning rate, a scalar (0-dimensional or with 1 element).</td>
    <td>FLOAT16, FLOAT, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad</td>
    <td>Input</td>
    <td>Gradient tensor. Its shape and dtype must be consistent with var.</td>
    <td>FLOAT16, FLOAT, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>momentum</td>
    <td>Input</td>
    <td>Momentum coefficient, a scalar (0-dimensional or with 1 element).</td>
    <td>FLOAT16, FLOAT, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>var</td>
    <td>Output</td>
    <td>Updated parameter tensor, sharing Device memory with input var.</td>
    <td>FLOAT16, FLOAT, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>Output</td>
    <td>Updated gradient accumulation value, sharing Device memory with input accum.</td>
    <td>FLOAT16, FLOAT, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_nesterov</td>
    <td>Attribute</td>
    <td><ul><li>Specifies whether to use Nesterov momentum.</li><li>The default value is False.</li></ul></td>
    <td>Bool</td>
    <td>-</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>Attribute</td>
    <td><ul><li>Specifies whether to use a lock mechanism to protect the update operation.</li><li>The default value is False.</li><li>The attribute is reserved for TensorFlow compatibility; the current implementation does not read it, and its value does not affect the computation result.</li></ul></td>
    <td>Bool</td>
    <td>-</td>
  </tr>
</tbody></table>

## Constraints

- var, accum, and grad must have the same data type and shape.
- lr and momentum are scalar tensors (0-dimensional or with 1 element), and their data type is consistent with var.
- Input tensors support 0 to 8 dimensions; inputs with more than 8 dimensions are rejected.
- The total number of elements of var, accum, and grad does not exceed 4294967295 (2^32-1).
- var, accum, and grad support empty tensors (total element count 0): no element computation is performed, and the output shape is consistent with the input.
- var, accum, and grad support non-contiguous tensor inputs; non-contiguous inputs are automatically converted to contiguous tensors by the framework before execution (the operator is not aware of the original strides).
- lr and momentum support any value representable by their data type (including ±Inf and NaN): the operator does not validate the value range, and special values propagate to all output elements involved in the computation according to IEEE 754 floating-point arithmetic rules.
- FP16/BF16 inputs have their intermediate computation uniformly promoted to FP32 and restored to the original data type before output.
- Dynamic-shape graph construction is supported: when the input shape contains -1 (unknown-dimension marker) or -2 (dynamic-rank marker), Host shape inference passes the markers through to the output shape as-is; actual shape constraints are validated at execution time against the bound real shapes.

## Error Behavior

The operator has no independently named error code. Illegal inputs are uniformly rejected with ge::GRAPH_FAILED plus an OP_LOGE log entry (log signatures for each scenario are listed in the table below). Error codes received by the caller at the framework layer are produced by GE wrapping and vary with the framework version (device-verified forms: GE graph construction mandatory-parameter check E80001, dynamic-compilation shape range check E80012, and Host/Tiling rejections surfacing as the generic failure code 4294967295 at the execution layer); they are not part of this operator's contract.

| Violation scenario | Rejection stage | Log signature |
|----------|----------|----------|
| Mandatory input missing | GE graph construction parameter check (E80001); Host inference null-check fallback | inputShapes[i] is nullptr!; input %s dtype %d not in supported set ... (missing input dtype is DT_UNDEFINED) |
| Input dimension count greater than 8 | Host InferShape / Tiling | input %s rank %zu exceeds max %zu; rank %zu exceeds max %u |
| Inconsistent shapes of var, accum, and grad | Host InferShape / Tiling | var/accum/grad shape mismatch |
| lr or momentum not a scalar (element count not equal to 1) | Host InferShape / Tiling | %s must be a scalar (element count %ld), got %ld; %s must be a scalar (shape_size=%ld), got %ld |
| dtype not in {FLOAT16, FLOAT, BFLOAT16} or inconsistent with var | Host InferDataType / Tiling | input %s dtype %d not in supported set {DT_FLOAT, DT_FLOAT16, DT_BF16}; input %s dtype %d mismatch with var dtype %d; unsupported dtype %d |
| Total element count of var, accum, and grad out of [0, 2^32-1] | Tiling | totalElements(%ld) out of range [0, %u] |
| Mandatory outputs var and accum not connected | Tiling | varOutShape/accumOutShape is nullptr! |

## Invocation Description

| Invocation method | Invocation sample | Description |
|----------|----------|------|
| Graph-mode invocation | [test_geir_inplace_apply_momentum](./examples/arch35/test_geir_inplace_apply_momentum.cpp) | Invokes the InplaceApplyMomentum operator through the [operator IR](./op_graph/inplace_apply_momentum_proto.h) graph construction method. |
| Graph-mode invocation (dynamic shape) | [test_geir_inplace_apply_momentum_dynamic](./examples/arch35/test_geir_inplace_apply_momentum_dynamic.cpp) | Constructs the graph with a dynamic shape (`-2`) and verifies the computation correctness under multiple actual shapes. |
