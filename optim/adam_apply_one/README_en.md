# AdamApplyOne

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

- Operator function: completes the single-step computation and update of the Adam optimization algorithm for one parameter of the model (such as a weight).

- Formula:

$output0 = input0^2 \times mul3\_x + input1 \times mul2\_x$

$output1 = input2 \times mul0\_x + input0 \times mul1\_x$

$output2 = input3 - \frac{output1}{\sqrt{output0} + add2\_y} \times input4$

## Parameters

<table style="undefined;table-layout: fixed; width: 910px"><colgroup>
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
    <td>input0</td>
    <td>Input</td>
    <td>Gradient.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input1</td>
    <td>Input</td>
    <td>Second moment estimate (v_t).</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input2</td>
    <td>Input</td>
    <td>First moment estimate (m_t).</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input3</td>
    <td>Input</td>
    <td>Parameter to be updated.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input4</td>
    <td>Input</td>
    <td>Learning rate.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul0_x</td>
    <td>Input</td>
    <td>beta1, the first moment decay coefficient, in the range [0, 1].</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul1_x</td>
    <td>Input</td>
    <td>1 - beta1, in the range [0, 1].</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul2_x</td>
    <td>Input</td>
    <td>beta2, the second moment decay coefficient, in the range [0, 1].</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul3_x</td>
    <td>Input</td>
    <td>1 - beta2, in the range [0, 1].</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>add2_y</td>
    <td>Input</td>
    <td>Numerical stability term (epsilon).</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output0</td>
    <td>Output</td>
    <td>Updated second moment estimate.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output1</td>
    <td>Output</td>
    <td>Updated first moment estimate.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output2</td>
    <td>Output</td>
    <td>Updated parameter.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## Constraints

### Data Type Constraints
- All inputs and outputs must be of the same data type as input0 (one of FLOAT16, FLOAT32, or BFLOAT16). Mixed data types cause the operator to fail.

### Shape Constraints
- **Broadcast relationship**: all input shapes must be broadcastable to the corresponding output shapes. If not broadcastable, the operator fails.
- **Output shape derivation**:
  - output0 shape = broadcast(input0.shape, input1.shape)
  - output1 shape = broadcast(input0.shape, input2.shape)
  - output2 shape = broadcast(input2.shape, input3.shape)
- **Rank range**: supports ranks (number of dimensions) from 1 to 8.
- **Dimension value range**: each dimension size is in the range [1, INT32_MAX].
- **Dynamic shape**: supports -1 (unknown dimension size) and -2 (unknown rank).

### Empty Tensor and Scalar
- Empty tensors (zero elements, such as shape (0, 3)) and rank-0 scalar tensors are not supported; their behavior is undefined.
- Output shapes follow the broadcast derivation relationship above.

### Non-contiguous Tensor
- Supports non-contiguous input tensors (including views with storage offset, transpose, slice, non-unit stride, etc.).
- Output tensors are allocated independently and are not in-place (outputs do not share storage with inputs).

### Precision and Special Values
- **Precision paths**:
  - BFLOAT16: computed through FP32 intermediates and written back as BFLOAT16.
  - FLOAT16: computed entirely in FP16.
  - FLOAT32: computed entirely in FP32.
- **Special value behavior**:
  - NaN/Inf propagation: NaN/Inf in the input propagates to the output.
  - Division by zero: when sqrt(output0) + add2_y = 0, Inf is produced.
  - Negative square root: when output0 < 0, NaN is produced.

### Value Range Constraints
- **input1**: must be >= 0 (non-negative second moment estimate).
- **mul0_x, mul1_x, mul2_x, mul3_x**: in the range [0, 1] (beta coefficients).
- Violating the value range constraints results in undefined behavior; upper-layer frameworks are advised to validate before invocation.

### Invalid Input Handling
- **Non-broadcastable shape**: the operator fails.
- **Mixed or unsupported data types**: the operator fails.
- **Unsupported format**: the operator fails.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| GE graph mode | [test_geir_adam_apply_one](./examples/test_geir_adam_apply_one.cpp)   | Calls the AdamApplyOne operator by constructing a graph through the [operator IR](./op_graph/adam_apply_one_proto.h). This sample only demonstrates the invocation method and does not include precision comparison. |
