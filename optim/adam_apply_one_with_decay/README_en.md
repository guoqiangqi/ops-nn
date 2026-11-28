# AdamApplyOneWithDecay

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

- Operator function: Performs the single-step computation and update of the Adam optimization algorithm for one parameter (such as a weight) in the model.

- Formula:

$output_0 = input_0^2 \times mul_3\_x + input_1 \times mul_2\_x$

$output_1 = input_2 \times mul_0\_x + input_0 \times mul_1\_x$

$output_2 = input_3 - ((\frac{output_1}{\sqrt(output_0) + add_2\_y}) + input_3 \times mul_4\_x) \times input_4$

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
<col style="width: 100px">
<col style="width: 150px">
<col style="width: 280px">
<col style="width: 330px">
<col style="width: 120px">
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
    <td>Second moment.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input2</td>
    <td>Input</td>
    <td>First moment.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input3</td>
    <td>Input</td>
    <td>Parameters to be updated (such as weights).</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input4</td>
    <td>Input</td>
    <td>Learning rate. Must be greater than 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul0_x</td>
    <td>Input</td>
    <td>beta1 coefficient. Must be greater than 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul1_x</td>
    <td>Input</td>
    <td>1-beta1 coefficient. Value range: [0, 1].</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul2_x</td>
    <td>Input</td>
    <td>beta2 coefficient. Must be greater than 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul3_x</td>
    <td>Input</td>
    <td>1-beta2 coefficient. Value range: [0, 1].</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul4_x</td>
    <td>Input</td>
    <td>Weight decay coefficient. Must be greater than or equal to 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>add2_y</td>
    <td>Input</td>
    <td>Constant term (epsilon) used to improve numerical stability. Must be greater than 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output0</td>
    <td>Output</td>
    <td>Updated second moment.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output1</td>
    <td>Output</td>
    <td>Updated first moment.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output2</td>
    <td>Output</td>
    <td>Updated parameters.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## Constraints

### Shape constraints
- Empty tensors are not allowed for any input (any dimension of the shape is 0).
- The shapes of the first four inputs (input0, input1, input2, and input3) must satisfy the NumPy broadcast rules.
- All output shapes are the same as the broadcast shape of the first four inputs.
- Supported rank range: 0 to 8.
- Dynamic shape markers: -1 is merged into the actual dimension by InferShape, and -2 is propagated. The tiling stage rejects shapes containing -1 or -2.

### Data type constraints
- All inputs and outputs must have the same data type. Supported types: BFLOAT16, FLOAT16, and FLOAT.
- For FLOAT16 and BFLOAT16, the internal computation uses FLOAT32 precision, and the final result is converted back to the input type.

### Value constraints
- input4 (learning rate): must be greater than 0.
- mul0_x (beta1): must be greater than 0.
- mul1_x (1-beta1): must be in the range [0, 1].
- mul2_x (beta2): must be greater than 0.
- mul3_x (1-beta2): must be in the range [0, 1].
- mul4_x (weight decay): must be greater than or equal to 0.
- add2_y (numerical stability term): must be greater than 0.

### Other constraints
- Non-contiguous memory layout: the operator handles non-contiguous layouts internally.
- Scalar hyperparameters (input4 to add2_y) can be non-0-dimensional tensors (such as a 1-D tensor with one element), which are broadcast.
- NaN/Inf handling: the operator does not perform special processing, and the output is determined by the hardware computation behavior.

### Exception scenarios
- When the preceding constraints are violated, the operator returns an error code.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| Graph-mode invocation | [test_geir_adam_apply_one_with_decay](./examples/test_geir_adam_apply_one_with_decay.cpp)   | Calls the AdamApplyOneWithDecay operator by building a graph with the [operator IR](./op_graph/adam_apply_one_with_decay_proto.h). |
