# FusedBiasLeakyRelu

English | [简体中文](./README.md)

## Applicable Products

| Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     √    |
|  <term>Atlas inference products</term>    |     √    |
|  <term>Atlas training products</term>    |     √    |

## Function

- Description: adds the bias to the input tensor x and then applies the LeakyReLU activation function with a scale factor.
- Formula:

  $$
  FusedBiasLeakyRelu(x, bias) =
  \begin{cases}
  (x + bias) \ast scale, \quad x + bias \geq 0\\
  (x + bias) \ast negative\_slope \ast scale, \quad x + bias < 0
  \end{cases}
  $$

## Parameters

<table style="table-layout: fixed; width: 1300px"><colgroup>
<col style="width: 160px">
<col style="width: 160px">
<col style="width: 520px">
<col style="width: 260px">
<col style="width: 200px">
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
    <td>x</td>
    <td>Input</td>
    <td>Represents the input data tensor of FusedBiasLeakyRelu, that is, x in the formula. Supports empty tensors. Non-contiguous tensor inputs are automatically converted to contiguous tensors by the framework before execution.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
    <tr>
    <td>bias</td>
    <td>Input</td>
    <td>Represents the bias tensor, that is, bias in the formula. Its shape is identical to that of x dimension by dimension after left-padding leading 1 dims, and broadcasting is not supported. Non-contiguous tensor inputs are automatically converted to contiguous tensors by the framework before execution.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>Output</td>
    <td>Represents the output tensor of FusedBiasLeakyRelu, that is, y in the formula. Its shape and data type are the same as those of x.</td>
    <td>FLOAT16, FLOAT</td>
    <td>ND</td>
  </tr>
    <tr>
    <td>negative_slope</td>
    <td>Optional attribute</td>
    <td>Slope coefficient of the negative half-axis of LeakyReLU, that is, negative_slope in the formula. A float optional attribute whose default value is 0.2. The value range is any value representable by float32 (including non-finite values).</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
    <tr>
    <td>scale</td>
    <td>Optional attribute</td>
    <td>Scale factor, that is, scale in the formula. A float optional attribute whose default value is 1.414213562373 (that is, √2). The value range is any value representable by float32 (including non-finite values).</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
</tbody>
</table>

## Constraints

- The data types (dtypes) of x, bias, and y must be consistent, and only FLOAT16 and FLOAT are supported (the Tiling side checks the dtypes of x, bias, and y against a whitelist and for consistency).
- The shapes of x and bias must satisfy the alignment relation described in the parameter table row for bias, and broadcasting is not supported (for example, x=[4,5] and bias=[1,4,5] is executable). The Tiling side checks shape consistency.
- negative_slope and scale are float optional attributes. When they are not set, the Tiling side dispatches with the default values.
- negative_slope and scale are not validated against a value range. When negative_slope is ±Inf and x+bias=0, the output is computed by the formula y=(x+bias)×scale (the output is 0 when scale is a finite value).
- Tensors support up to 8 dimensions, and rank 0 (scalar) inputs are supported (the Tiling side checks the number of dimensions, and scalars are processed as single elements).
- Empty tensors are supported (with 0 elements, the Tiling side returns directly, and the kernel starts with one no-op core and returns immediately without any computation).
- For FLOAT16 inputs, the operator converts them to FLOAT32 for internal computation, and rounds the result away from zero when storing it back to FLOAT16 (round half away from zero: a value exactly halfway between two adjacent representable values is rounded to the one farther from zero). IEEE 754 subnormal numbers are supported for both input and output.
- The total number of tensor elements (the product of all dimensions) must be representable by int64; otherwise, the operator rejects execution on the Tiling side.

## Error Codes

The operator validates the preceding constraints and rejects execution with the following error codes upon validation failure:

| Error code | Trigger condition |
| --- | --- |
| EZ0019 | The data type of x, bias, or y is not in the supported list (FLOAT16, FLOAT) (Tiling-side check; x and bias are also checked during the graph-compilation inference stage). |
| EZ0012 | The number of dimensions of x or bias exceeds the upper limit of 8 (Tiling-side and graph-compilation inference-stage checks). |
| EZ0010 | The shape of bias is not identical to that of x after left-padding leading 1 dims, or the shape of y is not identical to that of x (Tiling-side and InferShape checks during the graph-compilation inference stage). |
| EZ0021 | The data type of bias or y is not consistent with that of x (Tiling-side and InferDataType checks during the graph-compilation inference stage). |
| EZ0015 | The total number of tensor elements exceeds the int64 range (Tiling-side check). |

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| Graph-mode (GEIR) invocation | [test_geir_fused_bias_leaky_relu](./examples/arch35/test_geir_fused_bias_leaky_relu.cpp) | Invokes the FusedBiasLeakyRelu operator in GE IR graph mode (REG_OP registration) through the [operator IR](./op_graph/fused_bias_leaky_relu_proto.h). |
| Graph-mode (GEIR) dynamic shape invocation | [test_geir_fused_bias_leaky_relu_dynamic](./examples/arch35/test_geir_fused_bias_leaky_relu_dynamic.cpp) | Invokes the FusedBiasLeakyRelu operator in GE IR graph mode (REG_OP registration) through the [operator IR](./op_graph/fused_bias_leaky_relu_proto.h), covering the two dynamic scenarios: -1 unknown dimension and -2 unknown rank. |

To compile and run the samples, run `bash build.sh --run_example fused_bias_leaky_relu graph --soc=ascend950` in the repository root directory. `--soc` must be set to a chip version supported by this operator (for example, ascend950): the samples of this operator are located in the `examples/arch35/` directory, and when `--soc` is not specified, samples are collected for the default chip ascend910b, in which case the samples of this operator will not be collected and an error is reported.
