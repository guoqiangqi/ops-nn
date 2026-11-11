# QuantizeAddLayerNorm

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Kirin X90 processor series products</term> | √ |
|  <term>Kirin 9030 processor series products</term> | √ |

## Function

- Operator function: An operation that combines quantization, addition, and layer normalization. It performs the following operations in sequence:
  - Addition: Adds the two input tensors.
  - Layer normalization: Performs layer normalization on the tensor after addition.
  - Quantization: Quantizes the input tensor from floating point to INT8.

- Formula (the mathematical semantics; see the constraints for implementation data type conversions):

  $$
  r_{i,j}=(x1_{i,j}+x2_{i,j})+bias_j
  $$

  $$
  \mu_i={1\over H}\sum_{j=0}^{H-1}r_{i,j},\qquad
  \sigma_i^2={1\over H}\sum_{j=0}^{H-1}(r_{i,j}-\mu_i)^2
  $$

  $$
  \hat r_{i,j}={r_{i,j}-\mu_i\over\sqrt{\sigma_i^2+\epsilon}},\qquad
  a_{i,j}=\hat r_{i,j}\gamma_j+\beta_j
  $$

  $$
  q_{i,j}={a_{i,j}\over scales_j}+z_j,\qquad
  z_j=\begin{cases}zero\_points_j,&zero\_points\text{ exists}\\0,&\text{otherwise}\end{cases}
  $$

  $$
  y_{i,j}=\operatorname{round}_{\mathrm{ties\text{-}to\text{-even}}}(q_{i,j})
  $$

## Parameters

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>x1</td>
      <td>Input</td>
      <td>First input of the addition computation, corresponding to `x1` in the formula.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Second input of the addition computation, corresponding to `x2` in the formula. The shape is the same as the shape of `x1`.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>Input</td>
      <td>Used to scale the normalized output, corresponding to `gamma` in the formula. It must be a 1D tensor whose length equals the last dimension of `x1`.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>Input</td>
      <td>Used to offset the normalized output, corresponding to `beta` in the formula. The shape is the same as the shape of `gamma`.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>Input</td>
      <td>Offset used for the addition computation, corresponding to `bias` in the formula. The shape is the same as the shape of `gamma`.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scales</td>
      <td>Input</td>
      <td>Scale factor of quantization, corresponding to `scales` in the formula. The shape is the same as the shape of `gamma`.</td>
      <td>FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>zero_points</td>
      <td>Optional input</td>
      <td>Offset tensor for obtaining y during quantization, corresponding to `zero_points` in the formula. The shape is the same as the shape of `gamma`.</td>
      <td>FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>Attribute</td>
      <td>
      <ul><li>Required attribute. Specifies the data type of the quantized output tensor y. Currently only `DT_INT8` (enum value 2) is supported.</li><li>No default value.</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>Optional attribute</td>
      <td><ul><li>Element-wise axis to quantize. The public interface currently supports only -1.</li><li>Default value: -1. Values 65535 and -65535 are reserved for internal graph fusion and are not public interface values.</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>Optional attribute</td>
      <td><ul><li>Value added to the denominator to ensure numerical stability, corresponding to `eps` in the formula. It must be finite and positive.</li><li>Default value: 1e-5.</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>additional_output</td>
      <td>Optional attribute</td>
      <td><ul><li>Whether to enable the output of x. If false, the x output slot is not written and must not be read.</li><li>Default value: false.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Final output result of QuantizeAddLayerNorm, corresponding to `out` in the formula. Its shape is the same as that of `x1`.</td>
      <td>INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Output</td>
      <td>Output result of the addition operation, corresponding to `x` in the formula. The shape is the same as the shape of `x1`.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processor series products</term>, <term>Kirin 9030 processor series products</term>: The data types of all inputs and outputs do not support BFLOAT16.

## Constraints

- On <term>Ascend 950PR&950DT products</term>, `x1` must have at least one dimension and `gamma` must be 1D. Neither supports zero-length dimensions or empty tensors.
- On <term>Ascend 950PR&950DT products</term>, `x1`, `x2`, `gamma`, `beta`, and `bias` must have the same data type.
- On <term>Ascend 950PR&950DT products</term>, `scales` and `zero_points` must either have the same data type as `x1` or be FLOAT32, while also satisfying the data type ranges in the parameter table.
- If `zero_points` is present, its data type must be the same as that of `scales`.
- Public-interface inputs must be finite, divisors in `scales` must be non-zero, and rounded quantization results must be in the INT8 range `[-128, 127]`. Semantics for NaN, Inf, positive or negative zero divisors, and out-of-range INT8 conversions are not guaranteed.
- TilingKey is an internal versioned contract between Host and Kernel. Host, Kernel, and binary metadata must be atomically installed from the same operator package. Do not reuse an old Kernel cache or mix Host and Kernel artifacts from different versions after an upgrade.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph-mode invocation | [test_geir_quantize_add_layer_norm](examples/test_geir_quantize_add_layer_norm.cpp)  | Calls the QuantizeAddLayerNorm operator by building a graph with the [operator IR](op_graph/quantize_add_layer_norm_proto.h).         |
