# AddRmsNormCast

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
|  <term>KirinX90 processor series products</term> | √ |
|  <term>Kirin9030 processor series products</term> | √ |

## Function

- Operator function: the RmsNorm operator is a common normalization operation for large models. The AddRmsNormCast operator fuses the Cast operator after AddRmsNorm, reducing data copy-in and copy-out operations.
- Formula:

  $$
  x_i=float(x1_{i})+float(x2_{i})
  $$

  $$
  y_1=\operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} g_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}
  $$

  $$
  y_2=cast(y_1)
  $$

  The computation of `x` and `y1` uses FLOAT32 precision, and `y2` is obtained by casting `y1`.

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
      <td>The raw data input to be normalized, the input `x1` in the formula.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>The raw data input to be normalized, the input `x2` in the formula.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>Input</td>
      <td>The data scaling factor, the input `g` in the formula. The shape must be consistent with the last several dimensions of `x1`, which are the dimensions of x1 that need norm.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>Optional attribute</td>
      <td><ul><li>The value added to the denominator to ensure numerical stability and prevent division-by-zero errors, corresponding to eps in the formula.</li><li>The default value is 1e-6.</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>Output</td>
      <td>The output data after type conversion following normalization, the output `y1` in the formula.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>Output</td>
      <td>The output data after normalization, the output `y2` in the formula.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>Output</td>
      <td>The reciprocal of the standard deviation of x, i.e. the reciprocal of `Rms(x)` in the formula.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Output</td>
      <td>The sum of the data for normalization, the output `x` in the formula.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- For <term>KirinX90 processor series products</term> and <term>Kirin9030 processor series products</term>, the data types of x1, x2, gamma, y2, and x do not support BFLOAT16.

## Constraints

- Dimensions and shapes:
  - The rank of `x1`, `x2`, and `gamma` must be in the range [1, 8], and the rank of `x1` must be greater than or equal to the rank of `gamma`; `x1`, `x2`, `y1`, `y2`, and `x` must have the same rank.
  - The shapes of `y1`, `y2`, and `x` must be the same as the shape of `x1`; the shape of `gamma` must be the same as the trailing dimensions (the dimensions to be normalized) of `x1`; in the shape of `rstd`, the non-normalized dimensions are the same as those of `x1` and the normalized dimensions are 1.
  - The size of each dimension of every parameter must not be greater than the INT32 maximum value 2147483647. For <term>Atlas A3 products</term> and <term>Atlas A2 products</term>, the total number of elements in the non-normalized dimensions and the total number of elements in the normalized dimensions must not be greater than the UINT32 maximum value 4294967295.
- Data types: `x1`, `x2`, and `gamma` must have the same data type; `y2` and `x` have the same data type as the inputs; `y1` and `rstd` are always FLOAT32. Mixed data type input combinations are not supported.
- `epsilon` must be greater than or equal to 0; negative values fail the Host tiling check and return `GRAPH_FAILED`.
- Empty tensors: <term>Ascend 950PR&950DT products</term> support empty input/output (total number of elements in non-normalized dimensions is 0) and empty reduction (total number of elements in non-normalized dimensions is greater than 0 and total number of elements in normalized dimensions is 0; in this case `y1`, `y2`, and `x` are empty tensors and `rstd` is NaN); <term>Atlas A3 products</term> and <term>Atlas A2 products</term> do not support empty reduction.
- Dynamic shape: <term>Ascend 950PR&950DT products</term> register DynamicShapeSupportFlag and DynamicRankSupportFlag and support dynamic shape and dynamic rank; a value of -1 in a shape means the dimension size is unknown and -2 means the rank is unknown. The markers are propagated in the InferShape stage and the framework re-runs tiling with the actual shapes at runtime.
- Non-contiguous tensors: inputs support non-contiguous tensors (the OpDef declares AutoContiguous and the framework makes them contiguous); outputs do not support non-contiguous tensors.
- Cast chain: this operator only provides the graph operator prototype that fuses AddRmsNorm with Cast. No graph plugin or capability declaration for a Cast chain is provided, and the Cast path in graph mode is handled by the generic Cast of the graph framework.
- Rejection stage: data type combinations are checked by the graph OpDef, rank/shape relations by InferShape and the Host tiling function, and `epsilon` by the Host tiling function. A failure returns `GRAPH_FAILED` and emits `OP_LOGE_FOR_INVALID_*` diagnostic text including the parameter name, actual value, and expected condition.
- Boundary values: when the input is Inf, the `x` output is Inf, the `rstd` output is 0, and the `y1`/`y2` outputs are NaN; when the input is NaN, the outputs are NaN.
- Deterministic computation: deterministic implementation by default.

## Invocation Description

| Invocation method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_add_rms_norm_cast](examples/test_aclnn_add_rms_norm_cast.cpp) | Invokes the AddRmsNormCast operator through the [aclnnAddRmsNormCast](docs/aclnnAddRmsNormCast_en.md) API. |
| Graph mode | -  | Invokes the AddRmsNormCast operator through graph construction using the [operator IR](op_graph/add_rms_norm_cast_proto.h).         |
