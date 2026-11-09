# GroupNormV2

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
|  <term>Ascend 950PR&950DT products</term>                   |     √     |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>    |     √   |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     √    |

> Note: The AI Core configurations registered in this version are ascend950, ascend350, ascend960dt and ascend960pr. The mapping between the product rows above and the build configurations is subject to the actual build artifacts.

## Function

- Description: Computes the group normalization result out, the mean meanOut, and the reciprocal of the standard deviation rstdOut of the input x.

- Formula:
  - **GroupNorm:**
  Let $E[x] = \bar{x}$ denote the mean of $x$, and let $Var[x] = \frac{1}{n} * \sum_{i=1}^n(x_i - E[x])^2$ denote the variance of $x$. Then:

  $$
  \left\{
  \begin{array} {rcl}
  y& &= \frac{x - E[x]}{\sqrt{Var[x] + eps}} * \gamma + \beta \\
  mean& &= E[x]\\
  rstd& &= \frac{1}{\sqrt{Var[x] + eps}}\\
  \end{array}
  \right.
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
      <td>x</td>
      <td>Input</td>
      <td>x in the computation formula of out.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>Input</td>
      <td>gamma in the computation formula of out. Required input, cannot be omitted; must be 1D with length equal to the channel (dimension 2) size of x.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>Input</td>
      <td>beta in the computation formula of out. Required input, cannot be omitted; must be 1D with length equal to the channel (dimension 2) size of x.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_groups</td>
      <td>Attribute</td>
      <td>Divides the channel (dimension 2) of x into num_groups groups. num_groups must be greater than 0 and must divide channel.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
     <tr>
      <td>data_format</td>
      <td>Optional attribute</td>
      <td>Input data format. Reserved attribute that does not take effect in the current implementation; defaults to "NHWC". Only the ND format is supported.</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps</td>
      <td>Optional attribute</td>
      <td>The eps value in the computation formulas of out and rstdOut. Default value: 0.00001f. The value must be greater than or equal to 0.</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_training</td>
      <td>Optional attribute</td>
      <td>Marks whether the scenario is the training scenario. true indicates the training scenario, and false indicates the inference scenario. Default value: true. The current implementation does not distinguish training from inference and always uses the statistics of the current batch, so this attribute does not change the result.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>Output</td>
      <td>mean output tensor. The shape is (num_groups*N,), where N is the size of dimension 1 of x.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>Output</td>
      <td>rstd output tensor (reciprocal of the standard deviation). The shape is (num_groups*N,), where N is the size of dimension 1 of x.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- The rank of `x` must be at least 2 and every dimension must be greater than 0; zero-size dimensions (empty tensors) are not supported. Otherwise, the Host tiling stage check fails and returns `GRAPH_FAILED`.
- The channel (dimension 2) of `x` must be divisible by `num_groups`.
- `gamma` and `beta` are required inputs and cannot be omitted; a null input fails the Host tiling null check and returns `GRAPH_FAILED`. Both must be 1D with length equal to the channel (dimension 2) size of `x`.
- `gamma` and `beta` must have the same data type, and it must be the same as the data type of `x`. When `x` is FLOAT16 or BFLOAT16, `gamma` and `beta` support FLOAT32 mixed precision, that is, the legal (x, gamma, beta) combinations are (FLOAT16, FLOAT32, FLOAT32), (BFLOAT16, FLOAT32, FLOAT32) and the same-dtype combination.
- When `x` is FLOAT32, the number of channels per group (channel/num_groups) must be a multiple of 8; when `x` is FLOAT16 or BFLOAT16, it must be a multiple of 16.
- Dynamic shape: DynamicShapeSupportFlag and DynamicRankSupportFlag are true in the OpDef. A value of -1 in the shape of `x` means the dimension size is unknown; InferShape then infers mean/rstd as (-1,). A shape value of -2 in `x` means the rank is unknown; InferShape then infers mean/rstd as (-2,). These markers are only propagated in the InferShape stage, and the Host tiling stage still requires every dimension size to be greater than 0. Inputs containing unknown dimensions are re-tiled by the framework with the actual shapes at runtime.
- `eps` must be greater than or equal to 0; negative values are not supported.
- All checks are performed in the Host tiling stage. A failure returns `GRAPH_FAILED` and emits diagnostic text through `OP_LOGE_FOR_INVALID_SHAPE`, `OP_LOGE_FOR_INVALID_DTYPE`, `OP_LOGE_FOR_INVALID_VALUE` and `OP_LOGE_FOR_INVALID_SHAPEDIM`, including the parameter name, actual value and expected condition.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph-mode invocation | [test_geir_group_norm_v2](./examples/test_geir_group_norm_v2.cpp)   | Invokes the GroupNormV2 operator by building a graph through the [operator IR](./op_graph/group_norm_v2_proto.h). |
