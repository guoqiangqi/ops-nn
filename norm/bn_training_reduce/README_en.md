# BNTrainingReduce

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

## Function

- Operator function: it keeps the C axis of the input and reduces all other axes, outputting the per-channel element sum and square sum. <term>Ascend 950PR&950DT products</term> support
  NCHW with 2 to 4 dimensions, NHWC with 4 dimensions, and NCDHW with 5 dimensions.
- Formula:

  $$
  sum_c = \sum_{n,h,w}x_{n,c,h,w}
  $$

  $$
  square\_sum_c = \sum_{n,h,w}x_{n,c,h,w}^{2}
  $$

The formulas use 4D NCHW as an example. All other supported ranks and data formats also keep the C axis and reduce all other axes; the NCDHW scenario additionally includes the D axis.

## Parameters

The table below describes the graph-mode interface on <term>Ascend 950PR&950DT products</term>. The invocation table under Constraints lists the narrower ACLNN format and rank requirements.

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 520px">
<col style="width: 300px">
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
    <td>x</td>
    <td>Input</td>
    <td>The training activations to be counted.</td>
    <td>FLOAT16, BFLOAT16, FLOAT</td>
    <td>NCHW, NHWC, NCDHW</td>
  </tr>
  <tr>
    <td>sum</td>
    <td>Output</td>
    <td>The per-channel element sum over all axes except C, with logical shape [C].</td>
    <td>FLOAT</td>
    <td>Same as x</td>
  </tr>
  <tr>
    <td>square_sum</td>
    <td>Output</td>
    <td>The per-channel square sum over all axes except C, with logical shape [C].</td>
    <td>FLOAT</td>
    <td>Same as x</td>
  </tr>
</tbody></table>

## Constraints

The following ranges apply to <term>Ascend 950PR&950DT products</term> by invocation method:

| Invocation method | x format and rank | C axis index (zero-based) | sum and square_sum |
| :--- | :--- | :--- | :--- |
| Graph mode | NCHW, rank 2 to 4 | 1 | FLOAT, 1D [C], graph descriptor format matching x |
| Graph mode | NHWC, rank 4 | 3 | Same as above |
| Graph mode | NCDHW, rank 5 | 1 | Same as above |
| aclnnBatchNormReduce | NCHW, rank 4 | 1 | FLOAT, 1D [C], ND format |

- <term>Ascend 950PR&950DT products</term>:
  - Graph mode does not support NDHWC or NDC1HWC0. Its format range does not extend the ACLNN input requirements.
  - Graph mode supports dynamic shapes (-1 for an unknown dimension) and dynamic ranks (-2 for an unknown rank).
- The logical shapes of sum and square_sum are both 1D [C], with a length equal to the C dimension of x, and the data type is fixed to FLOAT.
- FLOAT16 and BFLOAT16 inputs perform squaring and accumulation at FLOAT precision.
- The operator has no attributes and supports empty tensors. When C = 0, the outputs are empty tensors. When C > 0 and the reduction set is empty, both outputs are all-zero tensors of shape [C].
- ACLNN supports non-contiguous inputs and outputs. Results are written into the caller-provided 1D output views, preserving their shapes, strides, and storage offsets.

## Invocation Description

<table><thead>
  <tr>
    <th>Invocation method</th>
    <th>Invocation sample</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn invocation</td>
    <td><a href="./examples/test_aclnn_batch_norm_reduce.cpp">test_aclnn_batch_norm_reduce</a></td>
    <td>Calls the two-phase <a href="./docs/aclnnBatchNormReduce_en.md">aclnnBatchNormReduce API</a>. Refer to that API document for applicable products and parameter constraints.</td>
  </tr>
  <tr>
    <td>Graph-mode invocation</td>
    <td><a href="./examples/test_geir_bn_training_reduce.cpp">test_geir_bn_training_reduce</a></td>
    <td>Builds and executes the graph through the <a href="./op_graph/bn_training_reduce_proto.h">BNTrainingReduce operator IR</a>.</td>
  </tr>
</tbody></table>
