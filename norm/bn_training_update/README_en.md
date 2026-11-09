# BNTrainingUpdate

## Supported Products

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT series</term> | √ |
| <term>Atlas A3 series</term> | √ |
| <term>Atlas A2 series</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference series</term> | √ |
| <term>Atlas training series</term> | √ |

> This table describes operator registration and delivery support for each product. The <term>Ascend 950PR&950DT series</term> uses the arch35 implementation in this repository, which supports 4D NCHW/NHWC and 5D NCDHW tensors; see the product-specific parameter descriptions and constraints. The other products use the TBE implementation delivered with CANN, which supports NC1HWC0/NDC1HWC0/NCDHW and NCHW/NHWC through dynamic templates.

## Function

- The operator performs the update stage of batch normalization training, including moving average updates. Given the per-channel `sum` and `square_sum` from BNTrainingReduce, it normalizes input `x` and applies `scale` and `offset` to produce `y`. It also updates the running mean and variance using `factor`, and returns the current batch statistics `batch_mean` and `batch_variance` (biased variance). Use it with [BNTrainingReduce](../bn_training_reduce/README.md).

- Formulas:

  For an input shape of [N, C, H, W], let num = N \* H \* W be the sample count. The batch variance uses the biased estimate; Bessel's correction applies only to the running variance update:

  $$
  batch\_mean = {sum\over num}
  $$

  $$
  batch\_variance = \max\left({square\_sum\over num} - batch\_mean^2, 0\right)
  $$

  $$
  y = {scale\over\sqrt {batch\_variance + \epsilon}} * x + (offset - {scale * batch\_mean\over\sqrt {batch\_variance + \epsilon}})
  $$

  $$
  mean = factor * batch\_mean + (1 - factor) * mean
  $$

  $$
  variance = factor * {num\over num - 1} * batch\_variance + (1 - factor) * variance
  $$

  When num = 1, the Bessel correction term is zero. Statistics are computed by multiplying by the FP32 reciprocal. Negative variance is clamped to zero before normalization, the running variance update, and the batch variance output, matching the 910B calculation.

## Parameters

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
<tr>
<th>Name</th>
<th>Input/Output/Attribute</th>
<th>Description</th>
<th>Data Type</th>
<th>Data Format</th>
</tr>
</thead>
<tbody>
<tr>
<td>x</td>
<td>Input</td>
<td><ul><li>The tensor to normalize, corresponding to <code>x</code> in the formulas. It is a 4D (NCHW/NHWC) or 5D (NCDHW) tensor.</li><li>See the constraints for empty tensors with any zero dimension, including C = 0.</li><li>FP16/BF16 inputs are promoted to FP32 for computation and converted back to the original type when written to the output.</li></ul></td>
<td>FLOAT16, FLOAT32, BFLOAT16</td>
<td>NCHW, NHWC, NCDHW, NC1HWC0, NDC1HWC0</td>
</tr>
<tr>
<td>sum</td>
<td>Input</td>
<td><ul><li>The per-channel sum over the N, H, and W dimensions of x, produced by BNTrainingReduce. Corresponds to <code>sum</code> in the formulas.</li><li>See the constraints for shape requirements.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
<tr>
<td>square_sum</td>
<td>Input</td>
<td><ul><li>The per-channel sum of squares over the N, H, and W dimensions of x, produced by BNTrainingReduce. Corresponds to <code>square_sum</code> in the formulas.</li><li>The shape requirements are the same as for <code>sum</code>.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
<tr>
<td>scale</td>
<td>Input</td>
<td><ul><li>The per-channel scaling factor, corresponding to <code>scale</code> in the formulas.</li><li>The shape requirements are the same as for <code>sum</code>.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
<tr>
<td>offset</td>
<td>Input</td>
<td><ul><li>The per-channel bias, corresponding to <code>offset</code> in the formulas.</li><li>The shape requirements are the same as for <code>sum</code>.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
<tr>
<td>mean</td>
<td>Input</td>
<td><ul><li>The running mean before the update, corresponding to <code>mean</code> in the formulas.</li><li>The shape requirements are the same as for <code>sum</code>.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
<tr>
<td>variance</td>
<td>Input</td>
<td><ul><li>The running variance before the update, corresponding to <code>variance</code> in the formulas.</li><li>The shape requirements are the same as for <code>sum</code>.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
<tr>
<td>factor</td>
<td>Required attribute</td>
<td><ul><li>The weight assigned to the new batch statistics when updating the running statistics. Corresponds to <code>factor</code> in the formulas.</li><li>See the constraints for the valid range.</li></ul></td>
<td>FLOAT32</td>
<td>-</td>
</tr>
<tr>
<td>epsilon</td>
<td>Required attribute</td>
<td><ul><li>A small value added to batch_variance for numerical stability. Corresponds to <code>ε</code> in the formulas.</li><li>See the constraints for the valid range.</li></ul></td>
<td>FLOAT32</td>
<td>-</td>
</tr>
<tr>
<td>y</td>
<td>Output</td>
<td><ul><li>The normalized affine result, corresponding to <code>y</code> in the formulas.</li><li>Its shape and data type match <code>x</code>.</li></ul></td>
<td>Same as x</td>
<td>Same as x</td>
</tr>
<tr>
<td>mean</td>
<td>Output</td>
<td><ul><li>The updated running mean, corresponding to <code>mean</code> in the formulas.</li><li>See the constraints for shape requirements.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
<tr>
<td>variance</td>
<td>Output</td>
<td><ul><li>The updated running variance with Bessel's correction, corresponding to <code>variance</code> in the formulas.</li><li>The shape requirements are the same as for the output <code>mean</code>.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
<tr>
<td>batch_mean</td>
<td>Output</td>
<td><ul><li>The per-channel mean of the current batch, corresponding to <code>batch_mean</code> in the formulas.</li><li>The shape requirements are the same as for the output <code>mean</code>.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
<tr>
<td>batch_variance</td>
<td>Output</td>
<td><ul><li>The per-channel biased variance of the current batch, corresponding to <code>batch_variance</code> in the formulas.</li><li>The shape requirements are the same as for the output <code>mean</code>.</li></ul></td>
<td>FLOAT32</td>
<td>ND, NC1HWC0, NDC1HWC0, NCDHW, NCHW, NHWC</td>
</tr>
</tbody></table>

## Constraints

- The formats in the parameter table are the union of the formats supported across products. The following product-specific constraints define the supported combinations.

**<term>Ascend 950PR&950DT series</term>:**

- x is a 4D (NCHW/NHWC) or 5D (NCDHW) tensor. The supported formats are NCHW, NHWC, and NCDHW. The channel dimension is dimension 1 for NCHW/NCDHW and dimension 3 for NHWC. The host rejects mismatched formats and ranks.
- x supports FLOAT16/FLOAT32/BFLOAT16. sum/square_sum/scale/offset/mean/variance must be FLOAT32 tensors in ND format with shape [C]; their element count must equal the channel dimension C of x.
- factor must be in [0.0, 1.0], and epsilon must be greater than zero. The host rejects values outside these ranges.
- Empty tensor behavior follows TensorFlow FusedBatchNormV3: a zero non-channel dimension with C > 0 is valid. In this case, y is empty, the updated mean and variance are NaN, and batch_mean and batch_variance are zero. C = 0 (an empty channel vector) is unsupported and rejected by the host.
- The normalization denominator is sqrt(batch_variance + epsilon), with batch_variance first clamped to a nonnegative value. The clamped variance is used for normalization, the running variance update, and the batch_variance output. y is converted directly to the output type, without additional FP16 saturation or replacement of NaN with zero.

**Other products (<term>Atlas A2 series</term>, <term>Atlas A3 series</term>, <term>Atlas training series</term>, <term>Atlas inference series</term>, and <term>Atlas 200I/500 A2 inference products</term>):**

- The formats are NC1HWC0/NDC1HWC0/NCDHW, with NCHW/NHWC supported through dynamic templates. x is a 4D tensor.
- The FLOAT32 statistics sum/square_sum/scale/offset/mean/variance have the same rank and layout as x. For NC1HWC0/NDC1HWC0, C is aligned to C0 = 16, and each statistics tensor contains C1 * C0 elements.
- All dimensions must be positive; the operator prototype does not support empty tensors.

## Invocation

| Mode | Example | Description |
| --- | --- | --- |
| GE graph mode | [test_geir_bn_training_update](./examples/test_geir_bn_training_update.cpp) | Constructs a graph using the [operator IR](op_graph/bn_training_update_proto.h) to call BNTrainingUpdate with static shapes and validate all five outputs. |
| GE graph mode | [test_geir_bn_training_update_dynamic](./examples/test_geir_bn_training_update_dynamic.cpp) | Constructs graphs with dynamic shapes (-1) and dynamic rank (-2), runs three sets of shapes consecutively in one Session, and validates all five outputs. |
