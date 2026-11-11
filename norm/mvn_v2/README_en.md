# MVNV2

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| ---- | :----: |
| Ascend 950PR&950DT products | √ |
| Atlas A3 products | √ |
| Atlas A2 products | √ |
| Atlas 200I/500 A2 inference products | × |
| Atlas inference products | × |
| Atlas training products | × |

## Function

- Operator function: computes the mean and standard deviation of a 4-D NCHW input tensor along the specified axes and performs normalization. Under the ideal mathematical semantics, the output has a mean of 0 on the reduction axes; when the standard deviation is significantly greater than eps, the variance is close to 1.

- Formula:

$$
y = \frac{x - mean}{\sqrt{var} + eps}
$$

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
| :--- | :--- | :--- | :--- | :--- |
| x | Input | 4-D NCHW input tensor, corresponding to x in the formula. | FLOAT16, FLOAT | NCHW |
| y | Output | Normalized output tensor, with the same shape and dtype as x, corresponding to y in the formula. | FLOAT16, FLOAT | NCHW |
| eps | Optional attribute | Floating-point value added to std (std + eps), with the default value 1e-9; negative and non-finite values propagate according to IEEE floating-point semantics. | FLOAT | - |
| axes | Optional attribute | List of reduction axes. Each element must be in the range [-4, 4), and negative values are normalized by axis + 4. When not specified or specified as an empty list, the default value [0, 2, 3] is used; duplicate axes are deduplicated, and the order does not affect the result. | INT64 | - |

## Constraints

- The input must be a 4-D tensor. The graph description allows the dynamic dimension marker -1, and InferShape propagates it to the output; however, before entering runtime tiling, the storage shape must have been materialized as 4-D. The tiling stage rejects any non-4-D input and negative dimensions.
- After negative values are normalized, each element of axes must be in [0, 4); out-of-range values are rejected by the tiling stage. When axes is not specified or is an empty list, the default value [0, 2, 3] is used. A non-empty axes list is treated as a set: duplicate axes are idempotent, and the order does not affect the result.
- eps is only constrained to be of the FLOAT type. Negative values, NaN, and positive/negative Inf are compatible inputs and propagate according to the literal formula and IEEE floating-point semantics; a true FP32 subnormal eps takes the unscaled compatibility path, and the actual subnormal execution is still subject to the platform FTZ mode.
- The denominator is strictly computed as `sqrt(var) + eps` according to the formula, without an additional minimum-normal-number clamp; when the variance is 0 and eps is 0, the result propagates according to floating-point division-by-zero semantics.
- FLOAT16 inputs are promoted to FLOAT for mean and variance statistics, and FLOAT inputs use FLOAT intermediate computation. Precision degradation is disabled in OpDef so that the FLOAT graph path cannot be automatically converted to FLOAT16; the long reduction path uses compensated accumulation.
- Finite constant reduction groups output 0 when eps is greater than 0; NaN and Inf are not treated as constant groups and propagate according to floating-point operations. Subnormal inputs and intermediate results follow the floating-point execution mode of the current Ascend platform, and accuracy acceptance uses the cross_check L0 standard with precision 2.1.
- An empty tensor input directly returns an empty tensor output of the same shape, and the kernel computation is not executed.
- Only the FLOAT16 and FLOAT data types are supported, and the output shape and data type must be consistent with the input; conflicting descriptions that reach tiling are rejected.
- The logical format of inputs and outputs is NCHW. OpDef declares AutoContiguous for inputs and outputs, and the framework performs contiguity conversion when needed; tiling accepts NCHW or GE-derived dense ND storage, while the bare kernel still requires contiguous storage.
- The product of the 4-D shape must be representable by INT64, and the arch35 DMA row stride must be less than 2^40 bytes; otherwise, tiling rejects the input. The actual executable scale is also subject to the tensor description capability of the graph framework, available device memory, and runtime resource limits. Internally, the implementation uses INT64 for shapes, strides, and element offsets.
- Illegal scenarios such as rank, dimensions, shape product, input/output description, DMA stride, UB budget, and axes are rejected at the earliest reachable stage among GE graph validation, compilation, and operator tiling. When rejected in tiling, GRAPH_FAILED is returned and the runtime typically reports EZ9999; when rejected earlier by the framework, the error code is defined by the corresponding GE stage. The operator's own logs use the operator name as the prefix and include the illegal parameter and the actual value.

## Invocation Description

| Invocation method | Invocation sample | Description |
| :--- | :--- | :--- |
| GE graph mode | [test_geir_mvn_v2](./examples/test_geir_mvn_v2.cpp) | Integrates into the Graph Engine graph mode through the operator IR definition [op_graph/mvn_v2_proto.h](./op_graph/mvn_v2_proto.h). |
