# MVNV2

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

- Operator function: computes the mean and standard deviation of a 4-D NCHW input tensor along the specified axes and performs normalization. Under the ideal mathematical semantics, the output has a mean of 0 on the reduction axes; when the standard deviation is significantly greater than eps, the variance is close to 1.

- Computation formula:

$$
y = \frac{x - mean}{\sqrt{var} + eps}
$$

## Parameter Description

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| x | Input | Denotes the 4-D NCHW input tensor, which is `x` in the formula. | FLOAT16, FLOAT | NCHW |
| y | Output | Denotes the normalized output tensor, which is `y` in the formula. The shape and dtype are the same as those of x. | FLOAT16, FLOAT | NCHW |
| eps | Optional attribute | Denotes the floating-point value added to std (std + eps). The default value is 1e-9. Negative and non-finite values propagate according to IEEE floating-point semantics. | FLOAT | - |
| axes | Optional attribute | Denotes the list of reduction axes. Each element must be in the range [-4, 4), and negative values are normalized by axis + 4. If this parameter is not specified or is an empty list, the default value [0, 2, 3] is used. Duplicate axes are deduplicated, and the order does not affect the result. | INT64 | - |

## Constraint Description

- The input must be a 4-D tensor. The graph description may use the dynamic dimension marker -1, and InferShape propagates it to the output. However, before entering runtime tiling, the storage shape must be materialized as 4-D. The tiling stage rejects any non-4-D input and any negative dimension.
- After negative values are normalized, each element of axes must be in [0, 4). Out-of-range values are rejected by the tiling stage. If axes is not specified or is an empty list, the default value [0, 2, 3] is used. A non-empty axes list is treated as a set: duplicate axes are idempotent, and the order does not affect the result.
- eps is only constrained to the FLOAT data type. Negative values, NaN, and ±Inf are compatible inputs and propagate according to the literal formula and IEEE floating-point semantics. A true FP32 subnormal eps takes the unscaled compatibility path, and the actual subnormal execution remains subject to the platform FTZ mode.
- The denominator is strictly computed as `sqrt(var) + eps` according to the formula and is not additionally clamped to the minimum normal number. When the variance is 0 and eps is 0, the result propagates according to floating-point division-by-zero semantics.
- FLOAT16 inputs are promoted to FLOAT for mean and variance statistics, and FLOAT inputs use FLOAT intermediate computation. Precision reduction is disabled in OpDef so that the FLOAT graph path cannot be automatically converted to FLOAT16. The long reduction path uses compensated accumulation.
- A finite constant reduction group outputs 0 when eps is greater than 0. NaN and Inf are not treated as constant groups and propagate according to floating-point operations. Subnormal inputs and intermediate results follow the floating-point execution mode of the current Ascend platform. Accuracy acceptance uses the precision-2.1 cross_check L0 standard.
- Empty tensor inputs directly return empty tensor outputs of the same shape, and no kernel computation is executed.
- Only the FLOAT16 and FLOAT data types are supported, and the output shape and data type must be consistent with those of the input. If conflicting descriptions reach tiling, they are rejected.
- The logical format of inputs and outputs is NCHW. OpDef declares AutoContiguous for inputs and outputs, and the framework performs contiguity conversion when needed. Tiling accepts NCHW or GE-derived dense ND storage, while the bare kernel still requires contiguous storage.
- The product of the 4-D shape must be representable by INT64, and the arch35 DMA row stride must be less than 2^40 bytes; otherwise, tiling rejects the input. The actual executable scale is also subject to the tensor description capability of the graph framework, available device memory, and runtime resource limits. Internally, the implementation uses INT64 to represent shapes, strides, and element offsets.
- Invalid scenarios such as rank, dimensions, shape product, input/output description, DMA stride, UB budget, and axes are rejected at the earliest reachable stage among GE graph validation, compilation, and operator tiling. When the rejection occurs in tiling, GRAPH_FAILED is returned, and the runtime typically reports EZ9999. When the framework rejects the input at an earlier stage, the error code is defined by the corresponding GE stage. The operator's own log messages use the operator name as the prefix and include the invalid parameter and its actual value.

## Invocation Description

| Invocation Method | Sample Code | Description |
| :--- | :--- | :--- |
| GE graph mode | [test_geir_mvn_v2](./examples/test_geir_mvn_v2.cpp) | Integrates into the Graph Engine graph mode through the operator IR definition [op_graph/mvn_v2_proto.h](./op_graph/mvn_v2_proto.h). |
