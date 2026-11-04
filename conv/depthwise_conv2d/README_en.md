# DepthwiseConv2D

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term>| × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

- Operator function: implements 2D depthwise convolution. Each input channel is convolved with only the corresponding single convolution kernel, which is equivalent to Conv2D with `groups = number of channels`.

- Formula:

  - Assume that the shape of the input (`x`) is $(N, C_{\text{in}}, H, W)$, the shape of `filter` is $(C_{\text{in}} \times M, 1, K_h, K_w)$ (NCHW format) or $(K_h, K_w, C_{\text{in}}, M)$ (HWCN format), where $M$ is the channel multiplier, and the shape of the output (`y`) is $(N, C_{\text{out}}, H_{\text{out}}, W_{\text{out}})$

  - The output is expressed as:

  $$
    C_{\text{out}} = C_{\text{in}} \times M
  $$

  $$
    H_{\text{out}} = (H + pad\_top + pad\_bottom - (\text{dilation\_h} \times (K_h - 1) + 1)) / \text{stride\_h} + 1 \\
    W_{\text{out}} = (W + pad\_left + pad\_right - (\text{dilation\_w} \times (K_w - 1) + 1)) / \text{stride\_w} + 1
  $$

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
| :--- | :--- | :--- | :--- | :--- |
| x | Input | Input tensor x in the formula. | FLOAT16, FLOAT, INT8, INT4, BFLOAT16, HIFLOAT8 | NCHW, NHWC |
| filter | Input | Convolution weight tensor filter in the formula. | FLOAT16, FLOAT, INT8, INT4, BFLOAT16, HIFLOAT8 | NCHW, NHWC, HWCN |
| bias | Optional input | Convolution bias tensor bias. | FLOAT16, FLOAT, BFLOAT16, INT32 | ND |
| offset_w | Optional input | Quantization offset tensor offset_w. | INT8 | ND |
| y | Output | Output tensor y in the formula. | FLOAT16, FLOAT, INT32, BFLOAT16, HIFLOAT8 | NCHW, NHWC |
| strides | Attribute | Stride of the convolution scanning. A list of four integers. The n and in_channels dimensions must be 1. When format is "NHWC", the shape is [1, stride_h, stride_w, 1]; when format is "NCHW", the shape is [1, 1, stride_h, stride_w]. | INT32 | - |
| pads | Attribute | Padding of the input, including pad_top, pad_bottom, pad_left, and pad_right. | INT32 | - |
| dilations | Optional attribute | Interval between elements in the convolution kernel. A list of four integers. The n and in_channels dimensions must be 1. When format is "NHWC", the shape is [1, dilation_h, dilation_w, 1]; when format is "NCHW", the shape is [1, 1, dilation_h, dilation_w]. Default value: [1, 1, 1, 1]. | INT32 | - |
| data_format | Optional attribute | Data format of the input. "NCHW" and "NHWC" are supported. Default value: "NHWC". | STRING | - |
| offset_x | Optional attribute | Offset offset_x in the quantization algorithm. Default value: 0. Value range: [-128, 127]. | INT32 | - |

## Constraints

- Ascend 950PR&950DT:

  - `x` and `filter` support only 4D. The format of `x` supports NCHW and NHWC, and the format of `filter` supports NCHW, NHWC, and HWCN.
  - The data types of `x` and `filter` must be the same, except for the `INT16` input scenario (`x` is `INT16` and `filter` is `INT8`).
  - `kh` and `kw` of `filter` cannot be 0.
  - The supported combinations of data types and formats are as follows:

  | x | filter | bias | offset_w | y |
  | :---: | :---: | :---: | :---: | :---: |
  | FLOAT16 | FLOAT16 | FLOAT16 | INT8 | FLOAT16 |
  | BFLOAT16 | BFLOAT16 | BFLOAT16 | INT8 | BFLOAT16 |
  | FLOAT | FLOAT | FLOAT | INT8 | FLOAT |
  | HIFLOAT8 | HIFLOAT8 | FLOAT | INT8 | HIFLOAT8 |
  | INT8 | INT8 | INT32 | INT8 | INT32 |
  | NCHW | NCHW | ND | ND | NCHW |
  | NHWC | HWCN | ND | ND | NHWC |

  `HIFLOAT8` supports only `NCHW` (`x`/`filter`/`y` are `NCHW`, and `bias`/`offset_w` are `ND`). The other data types support both Format rows in the table above.

- When the inputs are `INT8` or `INT4`, the output data type is `INT32`. In other scenarios, the output data type is the same as the input data type.
- When `x` has a dynamic shape, `filter` must have a static shape. When `x` has a static shape, `filter` can contain undefined dimensions (-1), and the corresponding output dimensions are inferred as -1.
- If any parameter exceeds the ranges above, the correctness of the operator cannot be guaranteed.

## Invocation Description

| Invocation method | Invocation sample | Description |
| :--- | :--- | :--- |
| Graph mode | [test_geir_depthwise_conv2d](./examples/arch35/test_geir_depthwise_conv2d.cpp) | Calls the DepthwiseConv2D operator by constructing a graph through the [operator IR](./op_graph/depthwise_conv2d_proto.h). |
