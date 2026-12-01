# ReluGradV3

## Product support

| Product | Supported |
| --- | :---: |
| Atlas A2 series | Yes |

## Function

Computes the gradient of ReLU:

$$
`z = (x > 0) ? y : 0`
$$

Here, `x` is the input to the forward ReLU, `y` is the upstream gradient (`grad_output`), and `z` is the result (`grad_input`).

## Parameters

| Name | Direction | Description | Data type | Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Input to the forward ReLU. | fp32/fp16/bf16/int32/uint8/int8 | ND |
| `y` | Input | Upstream gradient (`grad_output`). | fp32/fp16/bf16/int32/uint8/int8 | ND |
| `z` | Output | Gradient result (`grad_input`); its shape is the broadcast result of `x` and `y`. | fp32/fp16/bf16/int32/uint8/int8 | ND |

## Constraints

1. `x`, `y`, and `z` must use the same data type.
2. `x` and `y` are broadcast using NumPy-style, right-aligned rules. Each pair of aligned dimensions must be equal or one of them must be 1.
3. `z` must have the shape produced by broadcasting `x` and `y`.

## Calling the operator

See [test_aclnn_relu_grad_v3.cpp](./examples/test_aclnn_relu_grad_v3.cpp) for a call example and the [aclnnReluGradV3 API](./docs/aclnnReluGradV3_en.md).
