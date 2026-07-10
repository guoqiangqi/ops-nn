# SoftShrinkGrad

`SoftShrinkGrad` computes the backward gradient of the SoftShrink activation.

## Function

For each element, the operator computes:

```text
output_y_i = input_grad_i, if input_x_i > lambd or input_x_i < -lambd
             0,            otherwise
```

`lambd` is an optional float attribute with default value `0.5`.

## Inputs and Outputs

| Name | I/O | Dtype | Format | Description |
| --- | --- | --- | --- | --- |
| `input_grad` | input | `float16`, `float32`, `bfloat16` | ND | Upstream gradient |
| `input_x` | input | Same as `input_grad` | ND | Forward input of SoftShrink |
| `output_y` | output | Same as input | ND | Backward gradient |

## Constraints

- `input_grad`, `input_x`, and `output_y` have the same shape and dtype.
- Input and output tensors use ND format.
- The current Ascend C implementation is registered for `ascend910b`.

## Build

This operator follows the `ops-nn` experimental operator layout and is built by the repository-level build system.
