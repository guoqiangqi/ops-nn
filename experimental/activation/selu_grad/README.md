# SeluGrad

`SeluGrad` computes the backward gradient of the SELU activation.

## Function

For each element, the operator computes:

```text
y_i = gradients_i * scale,                  if outputs_i >= 0
      gradients_i * (outputs_i + scaleAlpha), otherwise
```

where `scale = 1.0507009873554805` and `scaleAlpha = 1.7580993408473769`.

## Inputs and Outputs

| Name | I/O | Dtype | Format | Description |
| --- | --- | --- | --- | --- |
| `gradients` | input | `float16`, `float32`, `bfloat16` | ND | Upstream gradient |
| `outputs` | input | Same as `gradients` | ND | SELU forward output |
| `y` | output | Same as input | ND | Backward gradient |

## Constraints

- `gradients`, `outputs`, and `y` have the same shape and dtype.
- Input and output tensors use ND format.
- The current Ascend C implementation is registered for `ascend910b`.

## Build

This operator follows the `ops-nn` experimental operator layout and is built by the repository-level build system.
