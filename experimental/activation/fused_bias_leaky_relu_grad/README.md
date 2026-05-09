# FusedBiasLeakyReluGrad

Backward pass of the fused (BiasAdd → LeakyReLU) chain used in StyleGAN2-style
`fused_bias_act` kernels. Given the upstream gradient `y_grad` and the forward
post-bias activation `features` (i.e. `pre_act = x + bias`), it produces

```
x_grad = scale * y_grad * (features > 0 ? 1 : negative_slope)
```

where the boundary `features == 0` takes the `negative_slope` branch (matches
the legacy CANN TBE `ops_legacy/dynamic/fused_bias_leaky_relu_grad.py` `le`
branch).

## Inputs / outputs / attrs

| Role   | Name             | dtype             | Shape       | Notes                              |
|--------|------------------|-------------------|-------------|------------------------------------|
| input  | `y_grad`         | float16 / float32 | any (ND)    | upstream gradient                  |
| input  | `features`       | float16 / float32 | same as y   | forward post-bias tensor           |
| output | `x_grad`         | same as y_grad    | same as y   | input gradient                     |
| attr   | `negative_slope` | float (optional)  | scalar      | default `0.2`                      |
| attr   | `scale`          | float (optional)  | scalar      | default `1.414213562373` (sqrt(2)) |

## Targets

`ascend950` (compile-time default; validated via cannsim) and `ascend910b`
(real-device fallback). Both share the same source files.

## Examples

`examples/test_aclnn_fused_bias_leaky_relu_grad.cpp` runs a 4x256 fp32 case with
positive features in the first half and negative features in the second half so
both branches are exercised in a single launch.
