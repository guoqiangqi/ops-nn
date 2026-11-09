# FusedMulApplyMomentum

## Product support

The check marks describe operator availability in the CANN software stack. The Ascend C implementation and the new ACLNN interface in this directory target Ascend 950PR/950DT products.

| Product | Supported |
|---|:---:|
| Ascend 950PR/950DT | √ |
| Atlas A3 | √ |
| Atlas A2 | √ |
| Atlas 200I/500 A2 inference | √ |
| Atlas inference series | √ |
| Atlas training series | √ |

## Function

Fuses gradient scaling with SGD momentum updates. Let `g = x1 * x2`, `m = momentum`, and `eta = lr`:

```text
accum_new = accum * m + g
standard: var_new = var - accum_new * eta
Nesterov: var_new = var - g * eta - accum_new * m * eta
```

These equations describe the mathematical function. FP16 intermediate tensor results follow FP16 rounding boundaries; output dtype matches input dtype.

## Parameters

The following constraints describe the Ascend 950PR/950DT implementation.

| Name | Direction | Description | Dtype | Format |
|---|---|---|---|---|
| var | Input | Model parameter. | FLOAT/FLOAT16 | ND |
| accum | Input | Momentum buffer, same shape as var. | FLOAT/FLOAT16 | ND |
| lr | Input | Single-element learning rate. | FLOAT/FLOAT16 | ND |
| x1 | Input | Gradient tensor, same shape as var. | FLOAT/FLOAT16 | ND |
| momentum | Input | Single-element momentum coefficient. | FLOAT/FLOAT16 | ND |
| x2 | Input | Single-element gradient scaling factor. | FLOAT/FLOAT16 | ND |
| var | Output | Updated parameter, same shape/dtype as var; shares the input port name. | FLOAT/FLOAT16 | ND |
| accum | Output | Updated momentum buffer, same shape/dtype as accum; shares the input port name. | FLOAT/FLOAT16 | ND |
| use_nesterov | Attribute | Nesterov switch; default false. | bool | — |
| use_locking | Attribute | Retained for compatibility; default false, no additional locking. | bool | — |

## Constraints

- Direct kernel calls require contiguous ND tensors. The ACLNN interface supports noncontiguous input views and writes updates back to var and accum; see its interface documentation for view bounds and overlap restrictions.
- var, accum and x1 must have identical shapes and dtypes. The three single-element parameters must have the same dtype and may have any shape whose element count is one, including a scalar shape.
- Only the three single-element parameters broadcast. The three main tensors do not broadcast with one another.
- The public format is ND. No separate NCHW format registration is added.
- Valid empty main tensors are supported and produce empty outputs; all parameter constraints still apply.
- No additional rank limit is imposed by the operator; the calling framework's representation limits apply. Graph mode supports dynamic dimensions (-1) and unknown rank (-2), concretized before execution.
- No additional floating-point value range is imposed. NaN, Inf and subnormal behavior follows the target product's floating-point operations.
- Identical inputs produce deterministic results. use_locking provides no extra cross-stream or cross-call synchronization.

## Invocation

| Route | Entry |
|---|---|
| ACLNN | [Interface documentation](docs/aclnnFusedMulApplyMomentum_en.md), [example](examples/test_aclnn_fused_mul_apply_momentum.cpp) |
| GE graph | [Example](examples/test_geir_fused_mul_apply_momentum.cpp) |

For GE compilation, source the installed CANN and custom operator environments. Use the CANN compiler include/library directories (either the `compiler/` subdirectory or the flat SDK layout), the operator IR prototype header, and link `ge_runner`, `graph` and `graph_base`. The complete shell commands are provided in the [Chinese README](README.md#示例编译与运行).

The GE example runs on device 0 with FP16 inputs: main shapes {8,16}, three single-element parameters of shape {1}, all values 2, and standard momentum. It prints the two outputs' element counts and dtypes. The Python runtime used by the standalone GE executable must match its installed dependencies.
