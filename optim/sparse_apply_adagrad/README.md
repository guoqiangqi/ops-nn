# SparseApplyAdagrad

SparseApplyAdagrad updates `var` and `accum` by applying sparse Adagrad gradients selected by `indices`.

## Computation

For each grad row `grad[i]` and its corresponding index `idx = indices[i]` (only rows with `0 <= idx < var.shape[0]` are updated):

```
g2 = grad[i] * grad[i]
if update_slots:
    accum[idx] = accum[idx] + g2
var[idx] = var[idx] - lr * grad[i] / (sqrt(accum[idx]) + 1e-8)
```

The epsilon `1e-8` is hardcoded in the kernel as a float32 constant to stabilize the division; the golden keeps the same epsilon.

## Inputs

- `var`: float32 tensor.
- `accum`: float32 tensor, same shape as `var`.
- `lr`: float32 scalar.
- `grad`: float32 tensor. `grad.shape[0]` equals `indices.shape[0]`, and `grad.shape[1:]` equals `var.shape[1:]`.
- `indices`: int32 1-D tensor.

## Outputs

- `var`: float32 tensor, same shape as input `var`.
- `accum`: float32 tensor, same shape as input `accum`.

## Attributes

- `use_locking`: bool, default `false`.
- `update_slots`: bool, default `true`.

## Constraints

- The values of `indices` must be unique; otherwise the result is unpredictable.
- `var` must be at least 2-D, and `accum` must have the same shape as `var`.