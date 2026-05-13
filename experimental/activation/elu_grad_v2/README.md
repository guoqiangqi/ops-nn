# EluGradV2

## Overview

`EluGradV2` is an AI Core custom operator that computes the gradient of ELU-like activation variants.

Inputs:

- `dy`: upstream gradient
- `x`: activation input or forward result, depending on `is_result`

Output:

- `y`: gradient with respect to `x`

Attributes:

- `alpha`: ELU alpha factor, default `1.0`
- `scale`: output scale factor, default `1.0`
- `input_scale`: input scale factor, default `1.0`
- `is_result`: whether `x` is the forward result instead of the pre-activation input, default `false`

## Directory Layout

```text
.
├── examples
│   └── test_aclnn_elu_grad_v2.cpp
├── op_host
│   ├── elu_grad_v2_def.cpp
│   ├── elu_grad_v2_infershape.cpp
│   └── elu_grad_v2_tiling.cpp
├── op_kernel
│   ├── elu_grad_v2.cpp
│   ├── elu_grad_v2.h
│   ├── elu_grad_v2_tiling_data.h
│   └── elu_grad_v2_tiling_key.h
└── tests
    └── ut
```

## Formula

When `x > 0`:

```text
y = dy * scale
```

When `x <= 0` and `is_result == false`:

```text
y = dy * alpha * scale * input_scale * exp(x * input_scale)
```

When `x <= 0` and `is_result == true`:

```text
y = dy * input_scale * (x + alpha * scale)
```

## Validation

The official-style aclnn invocation example is provided in:

- `examples/test_aclnn_elu_grad_v2.cpp`

The standalone project root keeps the build infrastructure, while the operator directory itself follows the
official template naming style and file split.
