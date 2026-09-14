# SwigluGroupQuantWithDualAxis Golden revision (2026-09-14)

This file records the later Golden contract supplied for the split dual-axis
operator. It does not replace or rewrite `swiglu_group_quant_v2_golden_original.md`.

The material changes are:

- clipped SwiGLU processes every input row and does not consume `group_list`;
- optional `probs` is applied after SwiGLU and before both quantization routes;
- route 1 calls ordinary `npu_dynamic_mx_quant` for every row;
- route 2 passes `group_list` directly to `npu_grouped_dynamic_mx_quant`;
- `group_list` is already in cumsum mode, rather than count mode requiring an
  adapter-side `torch.cumsum`;
- the non-grouped entry calls `npu_dynamic_mx_quant_with_dual_axis`.

The operator's `weight` input is the fused equivalent of `probs` below.

```python
from typing import Optional

import torch
import torch_npu


def clipped_swiglu_golden(
    x: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
):
    x2 = x.reshape(-1, x.shape[-1])
    h = x2.shape[1] // 2
    a = x2[:, :h]
    b = x2[:, h:]
    a = a.clamp(max=limit)
    b = b.clamp(min=-limit, max=limit)
    return a * torch.sigmoid(alpha * a) * (b + bias)


def grouped_golden(
    x: torch.Tensor,
    group_list: torch.Tensor,
    probs: Optional[torch.Tensor] = None,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
    *,
    dst_dtype=torch.float8_e4m3fn,
):
    x1 = clipped_swiglu_golden(x, alpha=alpha, limit=limit, bias=bias)
    if probs is not None:
        x1 = x1 * probs.reshape(-1, 1)
    y1, mxscale1 = torch_npu.npu_dynamic_mx_quant(
        x1, dst_type=dst_dtype, scale_alg=1
    )
    y2, mxscale2 = torch_npu.npu_grouped_dynamic_mx_quant(
        x1,
        group_list,
        round_mode="rint",
        dst_type=dst_dtype,
        blocksize=32,
        scale_alg=1,
    )
    return y1, mxscale1, y2, mxscale2


def non_grouped_golden(
    x: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
    *,
    dst_dtype=torch.float8_e4m3fn,
):
    x1 = clipped_swiglu_golden(x, alpha=alpha, limit=limit, bias=bias)
    return torch_npu.npu_dynamic_mx_quant_with_dual_axis(
        x1, dst_type=dst_dtype, scale_alg=1
    )
```

For grouped execution, `group_list` is a non-empty one-dimensional INT64
vector of non-negative, non-decreasing endpoints and its last value equals the
flattened row count `T`. Repeated endpoints represent empty groups, matching
`npu_grouped_dynamic_mx_quant`.
