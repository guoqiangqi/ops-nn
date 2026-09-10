# SwigluGroupQuantV2 original Golden (§1.2.1.3)

The following block is preserved verbatim from
`references/swiglu_group_quant_V2算子需求分析与设计说明书.md`, section
1.2.1.3 in the r2 handoff. It is evidence, not an executable statement of all
review adaptations; those adaptations are tracked separately in the
implementation record.

> **章节说明**：提供**可独立执行的算子Gloden真值脚本**（超出50行的代码采用附件形式）：
>
> HCCL算子不涉及

```python
import math
from typing import Optional
import torch
import torch_npu
import cann_ops_nn

def npu_clipped_swiglu(
    x: torch.Tensor,
    group_index: Optional[torch.Tensor] = None,
    dim: int = -1,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
    interleaved: bool = True,
):
    dim = dim % x.dim()  # 归一化负数轴号

    # ---------------- 1. 合轴: [a,b,c,...] -> [pre, cut*after] ----------------
    n_pre = math.prod(x.shape[:dim])         # dim 之前各维之积(可为 1)
    cut = x.shape[dim]
    n_after = math.prod(x.shape[dim + 1:])   # dim 之后各维之积(可为 1)
    x2 = x.reshape(n_pre, cut * n_after)

    # ---------------- 2. group_index 过滤 pre 轴 ----------------
    if group_index is not None:
        keep = int(group_index.to(x2.device, torch.int64).sum().item())
        x2 = x2[:keep, :]                    # x = x[:sum, :]
    else:
        keep = n_pre

    # ---------------- 3. 沿合并后的 cut 轴切分为 A、B ----------------
    if interleaved:                          # 奇偶切分: A = x[:, ::2], B = x[:, 1::2]
        A = x2[:, 0::2]
        B = x2[:, 1::2]
    else:                                    # 前后切分: h = x.shape[1] // 2
        h = x2.shape[1] // 2
        A = x2[:, :h]
        B = x2[:, h:]

    # ---------------- 4. 变体 SwiGlu ----------------
    # clamp 在 silu 之前
    A = A.clamp(max=limit)               # A.clamp(min=None, max=limit)
    B = B.clamp(min=-limit, max=limit)
    y = A * torch.sigmoid(alpha * A) * (B + bias)

    # ---------------- 5. 重塑输出 ----------------
    out_shape = list(x.shape)
    out_shape[dim] = cut // 2                # dim 轴大小为 x 的一半
    if keep == n_pre:
        return y.reshape(out_shape)          # 维度数与 x 一致, 其他维相同
    # group_index 过滤掉了部分行: pre 各维折叠为一维 -> [keep, cut//2, e, f, ...]
    return y.reshape([keep] + out_shape[dim:])

# group场景
def npu_swiglu_grouped_mx_quant_with_dual_axis(
    x: torch.Tensor,
    group_index: Optional[torch.Tensor] = None,  # count 模式分组 token 数：Σ = keep（有效行数），前缀和 = 各组行端点
    probs: Optional[torch.Tensor] = None,
    dim: int = -1,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
    interleaved: bool = False,
    *,
    dst_dtype=torch.float8_e4m3fn
):
    x1 = npu_clipped_swiglu(x, group_index=group_index, dim=dim, alpha=alpha, limit=limit, bias=bias, interleaved=interleaved)

    if probs is not None:
        w = probs.reshape(-1, 1)
        if group_index is not None:
            w = w[: int(group_index.to(x.device, torch.int64).sum().item())]  # 仅前缀有效行
        else:
            w = w.reshape(*x.shape[:-1], 1)
        x1 = x1 * w

    # 由 count 模式 group_index 的前缀和得到第 2 路行分组端点（keep = Σ group_index = 有效行数）
    if group_index is None:
        keep = math.prod(x.shape[: dim % x.dim()])
        group_endpoints = torch.tensor([keep], dtype=torch.int64, device=x.device)   # 单组覆盖前缀 [0, keep)
    else:
        group_endpoints = torch.cumsum(group_index.to(x.device, torch.int64).flatten(), dim=0)

    y1, mxscale1 = torch_npu.npu_dynamic_mx_quant(x1, dst_type=dst_dtype, scale_alg=1)
    y2, mxscale2 = torch_npu.npu_grouped_dynamic_mx_quant(
                    x1, group_endpoints, round_mode="rint",   # 原语入参 = 行分组端点（由 group_index 前缀和得到）
                    dst_type=dst_dtype, blocksize=32, scale_alg=1)
    return y1, mxscale1, y2, mxscale2

# 非group场景
def npu_swiglu_mx_quant_with_dual_axis(
    x: torch.Tensor,
    group_index: Optional[torch.Tensor] = None,
    dim: int = -1,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
    interleaved: bool = False,
    *,
    dst_dtype=torch.float8_e4m3fn
):
    x1 = npu_clipped_swiglu(x, group_index=group_index, dim=dim, alpha=alpha, limit=limit, bias=bias, interleaved=interleaved)
    y1, mxscale1, y2, mxscale2 = torch_npu.npu_dynamic_mx_quant_with_dual_axis(x1, dst_type=dst_dtype, scale_alg=1)
    return y1, mxscale1, y2, mxscale2
```
