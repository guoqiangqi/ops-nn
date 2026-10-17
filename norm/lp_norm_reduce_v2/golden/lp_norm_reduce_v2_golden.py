#!/usr/bin/env python3
# coding: utf-8
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""PyPTO-Pro lp_norm_reduce_v2 golden reference implementation (NPU).

LpNormReduceV2 是 Lp 范数两步计算的归约段：y = Σ|x|^p（沿 axes 归约；空 axes =
全轴；负轴按 +rank 折算；keepdim 只影响输出 shape）。p=0 为非零计数，p=±inf
（编码 2147483647.0 / -2147483648.0）为 max/min|x|，一般 p>0 为幂求和。本算子
不做 1/p 开方，epsilon 不参与计算（家族签名对齐保留）。

数学合同来源：golden/SPEC.md（machine contract，与 SE 需求分析文档及已真机
验证的 ops-nn 交付对齐）。输出 dtype 跟随输入；fp16/bf16 输入在参考实现中升
FP32 计算（pow/sum）后按输出 dtype 还原。
"""

import os
import torch

_DEVICE = None
_HAS_NPU = False

try:
    import torch_npu  # noqa: F401  (side-effect import: registers the NPU backend)

    _HAS_NPU = torch.npu.is_available() and torch.npu.device_count() > 0
except ImportError:
    raise ImportError(
        "torch_npu is not installed. Please install it following the torch_npu official guide:\n"
        "  pip install torch_npu\n"
        "Refer to the CANN and PyPTO/PyPTO-Pro installation docs for the full NPU environment setup."
    )

# 家族约定的 ±inf 编码（Float 属性无法稳定序列化 ±inf）
INF_POS_SENTINEL = 2147483647.0
INF_NEG_SENTINEL = -2147483648.0
INF_SENTINEL_TOL = 1.0


def _get_device() -> torch.device:
    global _DEVICE
    if _DEVICE is None:
        if not _HAS_NPU:
            _DEVICE = torch.device("cpu")
        else:
            device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
            torch.npu.set_device(device_id)
            _DEVICE = torch.device(f"npu:{device_id}")
    return _DEVICE


def _normalize_axes(axes, rank: int) -> list:
    """空 axes -> 全轴；负轴 +rank 折算；去重（首次出现）；升序。"""
    if isinstance(axes, torch.Tensor):
        axes = axes.tolist()
    axes_list = list(axes) if axes else []
    if not axes_list:
        axes_list = list(range(rank))
    seen = set()
    for a in axes_list:
        if not -rank <= a < rank:
            raise ValueError(f"axis {a} out of range for rank {rank}")
        seen.add(a + rank if a < 0 else a)
    return sorted(seen)


# ─────────────────────────────────────────────
# Golden 参考实现（NPU torch）
# ─────────────────────────────────────────────

# Canonical mathematical semantics copied verbatim from the SPEC machine contract.
_SPEC_FORMULA = "y = reduce_along_axes(|x|^p); axes==[] reduces all dims; negative axis folds by +rank(x); keepdim only affects output shape; p==0 -> count(x!=0); p==+inf_sentinel(2147483647.0) -> max|x|; p==-inf_sentinel(-2147483648.0) -> min|x|; other p>0 -> sum(|x|^p) with non-special p computed as exp(p*ln|x|); no 1/p root and no epsilon in this reduce stage"


def lp_norm_reduce_v2_golden(
    x: torch.Tensor,
    axes: torch.Tensor,
    p: float = 2.0,
    keepdim: bool = False,
    epsilon: float = 1e-12,
):
    """LpNormReduceV2 归约段的 torch 参考实现。

    Args:
        x: 输入 tensor（fp16/fp32/bf16，任意 rank ∈ [0,8]）。
        axes: 归约轴（int64 向量；空向量等价全轴；允许负轴）。
        p: 范数阶数（0 / 1 / 2 / 一般 p>0；±inf 以 2147483647.0 / -2147483648.0 编码）。
        keepdim: true 时归约维保留为 1。
        epsilon: 不参与计算（与 LpNormUpdateV2 家族签名对齐保留）。

    Returns:
        y: 归约结果 tensor，dtype 与 x 一致；fp16/bf16 路径内部按 FP32 计算。
    """
    device = _get_device()
    x = x.to(device)
    axes_norm = _normalize_axes(axes, x.dim())
    dims = tuple(axes_norm)
    out_dtype = x.dtype

    if abs(p - INF_POS_SENTINEL) <= INF_SENTINEL_TOL:
        y = x.abs().float().amax(dim=dims, keepdim=keepdim)
    elif abs(p - INF_NEG_SENTINEL) <= INF_SENTINEL_TOL:
        y = x.abs().float().amin(dim=dims, keepdim=keepdim)
    elif p == 0.0:
        # NaN != 0 -> 计为非零；±0 计为零
        y = (x != 0).float().sum(dim=dims, keepdim=keepdim)
    else:
        if p < 0:
            raise ValueError(f"p={p} must be non-negative or the -inf sentinel")
        # 幂和在 FP32 域计算；|x|^p 对 ±inf 输入按 IEEE 传播
        y = x.abs().float().pow(p).sum(dim=dims, keepdim=keepdim)
    return y.to(out_dtype)


# ==========================================
# 输入构造（供验证使用；启用性能采集时供 profiling --factory 复用）
# ==========================================


def _make_inputs(device):
    """Construct every P0 case from the validated machine contract.

    数值输入统一为 clamp 到合同值域 [-4, 4] 的 randn；axes 用每个 case 的确定
    合法轴；p0_count 额外注入精确零；nan_inf_specials_p2 按合同注入 NaN/-inf/+inf。
    """

    def finite(shape, dtype):
        return (
            torch.randn(shape, dtype=torch.float32, device=device)
            .clamp_(-4.0, 4.0)
            .to(dtype)
        )

    def axes_of(values):
        return torch.tensor(values, dtype=torch.int64, device=device)

    cases = []
    # P0 case: p2_default_suffix —— 尾部轴（inner==1 通路），参数等于 default_params
    cases.append(
        (
            "p2_default_suffix",
            [finite((128, 300), torch.float32), axes_of([-1])],
            {"p": 2.0, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: p2_rmsnorm_like_fp16 —— RMSNorm 场景形状（axes=[-1]，D=4096）
    cases.append(
        (
            "p2_rmsnorm_like_fp16",
            [finite((64, 4096), torch.float16), axes_of([-1])],
            {"p": 2.0, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: p2_gradclip_allreduce —— 显式全轴（与空 axes 数学等价），标量输出
    cases.append(
        (
            "p2_gradclip_allreduce",
            [finite((16, 1536), torch.float32), axes_of([0, 1])],
            {"p": 2.0, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: p2_groupnorm_suffix3 —— 尾部多轴连续段（GroupNorm 场景）
    cases.append(
        (
            "p2_groupnorm_suffix3",
            [finite((4, 6, 5, 9), torch.float32), axes_of([1, 2, 3])],
            {"p": 2.0, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: p2_middle_axis_bf16 —— 非尾部轴（inner>1 通路）
    cases.append(
        (
            "p2_middle_axis_bf16",
            [finite((8, 40, 7), torch.bfloat16), axes_of([1])],
            {"p": 2.0, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: p1_abssum —— p=1 绝对值求和
    cases.append(
        (
            "p1_abssum",
            [finite((33, 129), torch.float32), axes_of([-1])],
            {"p": 1.0, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: p0_count —— 非零计数（注入精确零，含 -0.0 与 ±0 计零语义）
    x = finite((33, 129), torch.float32)
    x[:, ::7] = 0.0
    x[0, 3] = -0.0
    cases.append(
        ("p0_count", [x, axes_of([-1])], {"p": 0.0, "keepdim": False, "epsilon": 1e-12})
    )
    # P0 case: pgen_fractional —— 非整数 p（log-exp 语义域）
    cases.append(
        (
            "pgen_fractional",
            [finite((65, 200), torch.float32), axes_of([-1])],
            {"p": 3.5, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: pinf_sentinel —— +inf 编码 -> max|x|
    cases.append(
        (
            "pinf_sentinel",
            [finite((33, 129), torch.float32), axes_of([-1])],
            {"p": INF_POS_SENTINEL, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: pneginf_sentinel —— -inf 编码 -> min|x|
    cases.append(
        (
            "pneginf_sentinel",
            [finite((33, 129), torch.float32), axes_of([-1])],
            {"p": INF_NEG_SENTINEL, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: keepdim_true_middle —— keepdim 分支（归约维保留为 1）
    cases.append(
        (
            "keepdim_true_middle",
            [finite((8, 40, 7), torch.float32), axes_of([1])],
            {"p": 2.0, "keepdim": True, "epsilon": 1e-12},
        )
    )
    # P0 case: nan_inf_specials_p2 —— 合同特殊值：NaN/-inf/+inf 实际注入
    x = finite((64, 129), torch.float32)
    x[0, 0] = float("nan")  # NaN 传播（sum/max/min）
    x[1, :] = float("-inf")  # 负无穷输入行
    x[2, :] = float("+inf")  # 正无穷输入行
    x[3, 0] = float("-inf")
    x[3, 1] = float("+inf")
    cases.append(
        (
            "nan_inf_specials_p2",
            [x, axes_of([-1])],
            {"p": 2.0, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: fp16_p2_long_r —— 长 R（跨多个 tile 块）
    cases.append(
        (
            "fp16_p2_long_r",
            [finite((4, 5000), torch.float16), axes_of([-1])],
            {"p": 2.0, "keepdim": False, "epsilon": 1e-12},
        )
    )
    # P0 case: p1_negative_axes —— 负轴折算（[-3,-2] -> 轴 1、2）
    cases.append(
        (
            "p1_negative_axes",
            [finite((4, 6, 5, 9), torch.float32), axes_of([-3, -2])],
            {"p": 1.0, "keepdim": False, "epsilon": 1e-12},
        )
    )
    return cases


# ==========================================
# 验证
# ==========================================

_P0_NAMES = (
    "p2_default_suffix",
    "p2_rmsnorm_like_fp16",
    "p2_gradclip_allreduce",
    "p2_groupnorm_suffix3",
    "p2_middle_axis_bf16",
    "p1_abssum",
    "p0_count",
    "pgen_fractional",
    "pinf_sentinel",
    "pneginf_sentinel",
    "keepdim_true_middle",
    "nan_inf_specials_p2",
    "fp16_p2_long_r",
    "p1_negative_axes",
)

# 每个 P0 的期望输出 shape（SPEC machine contract 的 output_shapes.y）
_EXPECTED_SHAPES = {
    "p2_default_suffix": (128,),
    "p2_rmsnorm_like_fp16": (64,),
    "p2_gradclip_allreduce": (),
    "p2_groupnorm_suffix3": (4,),
    "p2_middle_axis_bf16": (8, 7),
    "p1_abssum": (33,),
    "p0_count": (33,),
    "pgen_fractional": (65,),
    "pinf_sentinel": (33,),
    "pneginf_sentinel": (33,),
    "keepdim_true_middle": (8, 1, 7),
    "nan_inf_specials_p2": (64,),
    "fp16_p2_long_r": (4,),
    "p1_negative_axes": (4, 9),
}


def _vector_norm_oracle(x, axes, p, keepdim):
    """独立 PyTorch API oracle：torch.linalg.vector_norm。

    幂和（不开方）= vector_norm(x, ord=p, dim=axes, keepdim=keepdim) ** p；
    p=±inf/0 语义与 vector_norm 的 ord 语义一一对应（±inf 用浮点 inf 表达）。
    """
    if isinstance(axes, torch.Tensor):
        axes = axes.tolist()
    rank = x.dim()
    axes_list = sorted(
        set(a + rank if a < 0 else a for a in (axes or list(range(rank))))
    )
    dims = tuple(axes_list)
    if p == INF_POS_SENTINEL:
        return x.abs().float().amax(dim=dims, keepdim=keepdim)
    if p == INF_NEG_SENTINEL:
        return x.abs().float().amin(dim=dims, keepdim=keepdim)
    if p == 0.0:
        return (x != 0).float().sum(dim=dims, keepdim=keepdim)
    norm = torch.linalg.vector_norm(x.float(), ord=p, dim=dims, keepdim=keepdim)
    return norm.pow(p)


def _compare_with_oracle(case_name, y, ref, dtype):
    """NaN/Inf 位置一致 + 有限值在 dtype 容差内一致。"""
    yf, rf = y.float(), ref.float()
    nan_match = ((yf != yf) == (rf != rf)).all().item()
    inf_match = ((yf == float("inf")) == (rf == float("inf"))).all().item() and (
        (yf == float("-inf")) == (rf == float("-inf"))
    ).all().item()
    finite = (
        (yf == yf)
        & (rf == rf)
        & (yf.abs() != float("inf"))
        & (rf.abs() != float("inf"))
    )
    tol = {
        "torch.float32": (1e-4, 1e-4),
        "torch.float16": (2e-2, 2e-2),
        "torch.bfloat16": (3e-2, 3e-2),
    }[str(dtype)]
    close = (~finite) | ((yf - rf).abs() <= tol[0] + tol[1] * rf.abs())
    ok = nan_match and inf_match and bool(close.all().item())
    print(
        f"  oracle(vector_norm^p): nan_match={nan_match} inf_match={inf_match} "
        f"finite_close={bool(close.all().item())} {'PASS' if ok else 'FAIL'}"
    )
    assert ok, f"{case_name} mismatches the independent PyTorch oracle"


def _validate():
    """Run every contract P0 case, extra P1/dynamic-axis cases, and property checks."""
    device = _get_device()
    print("=" * 60)
    print("lp_norm_reduce_v2_golden validation report")
    print("=" * 60)
    print(f"Device: {device}")

    cases = _make_inputs(device)
    assert isinstance(cases, list) and cases, "_make_inputs returned no cases"
    observed_names = [case[0] for case in cases]
    assert len(observed_names) == len(set(observed_names)), "duplicate case names"
    missing = [name for name in _P0_NAMES if name not in observed_names]
    assert not missing, f"missing contract P0 cases: {missing}"
    unexpected = [name for name in observed_names if name not in _P0_NAMES]
    assert not unexpected, f"unexpected P0 cases: {unexpected}"

    for case_name, args, kwargs in cases:
        assert isinstance(case_name, str) and case_name
        assert isinstance(args, list) and isinstance(kwargs, dict)
        print(f"\n[case: {case_name}]")
        x, axes = args
        y = lp_norm_reduce_v2_golden(*args, **kwargs)

        # shape / dtype 合同
        expected_shape = _EXPECTED_SHAPES[case_name]
        print(
            f"[contract] shape={tuple(y.shape)} expect={expected_shape} "
            f"dtype={y.dtype} (x.dtype={x.dtype})"
        )
        assert tuple(y.shape) == expected_shape, (
            f"{case_name} shape {tuple(y.shape)} != contract {expected_shape}"
        )
        assert y.dtype == x.dtype, f"{case_name} y.dtype must equal x.dtype"

        # NaN/Inf 语义：nan_inf case 期望传播（非有限）；其余 case 期望有限
        if case_name == "nan_inf_specials_p2":
            has_nan = bool((y != y).any().item())
            has_inf = bool((y.abs() == float("inf")).any().item())
            print(
                f"[nan/inf semantics] has_nan={has_nan} has_inf={has_inf} "
                f"{'PASS' if (has_nan and has_inf) else 'FAIL'}"
            )
            assert has_nan and has_inf, "special-value case must propagate NaN and Inf"
        else:
            ok = torch.isfinite(y).all().item()
            print(f"[finiteness] finite={ok} {'PASS' if ok else 'FAIL'}")
            assert ok, f"{case_name} output contains unexpected NaN/Inf"

        # 独立 PyTorch API oracle
        ref = _vector_norm_oracle(x, axes, kwargs["p"], kwargs["keepdim"]).to(y.dtype)
        _compare_with_oracle(case_name, y, ref, y.dtype)

        # 数学属性：p=0 输出为非负整数计数；p=2 输出非负
        if kwargs["p"] == 0.0:
            integ = bool(((y == y) & ((y == torch.floor(y)) | (y != y))).all().item())
            print(f"[property p0] non-negative integral counts: {integ}")
            assert bool((y[y == y] >= 0).all().item()), "p=0 output must be >= 0"
        if kwargs["p"] == 2.0 and case_name != "nan_inf_specials_p2":
            assert bool((y >= 0).all().item()), "p=2 output must be >= 0"

    # ── 额外动态轴泛化（不进 P0 列表）：rank / 尾块 / 极小规模 / 精确 tile ──
    print("\n[extra dynamic-axis generalization]")
    extras = [
        ("rank1_allreduce", (1071,), [-1], 2.0, False),
        ("rank5_mid_segment", (2, 3, 4, 5, 6), [2, 3], 1.0, False),
        ("exact_tile", (16, 128), [-1], 2.0, False),
        ("tiny_1x1", (1, 1), [-1], 2.0, False),
        ("tail_rows_cols", (37, 301), [-1], 3.5, False),
        ("keepdim_allreduce", (7, 13), [0, 1], 2.0, True),
        ("lead_axis", (3, 17, 4), [0], 1.0, False),
        ("fp16_tail", (65, 200), [-1], 0.5, False),
    ]
    for name, shape, axes_vals, p, keepdim in extras:
        x = (
            torch.randn(shape, dtype=torch.float32, device=device)
            .clamp_(-4, 4)
            .to(torch.float16)
            if name == "fp16_tail"
            else torch.randn(shape, dtype=torch.float32, device=device).clamp_(-4, 4)
        )
        axes_t = torch.tensor(axes_vals, dtype=torch.int64, device=device)
        y = lp_norm_reduce_v2_golden(x, axes_t, p=p, keepdim=keepdim)
        ref = _vector_norm_oracle(x, axes_t, p, keepdim).to(y.dtype)
        yf, rf = y.float(), ref.float()
        close = ((yf - rf).abs() <= 2e-2 + 2e-2 * rf.abs()) | (yf != yf) | (rf != rf)
        ok = bool(close.all().item()) and y.dtype == x.dtype
        print(f"  {name:<22} shape={tuple(y.shape)} {'PASS' if ok else 'FAIL'}")
        assert ok, f"extra case {name} failed"

    print("\nAll checks passed.")


if __name__ == "__main__":
    _validate()
