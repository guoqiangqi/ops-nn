#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of the
# CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You should have received a copy of the License along with
# this program. If not, see <http://opensource.org/licenses/MIT>.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""
精度比对模块 — fused_linear_cross_entropy_loss_grad

判定口径（spec.yaml numerical_tolerance.per_dtype —— 唯一验收口径，禁止放宽）：
  逐元素：|actual - golden| <= atol + rtol * |golden|
  整体  ：matched_ratio >= 0.99 且 max_abs_error <= max_abs_error_limit（两输出均须满足）
    float16 : atol = rtol = 2^-9（1.953125e-3），max_abs_error_limit = 0.1
    bfloat16: atol = rtol = 2^-6（1.5625e-2），max_abs_error_limit = 1.0
  NaN-aware（TEST.md §4）：同位 NaN 视为匹配；NaN vs 数值不匹配。

MERE / MARE（社区标准诊断指标，add_example compare.py 同款口径）：
  relative_error = |golden - actual| / (|golden| + tiny)
  MERE = mean(relative_error)（Mean Elementwise Relative Error）
  MARE = max(relative_error)（Max relative error）
  作为失败诊断输出；PASS 判定以 spec 混合容差为准（TEST.md §4 验收唯一口径）。
"""

from dataclasses import dataclass

import torch

# ============================================================================
# 精度容差表（spec.yaml numerical_tolerance.per_dtype；键与 spec 一致）
# ============================================================================

TOL_SPECS = {
    torch.float16: dict(atol=2.0 ** -9, rtol=2.0 ** -9,
                        required_matched_ratio=0.99, max_abs_error_limit=0.1),
    torch.bfloat16: dict(atol=2.0 ** -6, rtol=2.0 ** -6,
                         required_matched_ratio=0.99, max_abs_error_limit=1.0),
    torch.float32: dict(atol=2.0 ** -13, rtol=2.0 ** -10,  # 不参与验收（仅诊断兜底）
                        required_matched_ratio=0.99, max_abs_error_limit=1e-2),
}


def _get_tol(dtype: torch.dtype) -> dict:
    return TOL_SPECS.get(dtype, TOL_SPECS[torch.float32])


# ============================================================================
# 比对统计
# ============================================================================


@dataclass
class CmpStat:
    passed: bool = False
    total: int = 0
    matched: int = 0
    ratio: float = 0.0
    max_abs_err: float = 0.0
    mere: float = 0.0          # Mean Elementwise Relative Error（社区标准诊断）
    mare: float = 0.0         # Max relative error（MARE，社区标准诊断）
    nan_mismatch: int = 0     # NaN vs 数值错配元素数（诊断）


def compare_outputs(golden: torch.Tensor, actual: torch.Tensor) -> CmpStat:
    """混合容差比对（NaN-aware）+ MERE/MARE 诊断；返回 CmpStat"""
    tol = _get_tol(golden.dtype)
    st = CmpStat()
    if golden.shape != actual.shape:
        print(f"    [FAIL] shape 不一致: golden={tuple(golden.shape)}, "
              f"actual={tuple(actual.shape)}")
        return st
    g = golden.double().flatten()
    a = actual.double().flatten()
    st.total = g.numel()
    if st.total == 0:
        st.ratio, st.passed = 1.0, True
        return st  # 空输出（BT=0 的 inputGradOut）：无元素，平凡通过

    nan_g, nan_a = g.isnan(), a.isnan()
    both_nan = nan_g & nan_a
    nan_mismatch_mask = nan_g != nan_a
    valid = ~nan_g & ~nan_a
    st.nan_mismatch = int(nan_mismatch_mask.sum().item())

    err = (a - g).abs()
    thr = tol['atol'] + tol['rtol'] * g.abs()
    matched_mask = valid & (err <= thr)
    st.matched = int(matched_mask.sum().item()) + int(both_nan.sum().item())
    st.ratio = st.matched / st.total
    st.max_abs_err = float(err[valid].max().item()) if bool(valid.any()) else 0.0

    # MERE / MARE 社区标准诊断指标
    eps = torch.finfo(golden.dtype).tiny
    rel = err[valid] / (g[valid].abs() + eps)
    if bool(valid.any()):
        st.mere = float(rel.mean().item())
        st.mare = float(rel.max().item())

    st.passed = (st.ratio >= tol['required_matched_ratio']) and \
                (st.max_abs_err <= tol['max_abs_error_limit'])
    return st


def report(name: str, st: CmpStat, indent: str = '  ') -> None:
    """按 C++ ReportCmp 同款格式输出比对结果"""
    print(f"{indent}[{'PASS' if st.passed else 'FAIL'}] {name}: "
          f"matched={st.matched}/{st.total} (ratio={st.ratio:.4f}), "
          f"max_abs_err={st.max_abs_err:.6e}"
          + (f", MERE={st.mere:.6e}, MARE={st.mare:.6e}, NaN错配={st.nan_mismatch}"
             if not st.passed else ""))


# ============================================================================
# 辅助断言（BT=0 全 0 / NaN / bitwise 一致）
# ============================================================================


def all_zero(t: torch.Tensor) -> bool:
    """逐元素全 0（±0 均按 0 接受；NaN == 0 为 False → 含 NaN 判 False；空 tensor True）"""
    return bool((t == 0).all().item())


def has_nan(t: torch.Tensor) -> bool:
    return bool(t.isnan().any().item())


def bitwise_equal(t1: torch.Tensor, t2: torch.Tensor) -> bool:
    """bitwise 一致（fp16/bf16 经 int16 视图逐位比较；确定性双跑/被忽略组合断言）"""
    if t1.shape != t2.shape or t1.dtype != t2.dtype:
        return False
    if t1.numel() == 0:
        return True
    return bool(t1.contiguous().view(torch.int16).equal(
        t2.contiguous().view(torch.int16)))
