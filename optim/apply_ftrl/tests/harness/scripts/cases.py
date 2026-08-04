# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# ST direct-invoke case registry — single source of truth for the ApplyFtrl
# kernel-direct ST harness. Each case builds the 4 tensors (var/accum/linear/grad)
# + 4 scalars (lr/l1/l2/lr_power). gen_data.py / verify_result.py both import this,
# so the input construction and the golden are always in lock-step.
#
# The harness drives EACH (case × dtype) combination through the PRODUCTION RegBase
# kernel on real NPU and compares three in-place writeback tensors (var/accum/linear)
# against the CPU golden (scripts/golden.py) at the per-dtype spec tolerance.
#
# Case coverage (task-mandated):
#   L0 core   : STD8 (4 tensors same-shape [8]) / RANK0 (0-D scalar tensor []) /
#               EMPTY ([0] empty tensor)
#   boundary  : EQ_L1 (|linear|==l1 -> else branch) / SIGN0 (sign(0)=0) /
#               LR0 (lr=0 degenerate) / ACCUM0 (accum=0 & lr_power!=0 degenerate)
#   extreme   : GRAD_NAN / GRAD_INF / ALL_ZERO / MASK_ALL_TRUE / MASK_ALL_FALSE
#
# ubFormer is picked per case so multi-tile cases exercise the Process() loop.
# ============================================================================

import numpy as np

# Verification policy per case:
#   "oracle"      : compare all 3 tensors against golden at per-dtype tol
#   "returns_empty": 0-element tensors, no writeback to compare (structural pass)
CHECK_ORACLE = "oracle"
CHECK_EMPTY = "returns_empty"


def _c(case_id, group, shape, ub_former, builder, check=CHECK_ORACLE, note=""):
    return {
        "case_id": case_id,
        "group": group,
        "shape": shape,  # tensor shape (list of ints); [] = rank0; [0] = empty
        "ub_former": ub_former,
        "builder": builder,  # fn(n) -> (var, accum, linear, grad, lr, l1, l2, lr_power) fp32 numpy
        "check": check,
        "note": note,
    }


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


# ---------------------------------------------------------------------------
# Case builders. Each returns fp32 arrays (n,) for the 4 tensors and 4 py floats.
# ---------------------------------------------------------------------------


def _b_std8(n):
    var = np.array([0.5, -0.3, 1.2, -2.0, 0.0, 3.5, -1.1, 0.8], dtype=np.float32)
    accum = np.array([1.0, 2.0, 0.5, 1.5, 3.0, 1.0, 2.5, 0.7], dtype=np.float32)
    linear = np.array([2.0, -1.5, 0.9, -3.0, 0.2, 1.8, -0.6, 2.2], dtype=np.float32)
    grad = np.array([0.1, 0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8], dtype=np.float32)
    return var, accum, linear, grad, 0.5, 0.1, 0.01, 0.5


def _b_rank0(n):
    # rank0 scalar tensor: single element. host carries as size-1 vector.
    var = np.array([1.5], dtype=np.float32)
    accum = np.array([2.0], dtype=np.float32)
    linear = np.array([0.8], dtype=np.float32)
    grad = np.array([0.3], dtype=np.float32)
    return var, accum, linear, grad, 0.2, 0.05, 0.0, 0.5


def _b_empty(n):
    z = np.zeros((0,), dtype=np.float32)
    return z, z, z, z, 0.5, 0.1, 0.0, 0.5


def _b_eq_l1(n):
    # |linear_new| == l1 exactly -> strict > is FALSE -> else branch -> var = 0.
    # linear=-0.5, grad=1, var=0, lr=1 -> linear_new = -0.5 + 1 - 0 = 0.5 ; l1 = 0.5.
    var = np.zeros((n,), dtype=np.float32)
    accum = np.ones((n,), dtype=np.float32)
    linear = np.full((n,), -0.5, dtype=np.float32)
    grad = np.ones((n,), dtype=np.float32)
    return var, accum, linear, grad, 1.0, 0.5, 0.0, 0.5


def _b_sign0(n):
    # linear_new == 0 exactly -> sign(0)=0. linear=-1, grad=1, var=0, lr=1 -> 0.
    var = np.zeros((n,), dtype=np.float32)
    accum = np.ones((n,), dtype=np.float32)
    linear = np.full((n,), -1.0, dtype=np.float32)
    grad = np.ones((n,), dtype=np.float32)
    return var, accum, linear, grad, 1.0, 0.5, 0.0, 0.5


def _b_lr0(n):
    # lr = 0 -> division by lr produces Inf/NaN; must match golden pointwise.
    rng = np.random.default_rng(101)
    var = (rng.standard_normal(n) * 0.5).astype(np.float32)
    accum = (np.abs(rng.standard_normal(n)) + 0.3).astype(np.float32)
    linear = (rng.standard_normal(n) * 0.3).astype(np.float32)
    grad = (rng.standard_normal(n) * 0.2).astype(np.float32)
    return var, accum, linear, grad, 0.0, 0.05, 0.02, 0.5


def _b_accum0(n):
    # accum = 0 & lr_power != 0 -> accum^(-0.5) = Exp(-0.5*Ln(0)) = +Inf. grad=0 so
    # accum_new = 0 too -> both pows Inf; dpow = Inf-Inf = NaN. Match golden pointwise.
    var = np.ones((n,), dtype=np.float32)
    accum = np.zeros((n,), dtype=np.float32)
    linear = np.full((n,), 2.0, dtype=np.float32)
    grad = np.zeros((n,), dtype=np.float32)
    return var, accum, linear, grad, 1.0, 0.5, 0.0, 0.5


def _b_grad_nan(n):
    # grad contains NaN -> propagates through grad*grad into the whole chain.
    rng = np.random.default_rng(202)
    var = (rng.standard_normal(n) * 0.5).astype(np.float32)
    accum = (np.abs(rng.standard_normal(n)) + 0.3).astype(np.float32)
    linear = (rng.standard_normal(n) * 0.3).astype(np.float32)
    grad = (rng.standard_normal(n) * 0.2).astype(np.float32)
    grad[:] = np.nan
    return var, accum, linear, grad, 0.01, 0.05, 0.02, 0.5


def _b_grad_inf(n):
    # grad = +inf -> grad^2 = +inf overflow propagation.
    rng = np.random.default_rng(303)
    var = (rng.standard_normal(n) * 0.5).astype(np.float32)
    accum = (np.abs(rng.standard_normal(n)) + 0.3).astype(np.float32)
    linear = (rng.standard_normal(n) * 0.3).astype(np.float32)
    grad = np.full((n,), np.inf, dtype=np.float32)
    return var, accum, linear, grad, 0.01, 0.05, 0.02, 0.5


def _b_all_zero(n):
    # var/accum/linear/grad all zero. accum=0 -> Power degeneracy (Inf/NaN), matches golden.
    z = np.zeros((n,), dtype=np.float32)
    return z.copy(), z.copy(), z.copy(), z.copy(), 0.01, 0.05, 0.02, 0.5


def _b_mask_all_true(n):
    # |linear_new| > l1 everywhere -> var takes the TRUE branch everywhere.
    # var=0 -> linear_new = linear + grad. linear in [1,2], grad=0, l1 tiny.
    rng = np.random.default_rng(404)
    var = np.zeros((n,), dtype=np.float32)
    accum = (np.abs(rng.standard_normal(n)) + 0.5).astype(np.float32)
    linear = (rng.uniform(1.0, 2.0, n)).astype(np.float32)
    grad = np.zeros((n,), dtype=np.float32)
    return var, accum, linear, grad, 0.5, 0.005, 0.01, 0.5


def _b_mask_all_false(n):
    # |linear_new| <= l1 everywhere -> var == 0 everywhere (var_zero_in_else_branch).
    # linear=0, grad=0, var=0 -> linear_new = 0 ; l1 large.
    var = np.zeros((n,), dtype=np.float32)
    accum = np.ones((n,), dtype=np.float32)
    linear = np.zeros((n,), dtype=np.float32)
    grad = np.zeros((n,), dtype=np.float32)
    return var, accum, linear, grad, 0.5, 1.5, 0.01, 0.5


# ---------------------------------------------------------------------------
# Registry. shape drives n; ub_former < n where we want multi-tile coverage.
# ---------------------------------------------------------------------------
CASES = [
    # --- L0 core ---
    _c("STD8", "L0", [8], 512, _b_std8, note="4 tensors same-shape [8] standard path"),
    _c("RANK0", "L0", [], 512, _b_rank0, note="rank0 scalar tensor []"),
    _c("EMPTY", "L0", [0], 512, _b_empty, check=CHECK_EMPTY, note="empty tensor [0]"),
    # --- boundary ---
    _c(
        "EQ_L1",
        "boundary",
        [64],
        512,
        _b_eq_l1,
        note="|linear|==l1 -> else branch (var=0)",
    ),
    _c("SIGN0", "boundary", [64], 512, _b_sign0, note="sign(0)=0 (linear_new==0)"),
    _c("LR0", "boundary", [2048], 512, _b_lr0, note="lr=0 degenerate -> Inf/NaN"),
    _c(
        "ACCUM0",
        "boundary",
        [64],
        512,
        _b_accum0,
        note="accum=0 & lr_power!=0 degenerate -> Inf",
    ),
    # --- extreme ---
    _c("GRAD_NAN", "extreme", [256], 512, _b_grad_nan, note="grad NaN propagation"),
    _c(
        "GRAD_INF",
        "extreme",
        [256],
        512,
        _b_grad_inf,
        note="grad +inf -> grad^2 overflow",
    ),
    _c("ALL_ZERO", "extreme", [128], 512, _b_all_zero, note="all-zero input"),
    _c(
        "MASK_ALL_TRUE",
        "extreme",
        [1024],
        512,
        _b_mask_all_true,
        note="|linear|>l1 everywhere (TRUE branch)",
    ),
    _c(
        "MASK_ALL_FALSE",
        "extreme",
        [512],
        512,
        _b_mask_all_false,
        note="|linear|<=l1 everywhere (var==0)",
    ),
    # LR0 (n=2048>ub=512) already exercises the multi-tile Process() loop + tail.
]


def get_case(case_id):
    for c in CASES:
        if c["case_id"] == case_id:
            return c
    raise KeyError(f"unknown case_id: {case_id}")


def build_inputs(case_id):
    """Return (var, accum, linear, grad, lr, l1, l2, lr_power, n, ub_former, check)."""
    c = get_case(case_id)
    n = _numel(c["shape"])
    # rank0 [] -> numel 1 ; empty [0] -> numel 0.
    var, accum, linear, grad, lr, l1, l2, lrp = c["builder"](n)
    return var, accum, linear, grad, lr, l1, l2, lrp, n, c["ub_former"], c["check"]


ALL_CASE_IDS = [c["case_id"] for c in CASES]
