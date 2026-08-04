#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""apply_ftrl_pta pybind smoke test: launch on NPU vs numpy golden (fp32).

Confirms the PyTorch Adapter drives the production ApplyFtrl RegBase kernel on a
real NPU and returns numerically-sane var_out + in-place accum/linear.
"""

import sys
import numpy as np
import torch
import torch_npu  # noqa: F401  (registers the 'npu' backend)

import apply_ftrl_pta


def golden(var, accum, linear, grad, lr, l1, l2, lr_power):
    """Reference FTRL update — mirrors tests/harness/scripts/golden.py exactly.

    Carried in float32 (matching the kernel's in-VF fp32 accumulation) and uses the
    Exp((-lr_power)*Ln(x)) Power identity — NOT np.power / fp64 — so the reference
    tracks the RegBase VF chain to the same fp32 exp/ln precision the kernel achieves.
    A too-accurate fp64/np.power reference diverges ~1e-3 from the kernel and fails tol.
    """
    var = var.astype(np.float32)
    accum = accum.astype(np.float32)
    linear = linear.astype(np.float32)
    grad = grad.astype(np.float32)
    lr = np.float32(lr)
    l1 = np.float32(l1)
    l2 = np.float32(l2)
    lr_power = np.float32(lr_power)
    neg_lr_power = -lr_power
    accum_new = accum + grad * grad
    accum_new_pow = np.exp(neg_lr_power * np.log(accum_new))
    accum_pow = np.exp(neg_lr_power * np.log(accum))
    linear_new = linear + grad - (accum_new_pow - accum_pow) / lr * var
    quadratic = accum_new_pow / lr + np.float32(2.0) * l2
    sign = (linear_new > 0).astype(np.float32) - (linear_new < 0).astype(np.float32)
    var_new = np.where(
        np.abs(linear_new) > l1, (sign * l1 - linear_new) / quadratic, np.float32(0.0)
    ).astype(np.float32)
    return var_new, accum_new, linear_new


def main():
    if not torch_npu.npu.is_available():
        print("[SKIP] NPU not available")
        return 0
    torch.npu.set_device(0)
    rng = np.random.default_rng(1234)
    n = 1024
    var = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    accum = rng.uniform(0.1, 2.0, n).astype(np.float32)  # >0 for Ln domain
    linear = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    grad = rng.uniform(-0.5, 0.5, n).astype(np.float32)
    # Scalar regime mirrors ST STD8 (cases.py::_b_std8). lr=0.5 keeps the (dpow/lr)
    # term from amplifying the fp32 exp/ln ULP gap between the device and numpy Power
    # implementations; a small lr (e.g. 0.01) blows that gap up ~50x past tol.
    lr, l1, l2, lr_power = 0.5, 0.1, 0.01, 0.5

    dev = "npu:0"
    tv = torch.from_numpy(var).to(dev)
    ta = torch.from_numpy(accum).to(dev)
    tl = torch.from_numpy(linear).to(dev)
    tg = torch.from_numpy(grad).to(dev)
    ts = lambda x: torch.tensor([x], dtype=torch.float32).to(dev)  # noqa: E731

    var_out = apply_ftrl_pta.apply_ftrl(
        tv, ta, tl, tg, ts(lr), ts(l1), ts(l2), ts(lr_power), 0
    )
    torch.npu.synchronize()

    g_var, g_accum, g_linear = golden(var, accum, linear, grad, lr, l1, l2, lr_power)
    got_var = var_out.cpu().numpy().astype(np.float64)
    got_accum = ta.cpu().numpy().astype(np.float64)  # in-place
    got_linear = tl.cpu().numpy().astype(np.float64)  # in-place

    tol = 1.3e-4
    ok = True
    # Mixed abs+rel criterion, identical to tests/harness/scripts/verify_result.py:
    # PASS iff abs_err <= tol*(1+|g|) elementwise (denom floor 1.0). A pure-relative
    # rule with a 1e-6 floor spuriously fails near-zero var elements at the l1 mask
    # boundary, where (sign*l1 - linear_new) nearly cancels.
    for name, got, exp in (
        ("var", got_var, g_var),
        ("accum", got_accum, g_accum),
        ("linear", got_linear, g_linear),
    ):
        abs_err = np.abs(got - exp)
        denom = np.maximum(np.abs(exp), 1.0)
        mx_rel = float((abs_err / denom).max())
        mx_abs = float(abs_err.max())
        n_fail = int(np.sum(abs_err > (tol + tol * np.abs(exp))))
        status = "PASS" if n_fail == 0 else "FAIL"
        if n_fail != 0:
            ok = False
        print(
            f"[{status}] {name}: max_rel={mx_rel:.3e} max_abs={mx_abs:.3e} "
            f"num_fail={n_fail} (tol={tol:.1e})"
        )

    if ok:
        print("=== apply_ftrl_pta smoke PASS (fp32, n=%d) ===" % n)
        return 0
    print("=== apply_ftrl_pta smoke FAIL ===")
    return 1


if __name__ == "__main__":
    sys.exit(main())
