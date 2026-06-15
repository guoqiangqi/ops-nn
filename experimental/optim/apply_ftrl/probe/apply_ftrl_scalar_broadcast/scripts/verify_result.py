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
# 精度比对 — fp16，spec.yaml numerical_tolerance.per_dtype.float16
#   {rtol: 9.77e-4, atol: 9.77e-4}（2^-10 ≈ 9.766e-4）。
#
# 判定（权威）= spec 组合 rtol+atol 逐元素：
#   |actual - golden| <= atol + rtol * |golden|  对全部元素成立  -> PASS
#   （等价 numpy.allclose；spec 同时给出 atol 即为处理 golden 近零元素，
#    见迭代一穿刺 PROBE_SUMMARY 发现3：纯相对 MERE/MARE 对 |gold|→0 元素过罚，
#    其绝对误差仅 fp16 ULP 量级，由 atol 项正确覆盖。）
#
# 同时报告社区 MERE/MARE（信息项，与迭代一穿刺口径连续）：
#   MERE = mean(|act-gold|/(|gold|+1e-7)) ;  MARE = max(...)
# 三输出 var/accum/linear 均须通过组合 rtol+atol 判定。
# ============================================================================

import sys

import numpy as np

THRESHOLD = 2.0 ** -10          # 9.766e-4
RTOL = THRESHOLD
ATOL = THRESHOLD
# 信息项阈值（社区单标杆，仅打印参考）。
MERE_LIMIT = THRESHOLD
MARE_LIMIT = 10.0 * THRESHOLD


def load(actual_fp16_path, golden_fp32_path):
    actual = np.fromfile(actual_fp16_path, dtype=np.float16).astype(np.float64)
    golden = np.fromfile(golden_fp32_path, dtype=np.float32).astype(np.float64)
    return actual, golden


def main():
    items = [
        ("var",    "output/var_out.bin",    "output/golden_var.bin"),
        ("accum",  "output/accum_out.bin",  "output/golden_accum.bin"),
        ("linear", "output/linear_out.bin", "output/golden_linear.bin"),
    ]
    all_pass = True
    print(f"=== fp16 precision  [PASS = combined rtol+atol {RTOL:.3e} (spec.yaml)] ===")
    print(f"    (MERE/MARE community metric reported as info; MERE<{MERE_LIMIT:.3e}, "
          f"MARE<{MARE_LIMIT:.3e})")
    for name, act_p, gold_p in items:
        actual, golden = load(act_p, gold_p)
        if actual.shape != golden.shape:
            print(f"  [{name:7s}] ERROR: shape mismatch actual{actual.shape} vs golden{golden.shape}")
            all_pass = False
            continue
        abserr = np.abs(actual - golden)
        # 权威：组合 rtol+atol 逐元素
        ok_mask = abserr <= (ATOL + RTOL * np.abs(golden))
        npass = int(np.sum(ok_mask))
        ntot = actual.size
        ok = (npass == ntot)
        all_pass &= ok
        # 信息：MERE/MARE
        rel = abserr / (np.abs(golden) + 1e-7)
        mere, mare = float(np.mean(rel)), float(np.max(rel))
        max_abs = float(abserr.max())
        print(f"  [{name:7s}] combined rtol+atol: {npass}/{ntot} -> {'PASS' if ok else 'FAIL'}"
              f"   | max_abs_err={max_abs:.3e}  MERE={mere:.3e}  MARE={mare:.3e}")
        if not ok:
            bad = np.where(~ok_mask)[0]
            print(f"            {len(bad)} elem(s) exceed combined tol; "
                  f"max_abs_err_among_fails={float(abserr[bad].max()):.3e}")

    print("=== RESULT:", "PASS ===" if all_pass else "FAIL ===")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
