# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details when using this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
probe_large_bt_precision — 精度验证 + 确定性双跑 + BT 误差趋势汇总

用法：python3 verify_result.py <caseDir1> <caseDir2> ...

判据（spec.yaml numerical_tolerance.per_dtype.float16）：
  逐元素 |actual − golden| ≤ atol + rtol·|golden|，rtol = atol = 1.953125e-3（2^-9）
  required_matched_ratio = 0.99 且 max_abs_error ≤ 0.1（两输出独立判定）

确定性（spec.yaml determinism）：同配置双跑（output/*.bin vs output/*_run2.bin）bitwise 一致。

趋势：按 caseDir 中 params.txt 的 BT 汇总 weightGrad max_abs_error（对 BT 维求和的规约型输出，
绝对误差随 BT 近似线性累积的验证对象），输出 BT → 误差趋势表。
"""
import os
import sys

import numpy as np

RTOL = 1.953125e-3
ATOL = 1.953125e-3
REQUIRED_RATIO = 0.99
MAX_ABS_LIMIT = 0.1


def read_bt(case_dir):
    with open(os.path.join(case_dir, "input", "params.txt")) as f:
        return int(f.read().split()[0])


def check_tolerance(case_dir, out_name, golden_name):
    """混合容差判定，返回 (ok, ratio, max_abs)。"""
    out_path = os.path.join(case_dir, "output", out_name)
    golden_path = os.path.join(case_dir, golden_name)
    actual = np.fromfile(out_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)
    if actual.size != golden.size:
        print(f"[FAIL] {case_dir} {out_name}: size mismatch actual={actual.size} golden={golden.size}")
        return False, 0.0, float("inf")
    a64 = actual.astype(np.float64)
    g64 = golden.astype(np.float64)
    diff = np.abs(a64 - g64)
    tol = ATOL + RTOL * np.abs(g64)
    matched = diff <= tol
    ratio = float(matched.mean())
    max_abs = float(diff.max())
    ok = (ratio >= REQUIRED_RATIO) and (max_abs <= MAX_ABS_LIMIT)
    print(f"[{'PASS' if ok else 'FAIL'}] {case_dir} {out_name}: "
          f"matched_ratio={ratio:.6f}({matched.sum()}/{a64.size}) max_abs_err={max_abs:.6e} "
          f"(limit={MAX_ABS_LIMIT})")
    if not ok and a64.size <= 4096:
        bad = np.where(~matched)[0]
        print(f"       first mismatches (idx, actual, golden): "
              f"{[(int(i), float(a64[i]), float(g64[i])) for i in bad[:8]]}")
    return ok, ratio, max_abs


def check_determinism(case_dir, out_name, run2_name):
    """同配置双跑 bitwise 一致性。"""
    p1 = os.path.join(case_dir, "output", out_name)
    p2 = os.path.join(case_dir, "output", run2_name)
    if not (os.path.exists(p1) and os.path.exists(p2)):
        print(f"[FAIL] {case_dir} {out_name}: run2 output missing")
        return False
    with open(p1, "rb") as f1, open(p2, "rb") as f2:
        b1, b2 = f1.read(), f2.read()
    ok = (b1 == b2)
    print(f"[{'PASS' if ok else 'FAIL'}] {case_dir} {out_name}: determinism double-run bitwise "
          f"{'IDENTICAL' if ok else 'DIFFERENT'} ({len(b1)}B vs {len(b2)}B)")
    return ok


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    case_dirs = sys.argv[1:]
    all_ok = True
    trend = []  # (bt, ig_max_abs, wg_max_abs, ig_ok, wg_ok, det_ok)

    for case_dir in case_dirs:
        bt = read_bt(case_dir)
        ig_ok, _, ig_max = check_tolerance(case_dir, "inputgrad.bin", "golden_input_grad.bin")
        wg_ok, _, wg_max = check_tolerance(case_dir, "weightgrad.bin", "golden_weight_grad.bin")
        det_ig = check_determinism(case_dir, "inputgrad.bin", "inputgrad_run2.bin")
        det_wg = check_determinism(case_dir, "weightgrad.bin", "weightgrad_run2.bin")
        det_ok = det_ig and det_wg
        all_ok = all_ok and ig_ok and wg_ok and det_ok
        trend.append((bt, ig_max, wg_max, ig_ok, wg_ok, det_ok))

    # ── BT → weightGrad 误差趋势表（spec notes：绝对误差随 BT 近似线性累积的验证）──
    trend.sort()
    print("\n=== BT error trend (weightGrad = reduction over K=BT, fp16 tol: max_abs<=0.1) ===")
    print(f"{'BT':>8} | {'ig_max_abs':>12} | {'wg_max_abs':>12} | {'ig_tol':>7} | {'wg_tol':>7} | "
          f"{'determ':>7}")
    for bt, ig_max, wg_max, ig_ok, wg_ok, det_ok in trend:
        print(f"{bt:>8} | {ig_max:>12.6e} | {wg_max:>12.6e} | {'PASS' if ig_ok else 'FAIL':>7} | "
              f"{'PASS' if wg_ok else 'FAIL':>7} | {'PASS' if det_ok else 'FAIL':>7}")
    if len(trend) >= 2:
        b0, b1 = trend[0][0], trend[-1][0]
        e0, e1 = trend[0][2], trend[-1][2]
        if e0 > 0:
            print(f"trend: BT {b0}→{b1} (x{b1 / b0:.1f}), wg_max_abs {e0:.6e}→{e1:.6e} "
                  f"(x{e1 / e0:.2f}) — {'sub-linear/sqrt-like' if e1 / e0 <= (b1 / b0) ** 0.6 else 'linear-ish'} "
                  f"growth; all far below 0.1 hard limit: "
                  f"{'YES' if max(t[2] for t in trend) < 0.1 else 'NO'}")
    print("\nverify_result:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
