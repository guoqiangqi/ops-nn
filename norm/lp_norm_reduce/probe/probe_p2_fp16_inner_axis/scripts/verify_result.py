#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
verify_result.py — lp_norm_reduce P2 × fp16 穿刺精度验证

验收口径（REQUIREMENTS §4.6 / spec.yaml numerical_tolerance.per_dtype.float16）：
  |actual - golden| <= atol + rtol * |golden|，atol = rtol = 1e-3，matched_ratio = 1.0

附加验证点：
  1. 输出 shape 正确：[2,3]×axes=[-1] → 输出 [2]（keepdim=false）；[4,100]×axes=[-1] → [4]
  2. 负轴归一：axes=[-1] 与 axes=[1] 输出逐位一致（bitwise，同输入同 tiling）
"""

import os
import sys

import numpy as np

ATOL = 1e-3
RTOL = 1e-3


def read_bin(path, dtype=np.float16):
    arr = np.fromfile(path, dtype=dtype)
    if arr.size == 0:
        raise RuntimeError(f"empty output file: {path}")
    return arr


def compare(tag, actual, golden):
    """混合容差比对：|actual-golden| <= atol + rtol*|golden|，全部元素必须达标。"""
    a = actual.astype(np.float64)
    g = golden.astype(np.float64)
    err = np.abs(a - g)
    tol = ATOL + RTOL * np.abs(g)
    ok = err <= tol
    matched = float(np.mean(ok))
    maxAbs = float(np.max(err)) if err.size else 0.0
    print(
        f"[{tag}] elements={a.size} matched_ratio={matched:.4f} max_abs_err={maxAbs:.6e}"
    )
    for i in np.where(~ok)[0][:8]:
        print(
            f"  MISMATCH[{i}]: actual={a[i]:.6f} golden={g[i]:.6f} err={err[i]:.6e} tol={tol[i]:.6e}"
        )
    if matched < 1.0:
        print(f"[{tag}] FAILED: matched_ratio={matched} < 1.0")
        return False
    print(f"[{tag}] PASS (atol={ATOL}, rtol={RTOL})")
    return True


def main():
    base = os.environ.get("PROBE_DATA_DIR", "./")

    results = []

    # ---- case_axis_neg：[2,3]×axes=[-1] → 输出 shape [2] ----
    out_neg = read_bin(os.path.join(base, "output", "output_axis_neg.bin"))
    gold_neg = read_bin(os.path.join(base, "golden", "golden_axis_neg.bin"))
    if out_neg.size != 2:
        print(
            f"[shape] output_axis_neg size {out_neg.size} != 2 (expect [2] for [2,3]x axes=[-1], keepdim=false)"
        )
        results.append(False)
    else:
        print("[shape] output_axis_neg size = 2 (expect [2]) OK")
    results.append(compare("case_axis_neg", out_neg, gold_neg))

    # ---- case_axis_pos：axes=[1]，与 axes=[-1] 输出逐位一致（负轴归一） ----
    out_pos = read_bin(os.path.join(base, "output", "output_axis_pos.bin"))
    if out_pos.size != 2:
        print(f"[shape] output_axis_pos size {out_pos.size} != 2")
        results.append(False)
    if np.array_equal(out_neg.view(np.uint16), out_pos.view(np.uint16)):
        print(
            "[neg_axis_norm] axes=[-1] output bitwise-identical to axes=[1] output: OK"
        )
        results.append(True)
    else:
        print("[neg_axis_norm] FAILED: axes=[-1] vs axes=[1] outputs differ")
        print(f"  axes=[-1]: {out_neg}")
        print(f"  axes=[ 1]: {out_pos}")
        results.append(False)
    results.append(compare("case_axis_pos", out_pos, gold_neg))

    # ---- case_r100：[4,100]×axes=[-1] → 输出 shape [4]（R 尾块非对齐 padding） ----
    out_r100 = read_bin(os.path.join(base, "output", "output_r100.bin"))
    gold_r100 = read_bin(os.path.join(base, "golden", "golden_r100.bin"))
    if out_r100.size != 4:
        print(
            f"[shape] output_r100 size {out_r100.size} != 4 (expect [4] for [4,100]x axes=[-1])"
        )
        results.append(False)
    else:
        print("[shape] output_r100 size = 4 (expect [4]) OK")
    results.append(compare("case_r100", out_r100, gold_r100))

    if all(results):
        print("=== ALL CASES PASS ===")
        return 0
    print("=== SOME CASES FAILED ===")
    return 1


if __name__ == "__main__":
    sys.exit(main())
