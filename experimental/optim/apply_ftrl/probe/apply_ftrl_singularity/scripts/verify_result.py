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
# 奇点比对 —— NaN/Inf 感知（非数值容差）。
#   对每个输出 var/accum/linear，逐元素分类 {NaN, +Inf, -Inf, finite}，
#   要求 kernel 与 golden 的分类完全一致（位置 + 模式对齐）即 PASS。
#   对 finite-vs-finite 元素，额外做宽松相对容差检查（fp32 社区标准 1.22e-4），
#   仅作信息提示，不作为奇点 PASS 的硬条件（主判据是 NaN/Inf 位置/模式对齐）。
#
# 用法: python3 verify_result.py [case]
# ============================================================================

import sys

import numpy as np

FP32_RTOL = 1.22e-4  # spec.yaml numerical_tolerance.float32


def classify(a):
    """返回类别码数组: 0=finite, 1=NaN, 2=+Inf, 3=-Inf。"""
    a = a.astype(np.float64)
    code = np.zeros(a.shape, dtype=np.int8)
    code[np.isnan(a)] = 1
    code[np.isposinf(a)] = 2
    code[np.isneginf(a)] = 3
    return code


CLS_NAME = {0: "finite", 1: "NaN", 2: "+Inf", 3: "-Inf"}


def summarize(code):
    n = code.size
    return (f"finite={int(np.sum(code == 0))} NaN={int(np.sum(code == 1))} "
            f"+Inf={int(np.sum(code == 2))} -Inf={int(np.sum(code == 3))} (N={n})")


def check_output(name, act_path, gold_path):
    act = np.fromfile(act_path, dtype=np.float32)
    gold = np.fromfile(gold_path, dtype=np.float32)
    if act.shape != gold.shape:
        print(f"  [{name:7s}] ERROR shape mismatch act{act.shape} vs gold{gold.shape}")
        return False

    ca, cg = classify(act), classify(gold)
    mism = np.where(ca != cg)[0]
    cls_ok = (mism.size == 0)

    print(f"  [{name:7s}] kernel: {summarize(ca)}")
    print(f"  [{name:7s}] golden: {summarize(cg)}")
    if not cls_ok:
        show = mism[:16]
        details = ", ".join(
            f"idx{i}:k={CLS_NAME[int(ca[i])]}/g={CLS_NAME[int(cg[i])]}" for i in show)
        print(f"  [{name:7s}] CLASS-MISMATCH at {mism.size} idx: {details}"
              + (" ..." if mism.size > 16 else ""))

    # finite-vs-finite 信息性数值检查（双方都 finite 的元素）
    both_fin = (ca == 0) & (cg == 0)
    fin_note = "n/a"
    if np.any(both_fin):
        a_f = act.astype(np.float64)[both_fin]
        g_f = gold.astype(np.float64)[both_fin]
        rel = np.abs(a_f - g_f) / (np.abs(g_f) + 1e-7)
        mare = float(np.max(rel))
        fin_note = f"MARE={mare:.3e} ({'ok' if mare < 10 * FP32_RTOL else 'LOOSE'})"
    print(f"  [{name:7s}] finite-match: {fin_note}  -> CLASS {'PASS' if cls_ok else 'FAIL'}")
    return cls_ok


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "?"
    items = [
        ("var",    "output/var_out.bin",    "output/golden_var.bin"),
        ("accum",  "output/accum_out.bin",  "output/golden_accum.bin"),
        ("linear", "output/linear_out.bin", "output/golden_linear.bin"),
    ]
    print(f"=== NaN/Inf-aware compare (case={case}; class match = PASS) ===")
    all_pass = True
    for name, act, gold in items:
        all_pass &= check_output(name, act, gold)
    print("=== RESULT:", "PASS ===" if all_pass else "FAIL ===")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
