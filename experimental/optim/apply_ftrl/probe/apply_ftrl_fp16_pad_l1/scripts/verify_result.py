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
# 精度比对 — fp16 浮点计算类社区标准（MERE/MARE，单标杆，spec.yaml §4.4）
#   Threshold = 2^-10 ≈ 9.77e-4
#   PASS 判定: MERE < Threshold 且 MARE < 10×Threshold
#   MERE = mean(|actual-golden| / (|golden|+1e-7))
#   MARE = max (|actual-golden| / (|golden|+1e-7))
# 三输出 var/accum/linear 均须通过。
# ============================================================================

import sys

import numpy as np

THRESHOLD = 2.0 ** -10          # 9.766e-4
MERE_LIMIT = THRESHOLD
MARE_LIMIT = 10.0 * THRESHOLD


def metrics(actual_fp16_path, golden_fp32_path):
    actual = np.fromfile(actual_fp16_path, dtype=np.float16).astype(np.float64)
    golden = np.fromfile(golden_fp32_path, dtype=np.float32).astype(np.float64)
    if actual.shape != golden.shape:
        return None, None, f"shape mismatch actual{actual.shape} vs golden{golden.shape}"
    rel = np.abs(actual - golden) / (np.abs(golden) + 1e-7)
    return float(np.mean(rel)), float(np.max(rel)), None


def main():
    items = [
        ("var",    "output/var_out.bin",    "output/golden_var.bin"),
        ("accum",  "output/accum_out.bin",  "output/golden_accum.bin"),
        ("linear", "output/linear_out.bin", "output/golden_linear.bin"),
    ]
    all_pass = True
    print(f"=== fp16 precision (MERE<{MERE_LIMIT:.3e}, MARE<{MARE_LIMIT:.3e}) ===")
    for name, act, gold in items:
        mere, mare, err = metrics(act, gold)
        if err is not None:
            print(f"  [{name:7s}] ERROR: {err}")
            all_pass = False
            continue
        ok = (mere < MERE_LIMIT) and (mare < MARE_LIMIT)
        all_pass &= ok
        print(f"  [{name:7s}] MERE={mere:.3e}  MARE={mare:.3e}  -> {'PASS' if ok else 'FAIL'}")

    print("=== RESULT:", "PASS ===" if all_pass else "FAIL ===")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
