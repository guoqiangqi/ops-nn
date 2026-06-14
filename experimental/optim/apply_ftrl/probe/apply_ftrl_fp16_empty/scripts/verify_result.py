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
# ApplyFtrl 穿刺验证: 场景 A (空 Tensor 安全直返) + 场景 B (非空对照精度)。
# ============================================================================

import sys
import numpy as np

DT = np.float16
# 对照场景容差: fp16 计算类社区单标杆 (spec rtol/atol=9.77e-4) 适度放宽,
# 因 ln/exp/div 链式 fp16 round-trip 误差放大; 对照目的是确认非空路径正常 (非精度验收)。
RTOL = 2e-2
ATOL = 2e-2


def check_empty():
    try:
        with open("output/empty_status.txt") as f:
            status = f.read().strip()
    except FileNotFoundError:
        print("[场景 A] FAIL: 缺少 output/empty_status.txt (kernel 可能未运行)")
        return False
    ok = (status == "PASS")
    print(f"[场景 A] 空 Tensor 安全直返: {status} ({'通过' if ok else '失败'})")
    return ok


def check_one(name, out_path, golden_path):
    out = np.fromfile(out_path, dtype=DT).astype(np.float32)
    gold = np.fromfile(golden_path, dtype=DT).astype(np.float32)
    if out.shape != gold.shape:
        print(f"  {name}: FAIL shape {out.shape} vs golden {gold.shape}")
        return False
    if np.any(~np.isfinite(out)):
        print(f"  {name}: FAIL 含 NaN/Inf -> {out}")
        return False
    diff = np.abs(out - gold)
    tol = ATOL + RTOL * np.abs(gold)
    ok = np.all(diff <= tol)
    print(f"  {name}: {'PASS' if ok else 'FAIL'} max_diff={diff.max():.5f}")
    print(f"      kernel={out}")
    print(f"      golden={gold}")
    return ok


def check_control():
    print("[场景 B] 非空对照 (6 元素 fp16) 精度比对:")
    r1 = check_one("var   ", "output/var_out.bin",    "output/golden_var.bin")
    r2 = check_one("accum ", "output/accum_out.bin",  "output/golden_accum.bin")
    r3 = check_one("linear", "output/linear_out.bin", "output/golden_linear.bin")
    return r1 and r2 and r3


if __name__ == "__main__":
    a = check_empty()
    b = check_control()
    print()
    if a and b:
        print("Verification PASSED! (空 Tensor 安全直返 + 非空对照精度达标)")
        sys.exit(0)
    else:
        print("Verification FAILED!")
        sys.exit(1)
