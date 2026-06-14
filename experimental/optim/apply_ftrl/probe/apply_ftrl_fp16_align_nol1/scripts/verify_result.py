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
# ApplyFtrl 模板穿刺精度验证 —— FLOAT16 浮点计算类社区标准（单标杆）
#   阈值 Threshold = 2^-10 ≈ 9.77e-4（REQUIREMENTS §4.4 / spec numerical_tolerance）
#   MERE = avg(|actual-golden|/(|golden|+1e-7))  < Threshold
#   MARE = max(|actual-golden|/(|golden|+1e-7))  < 10*Threshold
#   三个输出 var/accum/linear 均参与比对。
# ============================================================================

import numpy as np

THRESHOLD = 2.0 ** -10          # 9.7656e-4
EPS = 1e-7

OUT_DTYPE = np.float16          # NPU 输出 dtype
GOLDEN_DTYPE = np.float32       # golden 落盘 dtype（fp32 高精度参考）


def metric(actual_f16_path, golden_f32_path, name):
    actual = np.fromfile(actual_f16_path, dtype=OUT_DTYPE).astype(np.float64)
    golden = np.fromfile(golden_f32_path, dtype=GOLDEN_DTYPE).astype(np.float64)
    if actual.shape != golden.shape:
        print(f"[{name}] SHAPE MISMATCH actual={actual.shape} golden={golden.shape}")
        return False, None, None
    rel = np.abs(actual - golden) / (np.abs(golden) + EPS)
    mere = float(np.mean(rel))
    mare = float(np.max(rel))
    ok = (mere < THRESHOLD) and (mare < 10.0 * THRESHOLD)
    max_abs = float(np.max(np.abs(actual - golden)))
    status = "PASS" if ok else "FAIL"
    print(f"[{name}] {status}  MERE={mere:.3e} (<{THRESHOLD:.3e})  "
          f"MARE={mare:.3e} (<{10*THRESHOLD:.3e})  max_abs={max_abs:.3e}")
    return ok, mere, mare


def main():
    cases = [
        ("output/var_out.bin",    "output/golden_var.bin",    "var"),
        ("output/accum_out.bin",  "output/golden_accum.bin",  "accum"),
        ("output/linear_out.bin", "output/golden_linear.bin", "linear"),
    ]
    all_ok = True
    for actual, golden, name in cases:
        ok, _, _ = metric(actual, golden, name)
        all_ok = all_ok and ok
    print("=" * 60)
    if all_ok:
        print("Verification PASSED (all 3 outputs within FLOAT16 community tolerance)")
        return 0
    print("Verification FAILED")
    return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
