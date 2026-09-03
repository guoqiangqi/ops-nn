# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# ============================================================================
# l2_normalize ARA_STRIDED 穿刺 —— 精度验证
#
# 验收口径（spec numerical_tolerance.per_dtype / float16）：
#   混合容差:  abs(actual - golden) <= atol + rtol * abs(golden)
#   rtol = atol = 0.001953125 (2^-9)
#   matched_ratio >= 0.99
#   max_abs_error <= 0.1
# golden：FP64 现算（canndev 公式：先 max(sq,eps) 后 sqrt），比对时升 FP64。
# ============================================================================

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import compute_golden

RTOL = 0.001953125
ATOL = 0.001953125
REQUIRED_MATCHED_RATIO = 0.99
MAX_ABS_ERROR_LIMIT = 0.1

a1 = int(os.environ.get("L2N_A1", "4"))
r = int(os.environ.get("L2N_R", "64"))
a0 = int(os.environ.get("L2N_A0", "128"))
eps = float(os.environ.get("L2N_EPS", "1e-4"))


def verify(output_path, input_path):
    output = np.fromfile(output_path, dtype=np.float16)
    x = np.fromfile(input_path, dtype=np.float16)
    if output.shape != x.shape:
        print(f"[FAIL] shape mismatch: output {output.shape} vs input {x.shape}")
        return False

    x3d = x.reshape(a1, r, a0)
    out3d = output.reshape(a1, r, a0)

    # FP64 golden（先 max 后 sqrt）与实际值均升 FP64 比对
    golden16 = compute_golden(x3d, eps, axis=(1,))
    golden = golden16.astype(np.float64)
    actual = out3d.astype(np.float64)

    diff = np.abs(actual - golden)
    tol = ATOL + RTOL * np.abs(golden)
    matched = diff <= tol
    matched_ratio = float(np.mean(matched))
    max_abs_error = float(np.max(diff))

    # 每个归约组（a1, a0 列）统计（跨批 partial 累加正确性的组级观测）
    per_group_bad = np.sum(~matched, axis=1)  # [a1, a0] 每组未匹配元素数
    ok = (matched_ratio >= REQUIRED_MATCHED_RATIO) and (
        max_abs_error <= MAX_ABS_ERROR_LIMIT
    )

    print(f"[verify] shape=[{a1}, {r}, {a0}], dtype=float16, axis=[1], eps={eps}")
    print(
        f"[verify] matched_ratio = {matched_ratio:.8f} (required >= {REQUIRED_MATCHED_RATIO})"
    )
    print(
        f"[verify] max_abs_error = {max_abs_error:.8f} (limit <= {MAX_ABS_ERROR_LIMIT})"
    )
    print(f"[verify] mean_abs_error = {float(np.mean(diff)):.8e}")
    bad_groups = np.nonzero(per_group_bad.reshape(a1, a0))
    if len(bad_groups[0]) > 0:
        print(
            f"[verify] groups with unmatched elements: {len(bad_groups[0])}/{a1 * a0}, worst group "
            f"(a1=#{int(bad_groups[0][0])}, a0=#{int(bad_groups[1][0])}) has "
            f"{int(per_group_bad.reshape(a1, a0)[bad_groups[0][0], bad_groups[1][0]])} unmatched"
        )
    print(f"[verify] RESULT: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_result.py <output.bin> [input_x.bin]")
        sys.exit(1)
    out = sys.argv[1]
    inp = sys.argv[2] if len(sys.argv) > 2 else "input/input_x.bin"
    sys.exit(0 if verify(out, inp) else 1)
