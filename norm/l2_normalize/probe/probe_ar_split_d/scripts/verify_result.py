# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# ============================================================================
# l2_normalize AR_SPLIT_D 穿刺 —— 精度验证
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

rows = int(os.environ.get("L2N_ROWS", "8"))
cols = int(os.environ.get("L2N_COLS", "65536"))
eps = float(os.environ.get("L2N_EPS", "1e-4"))


def verify(output_path, input_path):
    output = np.fromfile(output_path, dtype=np.float16)
    x = np.fromfile(input_path, dtype=np.float16)
    if output.shape != x.shape:
        print(f"[FAIL] shape mismatch: output {output.shape} vs input {x.shape}")
        return False

    x2d = x.reshape(rows, cols)
    out2d = output.reshape(rows, cols)

    # FP64 golden（先 max 后 sqrt）与实际值均升 FP64 比对
    golden16 = compute_golden(x2d, eps)
    golden = golden16.astype(np.float64)
    actual = out2d.astype(np.float64)

    diff = np.abs(actual - golden)
    tol = ATOL + RTOL * np.abs(golden)
    matched = diff <= tol
    matched_ratio = float(np.mean(matched))
    max_abs_error = float(np.max(diff))

    # 每行统计（跨 chunk partial 累加正确性的行级观测）
    per_row_bad = np.sum(~matched, axis=1)
    ok = (matched_ratio >= REQUIRED_MATCHED_RATIO) and (
        max_abs_error <= MAX_ABS_ERROR_LIMIT
    )

    print(f"[verify] shape=[{rows}, {cols}], dtype=float16, axis=[1], eps={eps}")
    print(
        f"[verify] matched_ratio = {matched_ratio:.8f} (required >= {REQUIRED_MATCHED_RATIO})"
    )
    print(
        f"[verify] max_abs_error = {max_abs_error:.8f} (limit <= {MAX_ABS_ERROR_LIMIT})"
    )
    print(f"[verify] mean_abs_error = {float(np.mean(diff)):.8e}")
    bad_rows = np.nonzero(per_row_bad)[0]
    if len(bad_rows) > 0:
        print(
            f"[verify] rows with unmatched elements: {len(bad_rows)}/{rows}, worst row "
            f"#{int(bad_rows[0])} has {int(per_row_bad[bad_rows[0]])} unmatched"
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
