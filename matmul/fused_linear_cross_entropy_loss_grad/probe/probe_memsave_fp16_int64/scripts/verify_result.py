# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on using this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
probe_memsave_fp16_int64 — 精度验证（ops-precision-standard 浮点计算类混合容差）

用法：python3 verify_result.py <caseDir> [moreCaseDir ...]

判据（spec.yaml numerical_tolerance.per_dtype.float16）：
  逐元素 |actual − golden| ≤ atol + rtol·|golden|，rtol = atol = 1.953125e-3（2^-9）
  required_matched_ratio = 0.99 且 max_abs_error ≤ 0.1（两输出独立判定）
"""
import os
import sys

import numpy as np

RTOL = 1.953125e-3
ATOL = 1.953125e-3
REQUIRED_RATIO = 0.99
MAX_ABS_LIMIT = 0.1


def check_one(case_dir, out_name, golden_name):
    out_path = os.path.join(case_dir, "output", out_name)
    golden_path = os.path.join(case_dir, golden_name)
    actual = np.fromfile(out_path, dtype=np.float16)
    golden = np.fromfile(golden_path, dtype=np.float16)
    if actual.size != golden.size:
        print(f"[FAIL] {case_dir} {out_name}: size mismatch actual={actual.size} golden={golden.size}")
        return False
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
    return ok


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    all_ok = True
    for case_dir in sys.argv[1:]:
        for out_name, golden_name in (("input_grad.bin", "golden_input_grad.bin"),
                                      ("weight_grad.bin", "golden_weight_grad.bin")):
            if not check_one(case_dir, out_name, golden_name):
                all_ok = False
    print("verify_result:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
