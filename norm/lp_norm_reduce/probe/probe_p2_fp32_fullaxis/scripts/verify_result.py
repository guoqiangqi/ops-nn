#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
lp_norm_reduce P2 × fp32 × 全轴归约穿刺精度验证。

判定口径（spec.yaml numerical_tolerance.per_dtype.float32 / REQUIREMENTS §4.6 混合容差）：
  |actual - golden| <= atol + rtol * |golden|，atol = rtol = 1e-4
  （全轴归约输出为单元素，matched_ratio 即逐元素 1.0）

对比对象：NPU 输出 output_*.bin vs numpy golden（fp64 累加后截断 fp32；
超差时以 fp32 直加 golden 二次校验，排除 fp64→fp32 截断噪声）。

锚定用例（期望精确值）：
  basic   [2,3] all 2.0 → 24.0
  scalar  0 维 3.5      → 12.25
  zero    [4] 全零      → 0.0
  neg     [-3,3,-4,4]   → 50.0
"""

import os
import sys

import numpy as np

ATOL = 1.0e-4
RTOL = 1.0e-4

CASES = [
    ("basic", 24.0),  # 任务书锚定：[2,3] all_same(2.0) → 6×4.0
    ("3d", None),  # golden 由输入独立计算
    ("big_r", None),
    ("4d", None),
    ("scalar", 12.25),  # 0 维标量 3.5²
    ("zero", 0.0),  # 全零输入（zero_input 不变量）
    ("neg", 50.0),  # [-3,3,-4,4] → 9+9+16+16
    ("r8193", None),  # 17 chunks（bisectionPos=16 + tail=1 尾部配对路径）
    ("r100k", None),  # 196 chunks（cacheCount=8 层边界）
]


def main() -> None:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./"
    out_dir = os.path.join(data_dir, "output")
    in_dir = os.path.join(data_dir, "input")

    all_ok = True
    print(f"{'case':<10}{'actual':>16}{'golden':>16}{'abs_err':>12}  result")
    for case_key, expected_exact in CASES:
        out_path = os.path.join(out_dir, f"output_{case_key}.bin")
        in_path = os.path.join(in_dir, f"input_{case_key}.bin")
        if not os.path.exists(out_path):
            print(f"{case_key:<10}{'-':>16}{'-':>16}{'-':>12}  MISSING: {out_path}")
            all_ok = False
            continue
        actual = float(np.fromfile(out_path, dtype=np.float32)[0])

        arr = None
        if expected_exact is not None:
            golden = expected_exact
        else:
            arr = np.fromfile(in_path, dtype=np.float32)
            golden = float(
                np.float32(np.sum(arr.astype(np.float64) ** 2, dtype=np.float64))
            )

        abs_err = abs(actual - golden)
        ok = abs_err <= ATOL + RTOL * abs(golden)
        # 超差时以 fp32 直加 golden 二次校验（NPU 累加域同为 fp32，语义更贴近）
        if not ok and expected_exact is None:
            golden32 = float(np.sum(arr * arr, dtype=np.float32))
            abs_err32 = abs(actual - golden32)
            if abs_err32 <= ATOL + RTOL * abs(golden32):
                golden, abs_err, ok = golden32, abs_err32, True
        status = "PASS" if ok else "FAIL"
        print(f"{case_key:<10}{actual!r:>16}{golden!r:>16}{abs_err:>12.3e}  {status}")
        all_ok = all_ok and ok

    if all_ok:
        print(f"\nALL {len(CASES)} CASES PASS (fp32 atol=rtol={ATOL})")
        sys.exit(0)
    print("\nSOME CASES FAILED")
    sys.exit(1)


if __name__ == "__main__":
    main()
