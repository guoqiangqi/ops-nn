#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""probe_multi_seg 精度验证 + 确定性验证。

精度：FP64 golden（canndev 公式，先 max(sq,eps) 后 sqrt），float16 混合容差
      |actual-golden| <= atol + rtol*|golden|，matched_ratio >= 0.99，max_abs_error <= 0.1
      （spec.yaml numerical_tolerance.per_dtype.float16）。
确定性：同一 tiling 重复执行 >= 2 次，输出 bitwise 一致
      （spec.yaml determinism.bitwise_reproducible）。

用法：
  python3 verify_result.py <run1_dir> [run2_dir]
    run1_dir/run2_dir: 两次仿真运行各自的 output 目录（缺省 run2 时不做确定性比对）
"""

import os
import sys

import numpy as np

CASES = [
    ("bc4", (2, 3, 4), (0, 2), 1e-4),
    ("arar_2grp", (2, 3, 4, 5), (1, 3), 0.0),
    ("rar_ara", (2, 3, 4, 5), (0, 2), 1e-4),
    ("ararar_5d", (2, 3, 4, 5, 6), (0, 2, 4), 1e-4),
    ("arar_8d", (2, 2, 2, 2, 2, 2, 2, 2), (1, 3, 5, 7), 1e-4),
    ("ara_rowsplit", (2, 3, 300, 4), (0, 2), 1e-4),
    ("ar_colsplit", (3, 4, 8000), (0, 2), 1e-4),
    ("ar_rowsplit", (2, 1024, 4), (0, 2), 1e-4),
    ("ara_colsplit", (2, 3, 10, 2048), (0, 2), 1e-4),
]

RTOL = 0.001953125
ATOL = 0.001953125
MATCHED_RATIO_REQ = 0.99
MAX_ABS_ERR_LIMIT = 0.1


def golden_fp64(x_f16: np.ndarray, shape, axes, eps) -> np.ndarray:
    """FP64 canndev 公式 golden：先 max(square_sum, eps) 后 sqrt（公式顺序红线）。"""
    x = x_f16.astype(np.float64).reshape(shape)
    sq = x * x
    s = sq.sum(axis=tuple(axes), keepdims=True)
    den = np.sqrt(np.maximum(s, eps))
    y = x / den
    return y.reshape(-1)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    run1 = sys.argv[1]
    run2 = sys.argv[2] if len(sys.argv) > 2 else None

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    in_dir = os.path.join(base_dir, "build", "input")

    overall_ok = True
    print(
        f"{'case':15s} {'n':>8s} {'matched':>8s} {'max_abs':>10s} {'bitwise':>7s}  verdict"
    )
    for idx, (name, shape, axes, eps) in enumerate(CASES, start=1):
        x = np.fromfile(os.path.join(in_dir, f"input_case{idx}.bin"), dtype=np.float16)
        out1_path = os.path.join(run1, f"output_case{idx}.bin")
        if not os.path.exists(out1_path):
            print(f"[case {idx}] {name:13s} MISSING output: {out1_path}")
            overall_ok = False
            continue
        actual = np.fromfile(out1_path, dtype=np.float16)
        g = golden_fp64(x, shape, axes, eps)

        if actual.size != g.size:
            print(
                f"[case {idx}] {name:13s} SIZE MISMATCH actual={actual.size} golden={g.size}"
            )
            overall_ok = False
            continue

        err = np.abs(actual.astype(np.float64) - g)
        thr = ATOL + RTOL * np.abs(g)
        matched = (err <= thr).mean()
        max_abs = float(err.max())

        bitwise_str = "n/a"
        if run2 is not None:
            out2_path = os.path.join(run2, f"output_case{idx}.bin")
            if not os.path.exists(out2_path):
                bitwise_str = "MISS"
                overall_ok = False
            else:
                out2 = np.fromfile(out2_path, dtype=np.float16)
                same = (out2.size == actual.size) and np.array_equal(
                    out2.view(np.uint16), actual.view(np.uint16)
                )
                bitwise_str = "OK" if same else "DIFF"
                if not same:
                    overall_ok = False

        ok = (matched >= MATCHED_RATIO_REQ) and (max_abs <= MAX_ABS_ERR_LIMIT)
        if not ok:
            overall_ok = False
        print(
            f"[case {idx}] {name:13s} {g.size:8d} {matched:8.4f} {max_abs:10.6f} {bitwise_str:>7s}  "
            f"{'PASS' if ok else 'FAIL'}"
        )

    print("=" * 72)
    if overall_ok:
        print("VERDICT: ALL PASS" + (" (incl. determinism)" if run2 else ""))
        return 0
    print("VERDICT: FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
