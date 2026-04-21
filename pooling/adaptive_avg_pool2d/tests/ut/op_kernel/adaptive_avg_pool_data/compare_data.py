#!/usr/bin/env python3
# coding: utf-8
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
from pathlib import Path

import numpy as np


ABS_TOL = 1e-5
REL_TOL = 5e-2
PREVIEW_COUNT = 20


def main(actual_path, golden_path):
    print("[compare] start")
    actual_path = Path(actual_path).resolve()
    golden_path = Path(golden_path).resolve()
    actual = np.fromfile(actual_path, dtype=np.float16).astype(np.float32)
    golden = np.fromfile(golden_path, dtype=np.float16).astype(np.float32)
    if actual.shape != golden.shape:
        print(f"shape mismatch: actual={actual.shape}, golden={golden.shape}")
        return 1

    preview_count = min(PREVIEW_COUNT, actual.size, golden.size)
    preview_equal = np.isclose(
        actual[:preview_count], golden[:preview_count], atol=ABS_TOL, rtol=REL_TOL
    )
    diff = np.abs(actual - golden)
    max_idx = int(np.argmax(diff)) if actual.size > 0 else -1
    max_diff = float(diff[max_idx]) if actual.size > 0 else 0.0
    print(f"actual_path={actual_path}")
    print(f"golden_path={golden_path}")
    print(f"[compare] total_elements={actual.size}")
    print(f"first_{preview_count}_actual={actual[:preview_count].tolist()}")
    print(f"first_{preview_count}_golden={golden[:preview_count].tolist()}")
    print(f"first_{preview_count}_same={preview_equal.tolist()}")
    print(f"[compare] max_abs_diff={max_diff}, max_abs_diff_idx={max_idx}")

    if not np.allclose(actual, golden, atol=ABS_TOL, rtol=REL_TOL):
        print(
            f"compare failed: idx={max_idx}, actual={actual[max_idx]}, golden={golden[max_idx]}, "
            f"abs_diff={diff[max_idx]}"
        )
        return 1
    print("[compare] compare passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
