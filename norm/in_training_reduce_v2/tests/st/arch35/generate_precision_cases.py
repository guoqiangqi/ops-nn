#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate precision regressions; run with the repository golden and cross_check L1.

The six original names preserve TTK deterministic input recipes. The remaining
54 cases cover long R, C=1/7/9 dispatch boundaries and both input dtypes.
The separate full-AR matrix covers horizontal-reduction boundaries and retains
the observed normal-distribution failure's name, shape and data range. Run that
matrix with --input-dist normal --xpu-zero-upload to preserve its input recipe.
No tolerances or golden values are generated here.
"""

import argparse
from pathlib import Path
from generate_ndhwc_cases import row, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    original = [
        (
            "rebase_golden_smoke_nchw_f16_n1_c7_r131073",
            (1, 7, 1, 131073),
            "float16",
            "NCHW",
        ),
        (
            "rebase_golden_smoke_nchw_f32_n1_c7_r131073",
            (1, 7, 1, 131073),
            "float32",
            "NCHW",
        ),
        (
            "rebase_golden_smoke_nhwc_f32_n1_c7_r131073",
            (1, 1, 131073, 7),
            "float32",
            "NHWC",
        ),
        (
            "rebase_golden_ndhwc_smoke_float16_4",
            (1, 1, 1, 131073, 1),
            "float16",
            "NDHWC",
        ),
        ("rebase_golden_ndhwc_smoke_float16_5", (1, 17, 31, 33, 9), "float16", "NDHWC"),
        (
            "rebase_golden_ndhwc_smoke_float32_4",
            (1, 1, 1, 131073, 1),
            "float32",
            "NDHWC",
        ),
    ]
    cases = [row(*item) for item in original]
    for fmt in ("NCHW", "NHWC", "NDHWC"):
        for dtype in ("float16", "float32"):
            for r in (65537, 131073, 262145):
                for c in (1, 7, 9):
                    shape = (
                        (1, c, 1, r)
                        if fmt == "NCHW"
                        else ((1, 1, r, c) if fmt == "NHWC" else (1, 1, 1, r, c))
                    )
                    cases.append(
                        row(f"precision_{fmt}_{dtype}_r{r}_c{c}", shape, dtype, fmt)
                    )
    write(args.output_dir, "precision_regression", cases)

    full_ar = [
        row(
            "mixed_n_gen_nchw_f16_047_n1_c3_h63_w65",
            (1, 3, 63, 65),
            "float16",
            "NCHW",
            (-4.598643512505422, 4.303729794584264),
        )
    ]
    for fmt in ("NCHW", "NHWC", "NDHWC"):
        for dtype in ("float16", "float32"):
            for r in (1, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097):
                shape = (
                    (2, 3, 1, r)
                    if fmt == "NCHW"
                    else ((2, 1, r, 1) if fmt == "NHWC" else (2, 1, 1, r, 1))
                )
                full_ar.append(
                    row(f"full_ar_{fmt}_{dtype}_r{r}", shape, dtype, fmt, (-5, 5))
                )
    write(args.output_dir, "precision_full_ar", full_ar)


if __name__ == "__main__":
    main()
