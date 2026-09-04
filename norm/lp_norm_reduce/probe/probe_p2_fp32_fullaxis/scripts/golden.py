#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
lp_norm_reduce P2 分支 golden（numpy 独立实现 Σx²，spec.yaml math_semantics.formula 切片）。

golden 实现与算子解耦：输入与输出均为 fp32 raw bin（little-endian），
求和在 fp64 域完成后再截断回 fp32（对照 NPU fp32 累加误差应在容差内）。
"""

import sys

import numpy as np


def golden_sum_sq_fp32(input_path: str) -> np.float32:
    arr = np.fromfile(input_path, dtype=np.float32)
    acc = np.sum(arr.astype(np.float64) ** 2, dtype=np.float64)
    return np.float32(acc)


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: golden.py <input.bin> <output.bin>")
        sys.exit(2)
    res = golden_sum_sq_fp32(sys.argv[1])
    np.asarray(res, dtype=np.float32).tofile(sys.argv[2])
    print(f"golden Σx² (fp32) = {res!r}")


if __name__ == "__main__":
    main()
