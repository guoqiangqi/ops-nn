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

import sys
import numpy as np
import ml_dtypes


def gen_golden_data_simple(dtype):
    rng = np.random.default_rng(0)
    shape = (128, 59)
    var = rng.standard_normal(shape, dtype=np.float32)
    indices = rng.integers(0, 59, shape, dtype=np.int64)
    src = rng.standard_normal(shape, dtype=np.float32)

    if dtype == "float16":
        var = var.astype(np.float16)
        src = src.astype(np.float16)

    if dtype == "bfloat16":
        var = var.astype(ml_dtypes.bfloat16)
        src = src.astype(ml_dtypes.bfloat16)

    if dtype == "int32":
        var = rng.standard_normal((4, 5), dtype=np.float32)
        indices = rng.integers(0, 5, (4, 1), dtype=np.int64)
        src = rng.standard_normal((4, 3), dtype=np.float32)
        var = var.astype(np.int32)
        src = src.astype(np.int32)

    if dtype == "int8":
        var = var.astype(np.int8)
        src = src.astype(np.int8)

    if dtype == "uint8":
        var = var.astype(np.uint8)
        src = src.astype(np.uint8)

    var.tofile("./var.bin")
    indices.tofile("./indices.bin")
    src.tofile("./src.bin")


if __name__ == "__main__":
    gen_golden_data_simple(sys.argv[1])
