#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import sys

import numpy as np
from bfloat16 import bfloat16


def compare_data(dx_dtype):
    if dx_dtype == "bfloat16":
        w_dtype = bfloat16
    elif dx_dtype == "float16":
        w_dtype = np.float16
    else:
        w_dtype = np.float32
    dx = np.fromfile("./cce_cpu_dx.bin", w_dtype).astype(np.float32)
    golden_dx = np.fromfile("./dx_golden.bin", w_dtype).astype(np.float32)
    dweight = np.fromfile("./cce_cpu_dweight.bin", w_dtype).astype(np.float32)
    golden_dweight = np.fromfile("./dgamma_golden.bin", w_dtype).astype(np.float32)
    dbias = np.fromfile("./cce_cpu_dbias.bin", w_dtype).astype(np.float32)
    golden_dbias = np.fromfile("./dbeta_golden.bin", w_dtype).astype(np.float32)

    check_dx = np.allclose(dx, golden_dx, 0.005, 0.005)
    if not check_dx:
        raise RuntimeError("dx compare failed")
    check_dweight = np.allclose(dweight, golden_dweight, 0.005, 0.005)
    if not check_dweight:
        raise RuntimeError("dweight compare failed")
    check_dbias = np.allclose(dbias, golden_dbias, 0.005, 0.005)
    if not check_dbias:
        raise RuntimeError("dbias compare failed")


if __name__ == "__main__":
    compare_data(*sys.argv[1:])
