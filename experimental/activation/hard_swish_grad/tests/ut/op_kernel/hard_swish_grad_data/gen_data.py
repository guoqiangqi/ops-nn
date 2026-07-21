#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


import glob
import os

import numpy as np


def hard_swish_grad(grad, x):
    slope = np.where(
        x <= np.float32(-3.0),
        np.float32(0.0),
        np.where(
            x >= np.float32(3.0),
            np.float32(1.0),
            x * np.float32(0.333333343) + np.float32(0.5),
        ),
    )
    return grad * slope


if __name__ == "__main__":
    for path in glob.glob("*.bin"):
        os.remove(path)

    input_grad = np.array(
        [
            1.0,
            2.0,
            -3.0,
            4.0,
            -5.0,
            0.0,
            0.5,
            -0.75,
            1.25,
            2.0,
            -2.0,
            3.0,
            -4.0,
            5.0,
            -6.0,
            7.0,
            -8.0,
            9.0,
            -10.0,
            11.0,
            -12.0,
        ],
        dtype=np.float32,
    ).reshape(7, 3)
    input_x = np.array(
        [
            -4.0,
            -3.0,
            -2.5,
            -2.0,
            -1.0,
            0.0,
            1.0,
            2.0,
            2.5,
            3.0,
            4.0,
            -10.0,
            -3.0,
            3.0,
            10.0,
            -0.25,
            0.25,
            -2.999,
            2.999,
            -1.5,
            1.5,
        ],
        dtype=np.float32,
    ).reshape(7, 3)
    golden = hard_swish_grad(input_grad, input_x)

    input_grad.tofile("float32_input_hard_swish_grad_grad.bin")
    input_x.tofile("float32_input_hard_swish_grad_x.bin")
    golden.astype(np.float32).tofile("float32_golden_hard_swish_grad.bin")

    print("Generated HardSwishGrad FP32 test data: shape=(7, 3)")
