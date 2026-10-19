#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np


__golden__ = {"kernel": {"adam_apply_one": "adam_apply_one_golden"}}


def adam_apply_one_golden(
    input0,
    input1,
    input2,
    input3,
    input4,
    mul0_x,
    mul1_x,
    mul2_x,
    mul3_x,
    add2_y,
    **kwargs,
):
    """
    Golden reference implementation for AdamApplyOne operator.

    Computes one step of the Adam optimization algorithm:
    - output0 = input0^2 * mul3_x + input1 * mul2_x  (updated second moment estimate)
    - output1 = input2 * mul0_x + input0 * mul1_x    (updated first moment estimate)
    - output2 = input3 - (output1 / (sqrt(output0) + add2_y)) * input4  (updated parameter)

    Args:
        input0: Gradient tensor.
        input1: Second moment estimate (v_t).
        input2: First moment estimate (m_t).
        input3: Parameter to be updated.
        input4: Learning rate.
        mul0_x: beta1 (first moment decay coefficient).
        mul1_x: 1 - beta1.
        mul2_x: beta2 (second moment decay coefficient).
        mul3_x: 1 - beta2.
        add2_y: Epsilon for numerical stability.
        **kwargs: Additional metadata (dtypes, shapes, formats, SoC version, testcase name).

    Returns:
        List[np.ndarray]: [output0, output1, output2] in the same dtype as input0.
    """
    input0_dtype = input0.dtype
    if input0_dtype.name == "bfloat16":
        input0 = input0.astype("float32")
        input1 = input1.astype("float32")
        input2 = input2.astype("float32")
        input3 = input3.astype("float32")
        input4 = input4.astype("float32")
        mul0_x = mul0_x.astype("float32")
        mul1_x = mul1_x.astype("float32")
        mul2_x = mul2_x.astype("float32")
        mul3_x = mul3_x.astype("float32")
        add2_y = add2_y.astype("float32")

    # Updated second moment estimate: output0 = input0^2 * mul3_x + input1 * mul2_x
    output0 = np.square(input0) * mul3_x + input1 * mul2_x

    # Updated first moment estimate: output1 = input2 * mul0_x + input0 * mul1_x
    output1 = input2 * mul0_x + input0 * mul1_x

    # Updated parameter: output2 = input3 - (output1 / (sqrt(output0) + add2_y)) * input4
    tmp = np.divide(output1, np.sqrt(output0) + add2_y)
    output2 = input3 - tmp * input4

    if input0_dtype.name == "bfloat16":
        return [
            output0.astype(input0_dtype, copy=False),
            output1.astype(input0_dtype, copy=False),
            output2.astype(input0_dtype, copy=False),
        ]
    else:
        return [output0, output1, output2]
