# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import runpy
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16


def test_kernel_loss_rounds_directly_to_bfloat16():
    plugin = runpy.run_path(str(Path(__file__).parents[1] / "assets" / "golden.py"))
    # Seed 3132, row 36. The loss magnitude is 16223.999960652..., just below
    # the midpoint 16224 between BF16 values 16192 and 16256.
    x = np.array(
        [[5.25, 5, 7.59375, 9.9375, 10, 5.34375, 7.6875, 6.21875, 5, 10]],
        dtype=bfloat16,
    )
    y = np.array([460, 636, 540, 1000, 620, 440, 488, 163, 107, 10], dtype=bfloat16)
    loss, _ = plugin["softmax_cross_entropy_with_logits_golden"](x, np.stack([-y, y]))
    assert loss.dtype == bfloat16
    np.testing.assert_array_equal(loss, [-16192, 16192])
