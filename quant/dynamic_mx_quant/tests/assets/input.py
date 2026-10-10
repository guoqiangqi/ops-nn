#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__spec__ = {"dynamic_mx_quant": "DynamicMxQuantFloorUnderflowTestSpec"}


class DynamicMxQuantFloorUnderflowTestSpec:
    @staticmethod
    def customize_inputs(x, *, axis=-1, blocksize=32, **kwargs):
        if not kwargs.get("testcase_name", "").startswith("mx_fp32_floor_underflow_"):
            return (x,)

        # Anchor each block's scale at 2**125 (E2M1) or 2**127 (E1M2).
        # The negative probes underflow to -0 in an FP32 intermediate multiply,
        # but floor must produce the smallest negative FP4 value.
        pattern = np.array(
            [2.0**127, -(2.0**-30), 2.0**-30, -0.0, 0.0, -1.0, 1.0],
            dtype=np.float32,
        )
        output = np.empty_like(x)
        blocks = np.moveaxis(output, axis, -1)
        for start in range(0, blocks.shape[-1], blocksize):
            width = min(blocksize, blocks.shape[-1] - start)
            blocks[..., start : start + width] = np.resize(pattern, width)
        return (output,)
