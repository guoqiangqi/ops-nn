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
__inputs__ = {
        "kernel": {
            "weight_quant_batch_matmul_v2": "weight_quant_batch_matmul_v2_inputs"
        }
}

from ml_dtypes import bfloat16
import numpy as np

def weight_quant_batch_matmul_v2_inputs(x1, x2, antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias, transpose_x: bool = False,
                                        transpose_weight: bool = False, antiquant_group_size: int = 0,
                                        dtype: int = -1, inner_precise: int = 0,  **kwargs):
    output_dtypes = kwargs['output_dtypes']
    short_soc_version = kwargs['short_soc_version']
    