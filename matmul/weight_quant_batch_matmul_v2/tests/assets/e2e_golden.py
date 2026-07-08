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
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden_util import aclnn_e2e_run_kernel_golden, torch_dtype_to_str


class E2eWeightQuantBatchMatmulV2TestSpec:
    def golden(
        x,
        weight,
        antiquant_scale,
        antiquant_offset=None,
        quant_scale=None,
        quant_offset=None,
        bias=None,
        antiquant_group_size=0,
        inner_precise=0,
        weight_dtype=None,
        **kwargs,
    ):
        out_dtype_str = torch_dtype_to_str(x.dtype)
        return aclnn_e2e_run_kernel_golden(
            x,
            weight,
            antiquant_scale,
            antiquant_offset,
            quant_scale,
            quant_offset,
            bias,
            antiquant_group_size,
            out_dtype_str,
            inner_precise=inner_precise,
            **kwargs,
        )


__spec__ = {
    "torch_npu.npu_weight_quant_batchmatmul": E2eWeightQuantBatchMatmulV2TestSpec,
}
