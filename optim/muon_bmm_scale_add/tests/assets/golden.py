#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np
from ml_dtypes import bfloat16


__golden__ = {"kernel": {"muon_bmm_scale_add": "muon_bmm_scale_add_golden"}}


def muon_bmm_scale_add_golden(x1, x2, bias, *, alpha=1.0, beta=1.0, has_beta=False, **kwargs):
    x1_f32 = x1.astype(np.float32)
    x2_f32 = x2.astype(np.float32)
    bias_f32 = bias.astype(np.float32)
    acc = np.matmul(x1_f32, x2_f32)
    if has_beta:
        output = np.float32(alpha) * bias_f32 + np.float32(beta) * acc
    else:
        output = np.float32(alpha) * bias_f32 + acc
    return [output.astype(bfloat16)]


class MuonBmmScaleAddAssets:
    golden = muon_bmm_scale_add_golden
    tolerance = {
        "bfloat16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 10.0,
            "rmse_rtol": 2.0,
            "small_value": 0.001,
            "small_value_atol": 2e-2,
        }
    }
