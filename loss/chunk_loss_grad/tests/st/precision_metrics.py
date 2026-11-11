#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Official migration-template mixed tolerance, unchanged for FP16/BF16."""

import torch

RTOL = {
    torch.float32: 2**-10,
    torch.float16: 2**-9,
    torch.bfloat16: 2**-6,
    torch.float8_e4m3fn: 2**-2,
    torch.float8_e5m2: 2**-1,
}
ATOL = {
    torch.float32: 2**-16,
    torch.float16: 2**-9,
    torch.bfloat16: 2**-6,
    torch.float8_e4m3fn: 2**-4,
    torch.float8_e5m2: 2**-3,
}
MAX_ABS_ERROR_LIMIT = {
    torch.float32: 1e-2,
    torch.float16: 1e-1,
    torch.bfloat16: 1e0,
    torch.float8_e4m3fn: 1e0,
    torch.float8_e5m2: 1e-1,
}
REQUIRED_MATCHED_RATIO = 0.99


def _judge(npu_out, cpu_ref, dtype):
    """混合容差判定：逐元素 |actual-golden| <= atol + rtol*|golden|，matched_ratio >= 0.99
    且 max_abs_error <= max_abs_error_limit（双门限）。"""
    rtol = RTOL.get(dtype, 2**-10)
    atol = ATOL.get(dtype, 2**-9)
    npu_f = npu_out.cpu().float()
    ref_f = cpu_ref.float()
    passed_mask = (npu_f - ref_f).abs() <= (atol + rtol * ref_f.abs())
    matched_ratio = passed_mask.float().mean().item()
    max_abs = (npu_f - ref_f).abs().max().item()
    return matched_ratio, max_abs
