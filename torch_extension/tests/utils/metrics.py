# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch


def calculate_metrics(result, expected, rtol=1e-3, atol=1e-3):
    result_cpu = result.cpu() if result.device.type != "cpu" else result
    if result_cpu.dtype != expected.dtype:
        result_cpu = result_cpu.float()
        expected = expected.float()
    max_diff = (result_cpu - expected).abs().max().item()
    mean_diff = (result_cpu - expected).abs().mean().item()
    allclose = torch.allclose(result_cpu, expected, rtol=rtol, atol=atol)
    return {
        "max_diff": max_diff,
        "mean_diff": mean_diff,
        "allclose": allclose,
    }
