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
"""SyncBatchNormGatherStats 的 aclnn golden（TTK TestSpec）。

只登记 aclnn 可达入口 aclnnSyncBatchNormGatherStats
（op_api/aclnn_sync_batch_norm_gather_stats.h）：totalSum/totalSquareSum/sampleCount
按设备维求和后，用 FP32 计算 batchMean/batchVar/batchInvstd 并按 momentum 更新 running 统计量。

语义（README 公式）：
    batchMean   = Σ totalSum       / Σ sampleCount
    batchVar    = Σ totalSquareSum / Σ sampleCount - batchMean^2
    batchInvstd = 1 / sqrt(batchVar + eps)
    mean        = mean    * (1 - momentum) + momentum * batchMean
    variance    = variance* (1 - momentum) + momentum * (batchVar * N / (N - 1))
其中 N = Σ sampleCount。golden 与算子同精度层级：FP32 计算，输出按各张量 dtype 回写。
"""

import numpy as np
import torch

__spec__ = {"aclnnSyncBatchNormGatherStats": "AclnnSyncBatchNormGatherStatsTestSpec"}


def _as_torch(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value
    return torch.from_numpy(np.asarray(value))


def _cast_like(result, out):
    if out is None:
        return result
    return result.to(out.dtype)


def _compute(total_sum, total_square_sum, sample_count, mean, variance, momentum, eps):
    total_sum = _as_torch(total_sum).to(torch.float32)
    total_square_sum = _as_torch(total_square_sum).to(torch.float32)
    sample_count = _as_torch(sample_count)
    count = sample_count.sum().to(torch.float32)
    batch_mean = total_sum.sum(dim=0) / count
    batch_var = total_square_sum.sum(dim=0) / count - batch_mean * batch_mean
    batch_invstd = 1.0 / torch.sqrt(batch_var + float(eps))
    mean_f = _as_torch(mean).to(torch.float32)
    variance_f = _as_torch(variance).to(torch.float32)
    new_mean = mean_f * (1.0 - float(momentum)) + float(momentum) * batch_mean
    new_var = variance_f * (1.0 - float(momentum)) + float(momentum) * (
        batch_var * count / (count - 1.0)
    )
    return new_mean, new_var, batch_mean, batch_invstd


class ThirdPartyImpl:
    """torch 三方标杆：与 aclnn 同精度层级（FP32 计算后按输出 dtype 回写）。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, total_sum, total_square_sum, sample_count, mean, variance, momentum, eps):
        new_mean, new_var, batch_mean, batch_invstd = _compute(
            total_sum, total_square_sum, sample_count, mean, variance, momentum, eps
        )
        return [new_mean, new_var, batch_mean, batch_invstd]


class AclnnSyncBatchNormGatherStatsTestSpec:
    """aclnnSyncBatchNormGatherStats：参数名与顺序取自 aclnn_sync_batch_norm_gather_stats.h。"""

    @staticmethod
    def golden(total_sum, total_square_sum, sample_count, mean, variance, momentum, eps,
               batch_mean=None, batch_invstd=None, **kwargs):
        batch_mean = batch_mean if batch_mean is not None else kwargs.get("batchMean")
        batch_invstd = batch_invstd if batch_invstd is not None else kwargs.get("batchInvstd")
        new_mean, new_var, batch_mean_val, batch_invstd_val = _compute(
            total_sum, total_square_sum, sample_count, mean, variance, momentum, eps
        )
        return [
            _cast_like(new_mean, _as_torch(mean)),
            _cast_like(new_var, _as_torch(variance)),
            _cast_like(batch_mean_val, _as_torch(batch_mean)),
            _cast_like(batch_invstd_val, _as_torch(batch_invstd)),
        ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L2"},
        "float16": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
    }
