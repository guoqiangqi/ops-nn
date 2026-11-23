#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""embedding_dense_grad 在 kernel/geir/aclnn 测试路径下的 golden 编写。

Kernel/GEIR 的 golden 收到 numpy.ndarray，ACLNN 的 golden 直接收到 torch.Tensor。
golden 用 torch.ops.aten.embedding_dense_backward 作参考实现：
fp16/bf16 grad 先升 fp32 计算、结果回原 dtype；indices 非 int32/int64 时归一到
int32/int64（aten 契约）。

注：EmbeddingDenseGrad(V1) 与 EmbeddingDenseGradV2 共用 aclnn API
aclnnEmbeddingDenseBackward（内部按平台/shape 路由 V1/V2），数学同源。
"""

__spec__ = {
    "embedding_dense_grad": "EmbeddingDenseGradTestSpec",
    "aclnnEmbeddingDenseBackward": "AclnnEmbeddingDenseBackwardTestSpec",
}

import numpy as np


def _dense_backward_torch(grad, indices, num_weights, padding_idx, scale_grad_by_freq):
    import torch

    if not isinstance(grad, torch.Tensor):
        grad = torch.from_numpy(np.asarray(grad))
    if not isinstance(indices, torch.Tensor):
        indices = torch.from_numpy(np.asarray(indices))
    grad_dtype = grad.dtype
    if grad_dtype in (torch.float16, torch.bfloat16):
        grad = grad.to(torch.float32)
    if indices.dtype not in (torch.int32, torch.int64):
        indices = indices.to(torch.int64 if indices.dtype == torch.float64 else torch.int32)
    result = torch.ops.aten.embedding_dense_backward(
        grad, indices, int(num_weights), int(padding_idx), bool(scale_grad_by_freq)
    )
    if grad_dtype in (torch.float16, torch.bfloat16):
        result = result.to(grad_dtype)
    return result


def _dense_backward_numpy(grad, indices, num_weights, padding_idx, scale_grad_by_freq):
    import torch

    grad_dtype = grad.dtype
    if "float16" in grad_dtype.name:
        grad = grad.astype("float32")
    result = _dense_backward_torch(grad, indices, num_weights, padding_idx, scale_grad_by_freq)
    if "float16" in grad_dtype.name:
        result = result.numpy().astype(grad_dtype, copy=False)
    elif "bfloat16" in grad_dtype.name:
        result = result.view(torch.uint16).numpy().view(grad_dtype)
    else:
        result = result.numpy()
    return result


class EmbeddingDenseGradTestSpec:
    """EmbeddingDenseGrad 测试规范（kernel/geir 流程，numpy 入参）

    Parameters follow embedding_dense_grad_def.cpp: grad, indices;
    ATTR num_weights, padding_idx, scale_grad_by_freq.
    """

    def golden(grad, indices, *, num_weights, padding_idx=-1, scale_grad_by_freq=False, **kwargs):
        return [
            _dense_backward_numpy(grad, indices, num_weights, padding_idx, scale_grad_by_freq)
        ]

    tolerance = {
        "float16": {"standard": "stat_rel_err", "level": "L0"},
        "bfloat16": {"standard": "stat_rel_err", "level": "L0"},
        "float32": {"standard": "stat_rel_err", "level": "L0"},
    }


class AclnnEmbeddingDenseBackwardTestSpec:
    """aclnnEmbeddingDenseBackward 测试规范（aclnn 流程，torch 入参）

    Parameters follow aclnnEmbeddingDenseBackwardGetWorkspaceSize (without
    workspaceSize & executor): grad, indices, numWeights, paddingIdx,
    scaleGradByFreq, out（输出占位，忽略）。
    """

    def golden(grad, indices, numWeights=0, paddingIdx=-1, scaleGradByFreq=False, out=None, **kwargs):
        del out
        return [_dense_backward_torch(grad, indices, numWeights, paddingIdx, scaleGradByFreq)]

    tolerance = {
        "float16": {"standard": "stat_rel_err", "level": "L0"},
        "bfloat16": {"standard": "stat_rel_err", "level": "L0"},
        "float32": {"standard": "stat_rel_err", "level": "L0"},
    }
