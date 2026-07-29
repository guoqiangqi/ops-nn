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

__golden__ = {"kernel": {"cross_entropy_loss": "cross_entropy_loss_golden"}}


def cross_entropy_loss_golden(input_data, target, weight=None, *,
                              reduction="mean", ignore_index=-100, label_smoothing=0.0,
                              lse_square_scale_for_zloss=0.0, return_zloss=False, **kwargs):
    '''
    Golden function for cross_entropy_loss.
    All the parameters (names and order) follow @cross_entropy_loss_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensors: loss, log_prob, zloss, lse_for_zloss
    '''
    import torch

    input_dtype = input_data.dtype
    need_promote = input_dtype.name in ("float16", "bfloat16")
    if need_promote:
        input_data = input_data.astype("float32")
    target = target.astype("int64")

    N = input_data.shape[0]
    C = input_data.shape[1]

    input_t = torch.from_numpy(input_data.copy())
    target_t = torch.from_numpy(target.copy())
    weight_t = None
    if weight is not None:
        if need_promote:
            weight = weight.astype("float32")
        weight_t = torch.from_numpy(weight.copy())

    log_softmax = torch.log_softmax(input_t, dim=1)
    log_prob = log_softmax.detach().cpu().numpy()

    ignore_mask = target_t == ignore_index
    target_safe = target_t.clone()
    target_safe[ignore_mask] = 0

    nll_part = -log_softmax[torch.arange(N), target_safe]

    if weight_t is not None:
        sample_weight = weight_t[target_safe]
        nll_part = nll_part * sample_weight
    else:
        sample_weight = torch.ones(N, dtype=log_softmax.dtype)

    ignore_mask = target_t == ignore_index
    nll_part[ignore_mask] = 0.0
    sample_weight[ignore_mask] = 0.0

    if label_smoothing > 0:
        if weight_t is not None:
            smooth_sum = -(log_softmax * weight_t.unsqueeze(0)).sum(dim=1)
        else:
            smooth_sum = -log_softmax.sum(dim=1)
        smooth_sum[ignore_mask] = 0.0
        loss_per_sample = (1 - label_smoothing) * nll_part + (label_smoothing / C) * smooth_sum
    else:
        loss_per_sample = nll_part

    loss = loss_per_sample.detach().cpu().numpy()
    if reduction == "none":
        loss = loss.reshape(N)
    elif reduction == "sum":
        loss = loss.sum().reshape(1)
    elif reduction == "mean":
        weight_sum = sample_weight.sum().item()
        if weight_sum > 0:
            loss = (loss.sum() / weight_sum).reshape(1)
        else:
            loss = loss.sum().reshape(1)

    numpy_dtype = input_dtype
    loss = loss.astype(numpy_dtype, copy=False)
    log_prob = log_prob.astype(numpy_dtype, copy=False)

    if return_zloss and lse_square_scale_for_zloss > 0:
        lse = torch.logsumexp(input_t, dim=1)
        zloss = lse_square_scale_for_zloss * lse ** 2
        zloss = zloss.detach().cpu().numpy().astype(numpy_dtype, copy=False)
        lse_for_zloss = lse.detach().cpu().numpy().astype(numpy_dtype, copy=False)
    else:
        zloss = None
        lse_for_zloss = None

    return loss, log_prob, zloss, lse_for_zloss
