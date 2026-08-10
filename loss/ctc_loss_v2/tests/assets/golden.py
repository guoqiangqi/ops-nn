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

__golden__ = {"kernel": {"ctc_loss_v2": "ctc_loss_v2_golden"},
              "aclnn": {"aclnnCtcLoss": "aclnn_ctc_loss_golden"}}


def aclnn_ctc_loss_golden(logProbs, targets, inputLengths, targetlengths, blank=0,
                          zeroInfinity=False, negLogLikelihoodOut=None, logAlphaOut=None, **kwargs):
    import torch
    if logProbs.dtype == torch.float16 or logProbs.dtype == torch.bfloat16:
        logProbs = logProbs.to(torch.float32)
    if targets.dtype != torch.int64:
        targets = targets.to(torch.int64)
    loss, log_alpha = torch.ops.aten._ctc_loss(
        logProbs, targets, tuple(inputLengths), tuple(targetlengths),
        blank, zeroInfinity)
    return [loss, log_alpha]


def ctc_loss_v2_golden(log_probs, targets, input_lengths, target_lengths, *,
                        blank=0, reduction="mean", zero_infinity=False, **kwargs):
    '''
    Golden function for ctc_loss_v2.
    All the parameters (names and order) follow @ctc_loss_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    import torch

    input0_dtype = log_probs.dtype
    if "float16" in input0_dtype.name:
        log_probs = log_probs.astype(np.float32)

    loss, log_alpha = torch.ops.aten._ctc_loss(torch.from_numpy(log_probs), torch.from_numpy(targets),
                                input_lengths, target_lengths, blank, zero_infinity)
    return loss.numpy().astype(input0_dtype, copy=False)
