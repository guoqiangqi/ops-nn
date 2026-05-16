#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {
    "kernel": {
        "softsign_grad": "softsign_grad_golden"
    },
    "aclnn": {
        "aclnnSoftsignBackward": "aclnn_softsign_backward_golden"
    }
}


def softsign_grad_golden(gradients, features, **kwargs):
    '''
    Golden function for softsign_grad.
    All the parameters (names and order) follow @softsign_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Formula: output = gradients / (1 + |features|)^2

    Args:
        gradients: upstream gradient tensor (numpy.ndarray)
        features: softsign forward input feature tensor (numpy.ndarray)
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (numpy.ndarray)
    '''
    x_dtype = gradients.dtype
    if x_dtype.name in ("bfloat16", "float16"):
        gradients = gradients.astype(np.float32)
        features = features.astype(np.float32)

    denom = (1.0 + np.abs(features)) ** 2
    result = gradients / denom

    if x_dtype.name in ("bfloat16", "float16"):
        result = result.astype(x_dtype, copy=False)

    return result


def aclnn_softsign_backward_golden(gradients, features, out, **kwargs):
    '''
    Aclnn golden for aclnnSoftsignBackward.
    All the parameters (name & order) follow
        function `aclnnSoftsignBackwardGetWorkspaceSize` in @aclnn_softsign_backward.h
        without `workspaceSize` & `executor`.
    When all dtypes are natively supported by torch,
        the Tensors in the parameters are all torch.Tensor.
        Conversely, when not, the Tensors in the parameters are all numpy.ndarray.

    Formula: output = gradients / (1 + |features|)^2

    Args:
        gradients: upstream gradient tensor
        features: softsign forward input feature tensor
        out: output tensor (pre-allocated)
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    import torch
    origin_dtype = gradients.dtype
    if origin_dtype in (torch.float16, torch.bfloat16):
        grad_fp32 = gradients.to(torch.float32)
        feat_fp32 = features.to(torch.float32)
        result = grad_fp32 / (1.0 + torch.abs(feat_fp32)) ** 2
        return result.to(origin_dtype)
    else:
        return gradients / (1.0 + torch.abs(features)) ** 2
