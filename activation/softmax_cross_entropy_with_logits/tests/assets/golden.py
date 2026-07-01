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

__golden__ = {"kernel": {"softmax_cross_entropy_with_logits": "softmax_cross_entropy_with_logits_golden"}}


def softmax_cross_entropy_with_logits_golden(features, labels, **kwargs):
    '''
    Golden function for softmax_cross_entropy_with_logits.
    All the parameters (names and order) follow @softmax_cross_entropy_with_logits_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    import torch

    input_dtype = features.dtype
    if 'bfloat16' in str(input_dtype):
        f_t = torch.from_numpy(features.view(np.int16)).view(torch.bfloat16).float()
        l_t = torch.from_numpy(labels.view(np.int16)).view(torch.bfloat16).float()
    elif 'float16' in str(input_dtype):
        f_t = torch.from_numpy(features.astype(np.float32))
        l_t = torch.from_numpy(labels.astype(np.float32))
    else:
        f_t = torch.from_numpy(features)
        l_t = torch.from_numpy(labels)

    log_softmax = torch.nn.functional.log_softmax(f_t, dim=-1)
    loss = -(l_t * log_softmax).sum(dim=-1)

    softmax_out = torch.nn.functional.softmax(f_t, dim=-1)
    grad = softmax_out - l_t

    if 'bfloat16' in str(input_dtype):
        return [loss.view(torch.int16).numpy().view(input_dtype),
                grad.view(torch.int16).numpy().view(input_dtype)]
    elif 'float16' in str(input_dtype):
        return [loss.numpy().astype(input_dtype, copy=False),
                grad.numpy().astype(input_dtype, copy=False)]
    return [loss.numpy(), grad.numpy()]
