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

__golden__ = {
    "aclnn": {"aclnnScatterAddBwd": "aclnn_scatter_add_bwd_golden"},
    "kernel": {"scatter_add_bwd": "scatter_add_bwd_golden"},
}


def _scatter_add_bwd_ref(y_grad, x, s, indices):
    y_grad_f = y_grad.astype(np.float32)
    x_f = x.astype(np.float32)
    s_f = s.astype(np.float32)

    x_grad = np.zeros_like(x_f)
    s_grad = np.zeros_like(s_f)
    for i in range(indices.shape[0]):
        y_idx = int(indices[i])
        x_grad[i] = y_grad_f[y_idx] * s_f[i]
        s_grad[i] = np.sum(y_grad_f[y_idx] * x_f[i])

    return x_grad.astype(x.dtype), s_grad.astype(s.dtype)


def scatter_add_bwd_golden(y_grad, x, s, indices, **kwargs):
    """
    Golden function for scatter_add_bwd.
    All the parameters (names and order) follow @scatter_add_bwd_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    """
    return _scatter_add_bwd_ref(y_grad, x, s, indices)


def aclnn_scatter_add_bwd_golden(y_grad, x, s, indices, **kwargs):
    """
    Aclnn golden for aclnnScatterAddBwd.
    Parameters follow @aclnnScatterAddBwdGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are numpy.ndarray.
    """
    return _scatter_add_bwd_ref(y_grad, x, s, indices)
