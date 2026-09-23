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
    "kernel": {
        "sparse_softmax_cross_entropy_with_logits": "sparse_softmax_cross_entropy_with_logits_golden"
    }
}


def sparse_softmax_cross_entropy_with_logits_golden(features, labels, **kwargs):
    """
    Golden function for sparse_softmax_cross_entropy_with_logits.
    All the parameters (names and order) follow
    @sparse_softmax_cross_entropy_with_logits_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Math (numerically-stable log-sum-exp, independent CPU reference):
        softmax(x)_{n,c} = exp(x_{n,c}) / sum_k exp(x_{n,k})
        loss_n           = logsumexp(x_n) - x_{n, y_n}
        backprop_{n,c}   = softmax(x)_{n,c} - 1{c == y_n}

    Args:
        features: logits, shape [..., C], dtype float16 / float / bfloat16.
        labels:   class indices, shape [...], dtype int32 / int64, value in [0, C).
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [loss, backprop] following the IR output order.
        loss shape == labels shape, backprop shape == features shape,
        both dtype == features dtype.
    """
    features_dtype = features.dtype
    feat_shape = features.shape
    label_shape = labels.shape
    num_classes = feat_shape[-1]

    # Lift to float32 for a stable and dtype-agnostic reference computation
    # (custom golden path is not auto-promoted by TTK, so float16/bfloat16
    # must be handled here explicitly).
    x = features.astype(np.float32).reshape(-1, num_classes)
    y = labels.astype(np.int64).reshape(-1)

    row_max = np.max(x, axis=1, keepdims=True)
    shifted = x - row_max
    exp_shifted = np.exp(shifted)
    sum_exp = np.sum(exp_shifted, axis=1, keepdims=True)
    log_sum_exp = np.log(sum_exp)

    gathered = np.take_along_axis(shifted, y[:, None], axis=1)[:, 0]
    loss = log_sum_exp[:, 0] - gathered

    softmax = exp_shifted / sum_exp
    backprop = softmax.copy()
    backprop[np.arange(backprop.shape[0]), y] -= 1.0

    loss = loss.reshape(label_shape).astype(features_dtype, copy=False)
    backprop = backprop.reshape(feat_shape).astype(features_dtype, copy=False)
    return [loss, backprop]
