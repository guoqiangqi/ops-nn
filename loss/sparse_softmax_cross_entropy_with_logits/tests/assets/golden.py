#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np

__golden__ = {
    "kernel": {
        "sparse_softmax_cross_entropy_with_logits": "sparse_softmax_cross_entropy_with_logits_golden"
    }
}


def sparse_softmax_cross_entropy_with_logits_golden(features, labels, **kwargs):
    '''Golden for sparse_softmax_cross_entropy_with_logits.
    All the parameters (names and order) follow @sparse_softmax_cross_entropy_with_logits_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        features: logits, shape [N, C], dtype float32/float16/bfloat16
        labels: class indices, shape [N], dtype int32/int64, values in [0, C)

        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [loss, backprop]
        loss: per-sample cross-entropy loss, shape [N], same dtype as features
        backprop: gradient w.r.t. features, shape [N, C], same dtype as features
    '''
    features_dtype = features.dtype
    features = features.astype(np.float32)
    labels = labels.astype(np.int64)

    N = features.shape[0]
    row_idx = np.arange(N)

    max_val = np.max(features, axis=-1, keepdims=True)
    shifted = features - max_val
    exp_shifted = np.exp(shifted)
    sum_exp = np.sum(exp_shifted, axis=-1, keepdims=True)

    loss = max_val.squeeze(-1) + np.log(sum_exp.squeeze(-1)) - features[row_idx, labels]

    backprop = exp_shifted / sum_exp
    backprop[row_idx, labels] -= 1

    loss = loss.astype(features_dtype)
    backprop = backprop.astype(features_dtype)

    return [loss, backprop]
