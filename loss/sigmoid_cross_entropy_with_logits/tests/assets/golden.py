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
        "sigmoid_cross_entropy_with_logits": "sigmoid_cross_entropy_with_logits_golden"
    }
}


def sigmoid_cross_entropy_with_logits_golden(predict, target, **kwargs):
    """
    Golden function for sigmoid_cross_entropy_with_logits.
    All the parameters (names and order) follow
    @sigmoid_cross_entropy_with_logits_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Math (element-wise, numerically stable, no reduction):
        loss = max(predict, 0) - predict * target + log1p(exp(-|predict|))

    The max(predict, 0) term together with log1p(exp(-|predict|)) keeps the
    computation stable for large-magnitude logits and is equivalent to
        log(1 + exp(predict)) - predict * target.

    Args:
        predict: logits, dtype float16 / float / bfloat16.
        target:  labels, same shape and dtype as predict.
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [loss] following the IR output order; loss shape == predict shape,
        dtype == predict dtype.
    """
    predict_dtype = predict.dtype

    # Lift to float32 for a stable and dtype-agnostic reference computation
    # (custom golden path is not auto-promoted by TTK).
    p = predict.astype(np.float32)
    t = target.astype(np.float32)

    loss = np.maximum(p, 0.0) - p * t + np.log1p(np.exp(-np.abs(p)))

    loss = loss.astype(predict_dtype, copy=False)
    return [loss]
