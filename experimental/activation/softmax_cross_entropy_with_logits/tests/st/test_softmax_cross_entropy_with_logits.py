#!/usr/bin/python3
# coding=utf-8
#
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
import numpy as np


def softmax_cross_entropy_with_logits_test(features, labels):
    """fp32 golden. Reduction over the last (class) axis.
    loss     = -sum(labels * log_softmax(features), axis=-1)   # rank r-1
    backprop = softmax(features) - labels                       # same shape as features
    """
    f = features.astype(np.float32)
    l = labels.astype(np.float32)
    m = np.max(f, axis=-1, keepdims=True)
    sub = f - m
    exp = np.exp(sub)
    s = np.sum(exp, axis=-1, keepdims=True)
    log_softmax = sub - np.log(s)
    softmax = exp / s
    loss = -np.sum(l * log_softmax, axis=-1)
    backprop = softmax - l
    return loss, backprop


def calc_expect_func(features, labels, loss, backprop):
    out_dtype = features["value"].dtype
    loss_res, backprop_res = softmax_cross_entropy_with_logits_test(features["value"], labels["value"])
    return [loss_res.astype(out_dtype), backprop_res.astype(out_dtype)]
