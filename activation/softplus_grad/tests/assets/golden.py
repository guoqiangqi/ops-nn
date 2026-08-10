#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np
import torch

__spec__ = {"softplus_grad": "SoftplusGradTestSpec"}


class ThirdPartyImpl:
    """Third-party reference implementation (no precision promotion).

    Computes softplus_grad directly in the original dtype.
    backprops = gradients * sigmoid(features)
    For FP16/BF16 inputs, computation stays in the original low-precision dtype.
    """

    def __call__(self, gradients, features, **kwargs):
        gradients_t = torch.as_tensor(gradients)
        features_t = torch.as_tensor(features)

        sigmoid = torch.sigmoid(features_t)
        backprops = gradients_t * sigmoid

        out_dtype = gradients_t.dtype
        return [backprops.to(out_dtype)]


class SoftplusGradTestSpec:
    """TestSpec for softplus_grad (kernel mode).

    Formula:
        backprops = gradients * sigmoid(features)
                  = gradients / (1 + exp(-features))

    Supports numpy broadcast between gradients and features.
    For FP16/BF16 inputs: ALL inputs are promoted to FP32 BEFORE any computation,
    then results are cast back to the original dtype.
    """

    def golden(gradients, features, **kwargs):
        input_dtype = gradients.dtype

        if "float16" in str(input_dtype) or "bfloat16" in str(input_dtype):
            gradients = gradients.astype(np.float32)
            features = features.astype(np.float32)

        pos_mask = features >= 0
        neg_mask = ~pos_mask

        sigmoid = np.empty_like(features)
        exp_neg = np.exp(-np.abs(features))
        sigmoid[pos_mask] = 1.0 / (1.0 + exp_neg[pos_mask])
        sigmoid[neg_mask] = exp_neg[neg_mask] / (1.0 + exp_neg[neg_mask])

        backprops = gradients * sigmoid

        return [backprops.astype(input_dtype, copy=False)]

    third_party = ThirdPartyImpl

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
