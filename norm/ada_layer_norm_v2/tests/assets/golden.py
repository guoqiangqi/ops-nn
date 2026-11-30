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
    "kernel": {"ada_layer_norm_v2": "ada_layer_norm_v2_golden"},
    "aclnn": {"aclnnAdaLayerNormV2": "aclnn_ada_layer_norm_v2_golden"},
}
__spec__ = {
    "ada_layer_norm_v2": "AdaLayerNormV2TestSpec",
    "aclnnAdaLayerNormV2": "AdaLayerNormV2AclnnSpec",
}


def ada_layer_norm_v2_golden(x, scale, shift, weight=None, bias=None, epsilon=1e-5, **kwargs):
    """Return the modulated LayerNorm output, mean and reciprocal standard deviation."""
    output_dtypes = kwargs.get("output_dtypes") or (x.dtype, x.dtype, x.dtype)
    x = x.astype(np.float64)
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    rstd = 1.0 / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + np.float32(epsilon))
    normalized = centered * rstd
    if weight is not None and weight.size:
        normalized *= weight
    if bias is not None and bias.size:
        normalized += bias

    # Both [B..., H] and [B..., 1, H] broadcast over the sequence dimension.
    modulation_shape = (*x.shape[:-2], 1, x.shape[-1])
    scale = scale.astype(np.float64).reshape(modulation_shape)
    out = normalized * (1.0 + scale) + shift.reshape(modulation_shape)
    return out.astype(output_dtypes[0]), mean.astype(output_dtypes[1]), rstd.astype(output_dtypes[2])


class AdaLayerNormV2TestSpec:
    golden = staticmethod(ada_layer_norm_v2_golden)


def aclnn_ada_layer_norm_v2_golden(
    x, scale, shift, weightOptional=None, biasOptional=None, epsilon=1e-5,
    out=None, meanOutOptional=None, rstdOutOptional=None, **kwargs,
):
    """Torch reference for aclnnAdaLayerNormV2, returning only requested outputs."""
    import torch

    normalized, mean, rstd = torch.native_layer_norm(
        x.double(), [x.shape[-1]],
        weightOptional.double() if weightOptional is not None else None,
        biasOptional.double() if biasOptional is not None else None,
        float(np.float32(epsilon)),
    )
    shape = (*x.shape[:-2], 1, x.shape[-1])
    result = normalized * (1 + scale.double().reshape(shape)) + shift.reshape(shape)
    outputs = [result.to(out.dtype if out is not None else x.dtype)]
    if meanOutOptional is not None:
        outputs.append(mean.to(meanOutOptional.dtype))
    if rstdOutOptional is not None:
        outputs.append(rstd.to(rstdOutOptional.dtype))
    return outputs


class AdaLayerNormV2AclnnSpec:
    golden = staticmethod(aclnn_ada_layer_norm_v2_golden)
