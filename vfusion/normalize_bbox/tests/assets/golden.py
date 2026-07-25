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
        "normalize_bbox": "normalize_bbox_golden"
    },
    "aclnn": {
        "aclnnNormalizeBBox": "aclnn_normalize_bbox_golden"
    }
}


def _compute(boxes, shape_hw, reversed_box):
    """Core numpy implementation, mirrors the kernel cast chain.

    y = boxes / [h, w, h, w]  (per batch, h=shapeHw[b,0], w=shapeHw[b,1], int32->float)

    The kernel computes in three dtype-dependent paths; the golden must
    replicate each cast chain to avoid half-ulp systematic bias:

      - fp16 : h/w int32->f32->half, divisor half, Div on half        (CompT == half)
      - fp32 : h/w int32->f32,       divisor f32,  Div on float        (CompT == float)
      - bf16 : h/w int32->f32 (no precision loss), boxes bf16->f32,
               Div on f32, result f32->bf16.  DAV_3510 Div has no bf16
               overload so kernel uses float; golden matches.
    """
    tdt = boxes.dtype
    is_bf16 = (tdt.name == "bfloat16")
    batch = boxes.shape[0]
    hw = np.asarray(shape_hw).reshape(batch, -1)
    if is_bf16:
        h = hw[:, 0].astype(np.float32)
        w = hw[:, 1].astype(np.float32)
        div4 = np.stack([h, w, h, w], axis=1).astype(np.float32)
        bx = boxes.astype(np.float32)
    else:
        h = hw[:, 0].astype(np.float32).astype(tdt)
        w = hw[:, 1].astype(np.float32).astype(tdt)
        div4 = np.stack([h, w, h, w], axis=1).astype(tdt)
        bx = boxes
    rank = bx.ndim
    if not reversed_box:
        div_shape = (batch,) + (1,) * (rank - 2) + (4,)
    else:
        div_shape = (batch, 4) + (1,) * (rank - 2)
    y = bx / div4.reshape(div_shape)
    return y.astype(tdt)


def normalize_bbox_golden(boxes, shape_hw, reversed_box=False, **kwargs):
    '''
    Golden function for normalize_bbox.
    All the parameters (names and order) follow @normalize_bbox_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    rb = bool(reversed_box)
    for k in ("reversedBox", "reversed"):
        if k in kwargs and kwargs[k] is not None:
            rb = bool(kwargs[k])
    return _compute(boxes, shape_hw, rb)


def aclnn_normalize_bbox_golden(boxes, shapeHw, reversedBox=False, y=None, **kwargs):
    '''
    Aclnn golden for aclnnNormalizeBBox.
    All the parameters (name & order) follow
        function `aclnnNormalizeBBoxGetWorkspaceSize` in @aclnn_normalize_bbox.h
        without `workspaceSize` & `executor`.
    When all dtypes are natively supported by torch, the Tensors in the parameters
        are all torch.Tensor. Conversely, when not, they are numpy.ndarray.

    Uses torch native division for cross-validation against the kernel's numpy-based
    cast chain, satisfying R3 (golden must use a competing interface, not the same
    formula/library as the kernel under test).

    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    import torch

    rb = bool(reversedBox)
    for k in ("reversed_box", "reversed"):
        if k in kwargs and kwargs[k] is not None:
            rb = bool(kwargs[k])

    if not hasattr(boxes, "detach"):
        boxes = torch.from_numpy(np.ascontiguousarray(boxes))
        shapeHw = torch.from_numpy(np.ascontiguousarray(shapeHw))

    dt = boxes.dtype
    hw = shapeHw.to(torch.int32).to(torch.float32)
    h = hw[:, 0]
    w = hw[:, 1]
    if rb:
        div_shape = (h.shape[0], 4) + (1,) * (boxes.ndim - 2)
    else:
        div_shape = (h.shape[0],) + (1,) * (boxes.ndim - 2) + (4,)
    divisor = torch.stack([h, w, h, w], dim=1).reshape(div_shape)
    if dt == torch.bfloat16:
        yout = boxes.to(torch.float32) / divisor
        yout = yout.to(torch.bfloat16)
    else:
        divisor = divisor.to(dt)
        yout = boxes / divisor
    return yout.contiguous()
