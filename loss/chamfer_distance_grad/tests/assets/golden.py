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

__golden__ = {"kernel": {"chamfer_distance_grad": "chamfer_distance_grad_golden"}}


def chamfer_distance_grad_golden(xyz1, xyz2, idx1, idx2, grad_dist1, grad_dist2, *, output_dtypes=None, **kwargs):
    """
    Golden function for chamfer_distance_grad.
    All the parameters (names and order) follow @chamfer_distance_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    Uses PyTorch3D's chamfer_distance as the reference implementation.

    Args:
        xyz1: numpy.ndarray, shape (B, N, 2), first point cloud
        xyz2: numpy.ndarray, shape (B, N, 2), second point cloud
        idx1: numpy.ndarray, shape (B, N), nearest neighbor indices (x1->x2), ignored
        idx2: numpy.ndarray, shape (B, N), nearest neighbor indices (x2->x1), ignored
        grad_dist1: numpy.ndarray, shape (B, N), upstream gradient for dist1, ignored
        grad_dist2: numpy.ndarray, shape (B, N), upstream gradient for dist2, ignored
        output_dtypes: list of output dtypes (optional)
        **kwargs: metadata from TTK

    Returns:
        grad_xyz1: numpy.ndarray, gradient w.r.t. xyz1
        grad_xyz2: numpy.ndarray, gradient w.r.t. xyz2
    """
    import torch
    from pytorch3d.loss import chamfer_distance

    input_dtype = xyz1.dtype
    if input_dtype.name == "bfloat16":
        xyz1 = xyz1.astype("float32")
        xyz2 = xyz2.astype("float32")

    xyz1_t = torch.tensor(xyz1, dtype=torch.float32, requires_grad=True)
    xyz2_t = torch.tensor(xyz2, dtype=torch.float32, requires_grad=True)

    loss, _ = chamfer_distance(xyz1_t, xyz2_t)
    loss.backward()

    grad_xyz1 = xyz1_t.grad.detach().numpy().astype(input_dtype, copy=False)
    grad_xyz2 = xyz2_t.grad.detach().numpy().astype(input_dtype, copy=False)

    return grad_xyz1, grad_xyz2
