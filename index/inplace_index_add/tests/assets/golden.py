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


__golden__ = {
    "kernel": {"inplace_index_add": "inplace_index_add_golden"},
    "aclnn": {"aclnnIndexAdd": "aclnnIndexAdd_golden"},
}


def inplace_index_add_golden(x, index, src, alpha=None, *, axis=0, **kwargs):
    """
    Golden function for inplace_index_add.
    All the parameters (names and order) follow @inplace_index_add_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    tensor_x = torch.from_numpy(x).clone()
    tensor_index = torch.from_numpy(index)
    tensor_src = torch.from_numpy(src)
    alpha_value = 1
    if alpha is not None:
        tensor_alpha = torch.from_numpy(alpha)
        alpha_value = tensor_alpha.item()
    tensor_x.index_add_(axis, tensor_index, tensor_src, alpha=alpha_value)
    return tensor_x.numpy()


_MAX_SORT_SHAPE_DIM = 2139095040


def _deterministic_enabled():
    """当前确定性计算开关是否打开。"""
    try:
        import torch

        return bool(torch.are_deterministic_algorithms_enabled())
    except Exception:
        return False


def _use_new_op(selfT, dim, index):
    """是否走进 DoIndexAddWithSorted（算子内部升 fp32 计算）的判定条件。

    对应 aclnnIndexAddGetWorkspaceSize 中的 useNewOp：
        dim == 0 && self.dim0 < MAX_SORT_SHAPE_DIM
        && self.dtype in {BF16, FLOAT16}
        && 确定性计算开关打开
        && !(self.dimNum == 0 && index.shapeSize == 1)
    """
    import torch

    if dim != 0 or selfT.dtype not in (torch.bfloat16, torch.float16):
        return False
    if not _deterministic_enabled():
        return False
    dim0 = selfT.shape[0] if selfT.dim() > 0 else 1
    if dim0 >= _MAX_SORT_SHAPE_DIM:
        return False
    if selfT.dim() == 0 and index.numel() == 1:
        return False
    return True


def aclnnIndexAdd_golden(selfT, dim, index, source, alphaTensor, out=None, **kwargs):
    """
    Golden function for aclnnIndexAdd.
    All the parameters (names and order) follow function 'aclnnIndexAddGetWorkSpace' in \
        @aclnn_index_add.h.
    All the input Tensors are torch.Tensor.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    dim = int(dim)
    alpha_value = alphaTensor.item() if alphaTensor is not None else 1

    # 走 DoIndexAddWithSorted 时算子内部升 fp32 计算，golden 同步升 fp32；
    # .to(fp32) 顺带把 stride-0（broadcast）输入实体化为连续内存，避免原地写别名报错。
    if _use_new_op(selfT, dim, index):
        idx = (
            index.to(torch.int64).reshape(-1)
            if isinstance(index, torch.Tensor)
            else index
        )
        result = selfT.to(torch.float32).clone()
        result.index_add_(dim, idx, source.to(torch.float32), alpha=alpha_value)
        return result.to(selfT.dtype)

    # 其它情况保持原逻辑
    selfT.index_add_(dim, index, source, alpha=alpha_value)
    return selfT
