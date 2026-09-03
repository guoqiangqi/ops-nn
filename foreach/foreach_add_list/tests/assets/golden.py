#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------
"""Golden for foreach_add_list: y = x1 + x2 * alpha (int8/int16/uint8 two's
complement wraparound, computed via alpha reduced to the tensor dtype width
then delegated to torch, bit-identical to int64 mul-add + truncate)."""
import numpy as np

__golden__ = {
    "kernel": {"foreach_add_list": "foreach_add_list_golden"},
    "aclnn": {"aclnnForeachAddList": "aclnn_foreach_add_list_golden"},
}


def _reduce_alpha(dtype, alpha):
    s = str(dtype)
    if "uint8" in s:
        return int(alpha % 256)
    if "int8" in s:
        return int(((alpha + 128) % 256) - 128)
    if "int16" in s:
        return int(((alpha + 32768) % 65536) - 32768)
    return int(alpha)


def _scalar(v):
    if hasattr(v, "reshape"):
        return int(v.reshape(-1)[0].item())
    return int(v)


def foreach_add_list_golden(x1, x2, alpha, **kwargs):
    """
    Golden function for foreach_add_list.
    All the parameters (names and order) follow @foreach_add_list_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name
    Returns:
        Tuple of output tensors
    """
    import torch
    dtype = x1[0].dtype
    alpha_val = _reduce_alpha(dtype, _scalar(alpha))
    input_pts1 = [torch.from_numpy(t) for t in x1]
    input_pts2 = [torch.from_numpy(t) for t in x2]
    result_pts = torch._foreach_add(input_pts1, input_pts2, alpha=alpha_val)
    return tuple(result_pt.numpy() for result_pt in result_pts)


def aclnn_foreach_add_list_golden(x1, x2, alpha, out, **kwargs):
    """
    Aclnn golden for aclnnForeachAddList.
    All the parameters (name and order) follow \
        function `aclnnForeachAddListGetWorkspaceSize` in @aclnn_foreach_add_list.h \
        without `workspaceSize` & `executor`.
    When all dtypes are natively supported by torch, \
        the Tensors in the parameters are all torch.Tensor. \
        Conversely, when not, the Tensors in the parameters are all numpy.ndarray.
    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name
    Returns:
        Output tensors.
    """
    import torch
    dtype = x1[0].dtype
    alpha_val = _reduce_alpha(dtype, _scalar(alpha))
    result_pts = torch._foreach_add(list(x1), list(x2), alpha=alpha_val)
    return tuple(result_pt.to(dtype) for result_pt in result_pts)
