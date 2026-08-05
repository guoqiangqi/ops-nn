#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
avg_pool1d 算子 Golden 脚本。

Golden 函数实现来源：SE 文档第7章"Golden 计算"，使用 PyTorch 竞品接口
torch.nn.functional.avg_pool1d 实现，严格按 §5.2 计算公式与实现方式，确保精度对齐。

不对称 padding 适配：PyTorch avg_pool1d 的 padding 参数仅支持单个 int（对称 padding），
而本算子 REG_OP 的 pads 为 ListInt(2)（可不对称 padding）。
处理策略：
  - pads[0]==pads[1] 时直接使用 PyTorch 接口；
  - pads[0]!=pads[1] 时采用"手动 padding + PyTorch 接口(padding=0)"方式适配；
  - 输出长度按 SE §5.2 公式计算（含 ceil_mode 修正），并截断 PyTorch 输出
    （PyTorch padding=0 时不做 ceil_mode 修正，可能多输出 1 个窗口）；
  - count_include_pad=False + 不对称 padding 时，先用 count_include_pad=True 得到
    sum/divisor_padded（divisor_padded 为窗口在 padded 空间的实际元素数，ceil_mode 下
    可能小于 ksize），再按每个窗口的有效元素数 divisor_valid 修正分母。
"""

import numpy as np
import torch
import torch.nn.functional as F

__golden__ = {
    "kernel": {"avg_pool1d": "avg_pool1d_golden"},
    "aclnn": {"aclnnAvgPool1D": "aclnn_avg_pool1d_golden"},
}


def _avg_pool1d_core(x_torch, ksize, strides, pad_left, pad_right, ceil_mode, count_include_pad):
    """
    核心计算逻辑（来自 SE 文档第7章 golden_avg_pool1d 函数体）。

    参数:
        x_torch: torch.Tensor, shape (N, C, L) 或 (C, L)（已 unsqueeze 为 3D）
        ksize / strides / pad_left / pad_right: int
        ceil_mode / count_include_pad: bool

    返回:
        y_torch: torch.Tensor, 与 x_torch 同 dtype
    """
    L = x_torch.shape[-1]

    if pad_left == pad_right:
        # 对称 padding：直接使用 PyTorch avg_pool1d 接口
        y_t = F.avg_pool1d(
            x_torch,
            kernel_size=ksize,
            stride=strides,
            padding=pad_left,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
        )
    else:
        # 不对称 padding：手动 padding + PyTorch 接口(padding=0)
        x_padded = F.pad(x_torch, (pad_left, pad_right), mode="constant", value=0)
        L_padded = L + pad_left + pad_right

        # 按 SE §5.2 公式计算正确的输出长度 L_out（含 ceil_mode 修正）。
        # PyTorch avg_pool1d 在 padding=0 时不做 ceil_mode 修正（即不会去掉
        # 完全落在 padding 区的最后一个窗口），可能比 SE 公式多输出 1 个窗口，
        # 因此需按 SE 公式计算 L_out 并截断 PyTorch 输出。
        if ceil_mode:
            L_out = (L_padded - ksize + strides - 1) // strides + 1
        else:
            L_out = (L_padded - ksize) // strides + 1
        if pad_left > 0 and (L_out - 1) * strides >= L + pad_left:
            L_out -= 1
        L_out = max(L_out, 0)

        if count_include_pad:
            # count_include_pad=True: divisor = min(win_end, L_padded) - win_start
            # （含 padding，按 SE §5.2 公式）。PyTorch count_include_pad=True 行为
            # 与此一致，直接使用接口结果并截断到正确 L_out。
            y_t = F.avg_pool1d(
                x_padded,
                kernel_size=ksize,
                stride=strides,
                padding=0,
                ceil_mode=ceil_mode,
                count_include_pad=True,
            )
            y_t = y_t[..., :L_out]
        else:
            # count_include_pad=False: divisor = 窗口与原始数据区的交集大小
            # PyTorch 接口在 padding=0 时无法区分原始元素与手动 padding 元素，
            # 需先用 count_include_pad=True 得到 sum/divisor_padded，再按
            # divisor_valid 修正分母。
            # 注意：ceil_mode=True 下部分窗口的 divisor_padded < ksize
            # （最后一个窗口可能部分超出 padded 右边界），不能简单乘 ksize。
            y_with_pad = F.avg_pool1d(
                x_padded,
                kernel_size=ksize,
                stride=strides,
                padding=0,
                ceil_mode=ceil_mode,
                count_include_pad=True,
            )
            y_with_pad = y_with_pad[..., :L_out]

            w = torch.arange(L_out, dtype=torch.float32)
            win_start = strides * w
            win_end = win_start + ksize
            # divisor_padded: count_include_pad=True 时的实际分母
            padded_end = torch.clamp(win_end, max=float(L_padded))
            divisor_padded = padded_end - win_start
            # divisor_valid: count_include_pad=False 时的分母（窗口与原始数据区交集）
            valid_start = torch.clamp(win_start, min=float(pad_left))
            valid_end = torch.clamp(win_end, max=float(pad_left + L))
            divisor_valid = torch.clamp(valid_end - valid_start, min=1.0)
            # sum = y_with_pad * divisor_padded; result = sum / divisor_valid
            y_t = y_with_pad * divisor_padded.view(1, 1, -1) / divisor_valid.view(1, 1, -1)

    return y_t


def avg_pool1d_golden(x, *, ksize, strides, pads, ceil_mode=False, count_include_pad=False, **kwargs):
    """
    Golden function for avg_pool1d.
    All the parameters (names and order) follow @avg_pool1d_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        x: 输入 numpy array, shape (N, C, L) 或 (C, L), dtype float16/float32
        ksize: 池化窗口大小 (int)
        strides: 滑动步长 (int)
        pads: [pad_left, pad_right] (list/tuple of 2 ints)
        ceil_mode: True=ceil 计算输出长度, False=floor (默认 False)
        count_include_pad: True=分母含 padding, False=仅含有效元素 (默认 False)
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        y: 输出 numpy array, shape (N, C, L_out) 或 (C, L_out), dtype 与 x 相同
    """
    x = np.asarray(x)
    orig_dtype = x.dtype
    orig_ndim = x.ndim
    orig_shape = list(x.shape)

    # 维度适配：avg_pool1d 在最后一维(L)上做池化，前面维度保持不变
    # PyTorch avg_pool1d 要求 3D 输入 (N, C, L)，需将 2D 或 4D+ 输入 reshape 为 3D
    if orig_ndim > 3:
        front_shape = orig_shape[:-1]  # 除最后一维外的所有维度
        x = x.reshape(-1, 1, x.shape[-1])  # (prod(front), 1, L)
    elif orig_ndim == 2:
        x = x[np.newaxis, ...]  # (C, L) -> (1, C, L)

    # float16 升 float32 计算避免 PyTorch avg_pool1d 在 float16 下的精度损失
    # （本算子仅支持 float16/float32，无 bfloat16）
    if orig_dtype.name == "float16":
        x = x.astype(np.float32)

    # numpy array -> torch tensor（确保连续）
    x_t = torch.from_numpy(np.ascontiguousarray(x))

    ksize = int(ksize)
    strides = int(strides)
    pad_left = int(pads[0])
    pad_right = int(pads[1])

    # @constraint: SE 文档 §1.4 边界条件 — L==0 时输出 L_out=0，返回空 tensor
    # PyTorch avg_pool1d 不支持 L=0 输入，需提前返回
    L = x_t.shape[-1]
    if L == 0:
        y_shape = list(x_t.shape)
        y_shape[-1] = 0
        y_t = torch.zeros(y_shape, dtype=x_t.dtype)
    else:
        y_t = _avg_pool1d_core(
            x_t, ksize, strides, pad_left, pad_right,
            bool(ceil_mode), bool(count_include_pad),
        )

    # torch tensor -> numpy array（保持原始 dtype）
    y = y_t.detach().numpy().astype(orig_dtype, copy=False)

    # 恢复原始维度
    if orig_ndim > 3:
        y = y.reshape(*front_shape, y.shape[-1])
    elif orig_ndim == 2:
        y = y[0]
    return y


def aclnn_avg_pool1d_golden(x, y, ksize, strides, pads, ceilMode, countIncludePad, **kwargs):
    """
    Aclnn golden for aclnnAvgPool1D.
    All the parameters (name & order) follow aclnnAvgPool1DGetWorkspaceSize
    without workspaceSize & executor.
    When all dtypes are natively supported by torch, Tensors are torch.Tensor.
    Otherwise, Tensors are numpy.ndarray.

    Args:
        x: 输入 tensor（torch.Tensor 或 numpy.ndarray）
        y: 输出 tensor（torch.Tensor 或 numpy.ndarray，仅用于获取 dtype/shape 信息）
        ksize / strides: int64_t
        pads: list/tuple of 2 ints [pad_left, pad_right]
        ceilMode / countIncludePad: bool
        **kwargs: 框架附加信息

    Returns:
        输出 torch.Tensor（dtype 与 x 一致）
    """
    # 统一转为 torch.Tensor 处理
    if isinstance(x, np.ndarray):
        orig_dtype = x.dtype
        orig_ndim = x.ndim
        orig_shape = list(x.shape)
        if orig_ndim > 3:
            front_shape = orig_shape[:-1]
            x = x.reshape(-1, 1, x.shape[-1])
        elif orig_ndim == 2:
            x = x[np.newaxis, ...]
        if orig_dtype.name == "float16":
            x = x.astype(np.float32)
        x_t = torch.from_numpy(np.ascontiguousarray(x))
    else:
        x_t = x
        orig_dtype = x_t.dtype
        orig_ndim = x_t.ndim
        orig_shape = list(x_t.shape)
        if orig_ndim > 3:
            front_shape = orig_shape[:-1]
            x_t = x_t.reshape(-1, 1, x_t.shape[-1])
        elif orig_ndim == 2:
            x_t = x_t.unsqueeze(0)

    # 输出目标 dtype（优先取 y 的 dtype，回退取 x 的 dtype）
    if hasattr(y, "dtype"):
        # torch.Tensor
        out_dtype = y.dtype
    elif isinstance(y, np.ndarray) and y.dtype.name != "float32" and y.size > 0:
        out_dtype = torch.from_numpy(np.array([0], dtype=y.dtype)).dtype
    else:
        out_dtype = orig_dtype

    ksize = int(ksize)
    strides = int(strides)
    pad_left = int(pads[0])
    pad_right = int(pads[1])

    # @constraint: SE 文档 §1.4 边界条件 — L==0 时输出 L_out=0，返回空 tensor
    L = x_t.shape[-1]
    if L == 0:
        y_shape = list(x_t.shape)
        y_shape[-1] = 0
        y_t = torch.zeros(y_shape, dtype=x_t.dtype)
    else:
        y_t = _avg_pool1d_core(
            x_t, ksize, strides, pad_left, pad_right,
            bool(ceilMode), bool(countIncludePad),
        )

    if orig_ndim > 3:
        y_t = y_t.reshape(*front_shape, y_t.shape[-1])
    elif orig_ndim == 2:
        y_t = y_t.squeeze(0)

    y_t = y_t.to(dtype=out_dtype)
    return y_t
