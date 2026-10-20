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
"""
数据排布与结构变换。

matmul golden 公共 util 的 rearrange 分类模块，包含：
  - transdata：FRACTAL_NZ ↔ ND 互转（nz_to_nd / nd_to_nz）
  - transpose：末两维交换与多维转置轴序生成
  - 排布识别：从 strides 推断末两维是否转置

golden 资产请统一从总入口 ``matmul_golden_util`` 引用。
"""

import numpy as np
import torch


# ============================================================================
# transpose / axes
# ============================================================================


def transpose_last_two_dims(arr):
    """交换数组的最后两个维度（等价于矩阵转置）。"""
    return np.swapaxes(arr, -2, -1)


def gen_axes_for_transpose(offset, base):
    """生成多维转置的轴序列，保留前 offset 个维度，交换最后两个维度。"""
    return [x for x in range(offset)] + [x + offset for x in base]


def detect_transpose_from_strides(tensor):
    """从 tensor 的 strides 推断最后两维是否转置。

    支持 torch.Tensor 和 numpy.ndarray。
    """
    if tensor is None or tensor.ndim < 2:
        return False
    if isinstance(tensor, torch.Tensor):
        s = tensor.stride()
    else:
        itemsize = tensor.itemsize
        s = tuple(st // itemsize for st in tensor.strides)
    return s[-2] == 1 and s[-1] == tensor.shape[-2]


# ============================================================================
# NZ format utilities
# ============================================================================


def nz_to_nd(data, target_shape=None):
    """Convert FRACTAL_NZ format to ND format.

    NZ layout: (A0, A1, ..., An, N1, M1, M0, N0)
    ND layout: (A0, A1, ..., An, M, N)

    where M = (M1-1)*M0 + pad_m, N = (N1-1)*N0 + pad_n

    target_shape 为 None 时按对齐假设返回未裁剪的 padded 形状
    （A... + (M1*M0, N1*N0)）；非对齐场景由调用方传入真实目标 ND 形状，
    据此裁剪 padding。
    """
    if target_shape is None:
        shape = data.shape
        target_shape = shape[:-4] + (
            shape[-3] * shape[-2],
            shape[-4] * shape[-1],
        )
    else:
        target_shape = tuple(target_shape)
    if len(data.shape) == 4:
        data = np.reshape(data, (1,) + data.shape)
    nd_shape = (1,) + tuple(target_shape)
    data_shape = data.shape
    m, n = nd_shape[-2:]
    N1, M1 = data_shape[-4:-2]
    M0, N0 = data_shape[-2:]
    pad_m = 1 + (m - 1) % M0
    pad_n = 1 + (n - 1) % N0
    # (A, N1, M1, M0, N0) -> (A, M1, M0, N1, N0)
    data = np.reshape(data, (np.prod(data_shape[:-4]),) + data_shape[-4:]).transpose(
        (0, 2, 3, 1, 4)
    )
    main_block = data[:, : M1 - 1, :, : N1 - 1, :]
    part_1 = data[:, M1 - 1, :pad_m, : N1 - 1, :]
    part_2 = data[:, : M1 - 1, :, N1 - 1, :pad_n]
    tail_block = data[:, M1 - 1, :pad_m, N1 - 1, :pad_n]
    # Reshape
    A = data.shape[0]
    main_block = np.reshape(main_block, (A, (M1 - 1) * M0, (N1 - 1) * N0))
    part_1 = np.reshape(part_1, (A, pad_m, (N1 - 1) * N0))
    part_2 = np.reshape(part_2, (A, (M1 - 1) * M0, pad_n))
    tail_block = np.reshape(tail_block, (A, pad_m, pad_n))
    # Concatenate
    main_concat_part1 = np.concatenate((main_block, part_1), axis=1)
    part_2_concat_tail = np.concatenate((part_2, tail_block), axis=1)
    nd = np.concatenate((main_concat_part1, part_2_concat_tail), axis=-1)
    # Reshape
    nd = np.reshape(nd, data_shape[:-4] + (m, n))
    nd = np.reshape(nd, target_shape)
    return nd


def nz_to_nd_target(tensor, kwargs, tensor_idx=1):
    """按 ttk kwargs 判定该输入是否需要 NZ→ND，需要则返回目标 ND 形状，否则 None。

    仅做判断与目标取用（tensor_formats / tensor_storage_shapes 取自 aclnn/e2e
    的 kwargs）；转换由调用方显式调用 nz_to_nd 完成。
    """
    tensor_formats = kwargs.get("tensor_formats", ())
    if len(tensor_formats) <= tensor_idx or tensor_formats[tensor_idx] != "FRACTAL_NZ":
        return None

    storage_shapes = kwargs.get("tensor_storage_shapes", ())
    ori_shape = storage_shapes[tensor_idx] if len(storage_shapes) > tensor_idx else None
    if ori_shape is None or tuple(tensor.shape) == tuple(ori_shape):
        return None
    return ori_shape


def get_nz_n0(dtype_str):
    """根据 dtype 字符串返回 NZ 格式的 n0 (C0) 值。"""
    if dtype_str in ("int8", "uint8"):
        return 32
    elif dtype_str in ("float32", "int32"):
        return 2
    else:
        return 16


def nd_to_nz(nd, n0=None):
    """将 ND 数据（2 维~N 维，末两维为 (M, N)）重排为 FRACTAL_NZ 物理布局。

    ND:  (A0, .., An, M, N)
    NZ:  (A0, .., An, N1, M1, 16, N0)
    映射: nz[..., j//N0, i//16, i%16, j%N0] = nd[..., i, j]

    M/N 方向不足分块宽度时补 0；n0 缺省按 dtype 推导（get_nz_n0）。
    """
    nd = np.ascontiguousarray(nd)
    if n0 is None:
        n0 = get_nz_n0(np.dtype(nd.dtype).name)
    batch = nd.shape[:-2]
    m, n = nd.shape[-2], nd.shape[-1]
    m1 = (m + 15) // 16
    n1 = (n + n0 - 1) // n0
    padded = np.zeros(batch + (m1 * 16, n1 * n0), dtype=nd.dtype)
    padded[..., :m, :n] = nd
    blocks = padded.reshape(batch + (m1, 16, n1, n0))
    offset = len(batch)
    axes = list(range(offset)) + [offset + 2, offset, offset + 1, offset + 3]
    return np.ascontiguousarray(blocks.transpose(axes))
