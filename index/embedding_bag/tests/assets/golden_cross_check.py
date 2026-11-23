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

"""embedding_bag 双标杆 golden（kernel/aclnn/e2e 路径统一）。

Kernel 路径的 golden 收到 numpy.ndarray，转 torch tensor 后用 torch.ops.aten._embedding_bag
计算，结果转回 numpy；ACLNN/E2E 路径的 golden 直接收到 torch.Tensor（已在设备上），无需转换。
入参按 def 定义原样送入 torch，不做额外兜底转换，非法输入直接暴露；仅 sum 模式支持
per_sample_weight（mean/max 模式下按算子语义忽略）；scale_grad_by_freq/sparse 只影响反向，
golden 固定为 False；indices 为 2D 时按行分 bag（offsets 等价于 arange 步长 W）；
1D offsets 原样透传（与算子消费同一张量），合法性构造（排序 + 起点 0）由本文件
`__input__` 注册的 embedding_bag_input 在输入层统一完成，保证 NPU 与 golden 输入一致。

四个输出全量比对，辅助输出的跨实现差异按下述契约适配（均有真机 dump/kernel 源码依据）：
- offset2bag/bag_size：bag 划分与 mode 无关，借 mean 模式调用取真值（sum 模式 CPU fast
  path 不产出两者：o2b 空张量、bag_size 惯例恒零）；include_last_offset=True 时 bag_size
  按算子 infershape 契约（维度 = offsets 元素数，embedding_bag_infershape.cpp
  InferShape4BagSize）补尾 0。
- max_indices：仅 max 模式产出参考（其余模式无数学意义，返回 None 走 SUPPRESSED）；
  空 bag 行按算子 kernel 契约填 -1（arch35 embedding_bag_regbase_1d_max.h 等
  InitGlobalMemory/Duplicate 显式 -1 初始化；torch CPU 惯例为 0，实测差异在案）。
"""

__spec__ = {
    "embedding_bag": "EmbeddingBagKernelTestSpec",
    "aclnnEmbeddingBag": "AclnnEmbeddingBagTestSpec",
    "torch.ops.aten._embedding_bag": "TorchEmbeddingBagTestSpec",
    "torch.ops.aten.embedding_bag": "TorchEmbeddingBagTestSpec",
}

__input__ = {"kernel": {"embedding_bag": "embedding_bag_input"}}

import numpy as np


def embedding_bag_input(
    weight,
    indices,
    offsets,
    per_sample_weight=None,
    *,
    mode="mean",
    scale_grad_by_freq=False,
    sparse=False,
    include_last_offset=False,
    padding_idx=-1,
    **kwargs,
):
    """
    Input function for embedding_bag（cross-check 流程的输入构造，注册于本文件 __input__）。
    仅保留 1D offsets 合法性构造：排序 + 起点 0；2D offsets 透传
    （算子与 golden 对 2D 均不读 offsets）。
    All the parameters (names and order) follow @embedding_bag_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        List of input tensors
    """
    if indices.ndim == 1:
        offsets = np.sort(offsets)
        offsets[0] = 0
    return [weight, indices, offsets, per_sample_weight]


_MODE_STR_TO_INT = {"sum": 0, "mean": 1, "max": 2}
_MODE_INT_TO_STR = {v: k for k, v in _MODE_STR_TO_INT.items()}


def _norm_mode(mode):
    """kernel def 侧 mode 为字符串属性, aclnn/torch dispatcher 侧为 int, 统一为 (str, int)。"""
    if isinstance(mode, str):
        s = mode.strip().lower()
        if s not in _MODE_STR_TO_INT:
            raise RuntimeError("embedding_bag golden unsupported mode: %r" % (mode,))
        return s, _MODE_STR_TO_INT[s]
    i = int(mode)
    if i not in _MODE_INT_TO_STR:
        raise RuntimeError("embedding_bag golden unsupported mode: %r" % (mode,))
    return _MODE_INT_TO_STR[i], i


def _as_torch(x):
    """numpy.ndarray 转 torch.Tensor（bfloat16 以 int16 视图承载），torch.Tensor 原样返回。"""
    if x is None:
        return None
    import torch

    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, np.ndarray) and "bfloat16" in str(x.dtype):
        return torch.from_numpy(x.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(np.asarray(x))


def _to_numpy_like(t, dtype_like):
    """torch.Tensor 转回 numpy，bfloat16 以 int16 视图还原为入参的 dtype 描述。"""
    import torch

    if "bfloat16" in str(dtype_like):
        return t.view(torch.int16).numpy().view(np.dtype(dtype_like))
    return t.numpy()


def _embedding_bag_torch(
    weight, indices, offsets, per_sample_weights, mode, include_last_offset, padding_idx
):
    """统一参考实现：入参/出参均为 torch.Tensor，返回 (y, offset2bag, bag_size, max_indices)。

    全部输出取自同一条 torch.ops.aten._embedding_bag 调用，保证 y 与辅助输出口径一致。
    - 2D indices：按行分 bag，展平 indices/psw 并以 arange(0, numel, W) 生成 offsets
      （dtype 跟随 indices，同官方 F.embedding_bag）；算子侧 2D 不读 offsets 且忽略 ilo，
      故强制 include_last_offset=False，两侧恒为 N 个行 bag。
    - 1D indices：offsets 原样透传，与算子消费同一张量；排序 + 起点 0 的合法性构造
      由 __input__ 注册的 embedding_bag_input 在输入层完成（NPU 与 golden 同源）。
    - 仅 sum 模式支持 per_sample_weights；indices/offsets 的 int32/int64 混用由 torch
      原生 promote 处理（与 arch35 infershape 的 aux dtype 规则等价）。
    """
    import torch

    mode_str, mode_int = _norm_mode(mode)
    if mode_str != "sum":
        per_sample_weights = None

    indices_flat = indices.reshape(-1)
    if indices.dim() == 2:
        if indices.shape[1] == 0:
            # 2D (N, 0)：N 个空行 bag，等价 1D 空 indices + N 个 0 偏移
            # （arange step=0 会报错，torch 的 F.embedding_bag 同样不支持该退化形态）
            offsets_flat = torch.zeros(indices.shape[0], dtype=indices_flat.dtype, device=indices_flat.device)
        else:
            offsets_flat = torch.arange(
                0,
                indices.numel(),
                indices.shape[1],
                dtype=indices_flat.dtype,
                device=indices_flat.device,
            )
        include_last_offset = False
        if per_sample_weights is not None:
            per_sample_weights = per_sample_weights.reshape(-1)
    else:
        offsets_flat = offsets

    y, offset2bag, bag_size, max_indices = torch.ops.aten._embedding_bag(
        weight,
        indices_flat,
        offsets_flat,
        False,
        mode_int,
        False,
        per_sample_weights,
        bool(include_last_offset),
        int(padding_idx),
    )
    return y, offset2bag, bag_size, max_indices


def _flat_indices_offsets(indices, offsets):
    """与 _embedding_bag_torch 同源的展平逻辑（供辅助输出参考复用）。"""
    import torch

    indices_flat = indices.reshape(-1)
    if indices.dim() == 2:
        if indices.shape[1] == 0:
            offsets_flat = torch.zeros(
                indices.shape[0], dtype=indices_flat.dtype, device=indices_flat.device
            )
        else:
            offsets_flat = torch.arange(
                0, indices.numel(), indices.shape[1], dtype=indices_flat.dtype, device=indices_flat.device
            )
    else:
        offsets_flat = offsets
    return indices_flat, offsets_flat


def _embedding_bag_aux_reference(weight, indices_flat, offsets_flat, include_last_offset, padding_idx):
    """offset2bag/bag_size 参考：bag 划分只由 (indices, offsets, include_last_offset) 决定、
    与 mode 无关，借 mean 模式调用取真值——规避 sum 模式 CPU fast path 不产出两者
    （o2b 空张量、bag_size 惯例恒零）的坑。
    include_last_offset=True 时按 infershape 契约（bag_size 维度 = offsets 元素数）补尾 0。
    """
    import torch

    _, o2b, bag_size, _ = torch.ops.aten._embedding_bag(
        weight, indices_flat, offsets_flat, False, 1, False, None, bool(include_last_offset), int(padding_idx)
    )
    if include_last_offset:
        bag_size = torch.cat([bag_size, bag_size.new_zeros(1)])
    return o2b, bag_size


def _max_indices_reference(max_indices, bag_size):
    """max 模式 max_indices 参考：非空 bag 用 torch argmax 真值；空 bag 行按算子 kernel
    契约填 -1（arch35 各分支 InitGlobalMemory/Duplicate 显式 -1 初始化，与 torch 的 0 惯例不同）。
    bag_size 参考可能含 ilo 尾槽（行数多 1），按 max_indices 行数截齐后做空 bag 判定。"""
    import torch

    if max_indices.dim() == 1:
        return max_indices
    rows = max_indices.shape[0]
    empty = bag_size.reshape(-1, 1)[:rows] == 0
    result = max_indices.clone()
    result[empty.expand_as(result)] = -1
    return result


def _golden_full_reference(weight_t, indices_t, offsets_t, psw_t, mode, include_last_offset, padding_idx):
    """四个输出的统一参考：返回 (y, o2b_or_None, bag_size, max_indices_or_None)。

    - y：按真实 mode 调用（仅 sum 支持 per_sample_weights，见 _embedding_bag_torch）
    - offset2bag/bag_size：借 mean 模式取 bag 划分真值（与 mode 无关）；
      0-bag 退化（offsets 仅 1 元素且 ilo=True）时 indices 无 bag 可属，算子侧 o2b
      取值无跨实现契约，返回 None 走 SUPPRESSED
    - max_indices：仅 max 模式产出（空 bag 行填 -1），其余模式 None
    """
    y, _, _, max_indices = _embedding_bag_torch(
        weight_t, indices_t, offsets_t, psw_t, mode, include_last_offset, padding_idx
    )
    indices_flat, offsets_flat = _flat_indices_offsets(indices_t, offsets_t)
    ilo_effective = bool(include_last_offset) and indices_t.dim() != 2
    offset2bag, bag_size = _embedding_bag_aux_reference(
        weight_t, indices_flat, offsets_flat, ilo_effective, padding_idx
    )
    num_bags = offsets_flat.numel() - (1 if ilo_effective else 0)
    if num_bags <= 0:
        offset2bag = None
    mode_str, _ = _norm_mode(mode)
    max_indices_ref = _max_indices_reference(max_indices, bag_size) if mode_str == "max" else None
    return y, offset2bag, bag_size, max_indices_ref


class EmbeddingBagKernelTestSpec:
    """embedding_bag kernel 测试规范（kernel/geir 流程，numpy 入参）

    Parameters follow embedding_bag_def.cpp:
    weight, indices, offsets, per_sample_weight(optional),
    mode("sum"/"mean"/"max"), scale_grad_by_freq, sparse, include_last_offset, padding_idx.
    """

    def golden(
        weight,
        indices,
        offsets,
        per_sample_weight=None,
        *,
        mode="mean",
        scale_grad_by_freq=False,
        sparse=False,
        include_last_offset=False,
        padding_idx=-1,
        **kwargs,
    ):
        y, offset2bag, bag_size, max_indices_ref = _golden_full_reference(
            _as_torch(weight),
            _as_torch(indices),
            _as_torch(offsets),
            _as_torch(per_sample_weight),
            mode,
            include_last_offset,
            padding_idx,
        )

        if "bfloat16" in str(weight.dtype):
            out_np = _to_numpy_like(y, weight.dtype)
        else:
            out_np = y.numpy()
        return [
            out_np,
            None if offset2bag is None else offset2bag.numpy(),
            bag_size.numpy(),
            None if max_indices_ref is None else max_indices_ref.numpy(),
        ]

    class ThirdPartyImpl:
        def __call__(
            self,
            weight,
            indices,
            offsets,
            per_sample_weight=None,
            *,
            mode="mean",
            scale_grad_by_freq=False,
            sparse=False,
            include_last_offset=False,
            padding_idx=-1,
            **kwargs,
        ):
            y, offset2bag, bag_size, max_indices = _embedding_bag_torch(
                _as_torch(weight),
                _as_torch(indices),
                _as_torch(offsets),
                _as_torch(per_sample_weight),
                mode,
                include_last_offset,
                padding_idx,
            )
            return [y, offset2bag, bag_size, max_indices]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class AclnnEmbeddingBagTestSpec:
    """aclnnEmbeddingBag 测试规范（aclnn 流程，torch 入参，已在设备上）

    Parameters follow aclnnEmbeddingBagGetWorkspaceSize:
    weight, indices, offsets, scaleGradByFreq, mode(int), sparse,
    perSampleWeights, includeLastOffset, paddingIdx.
    """

    def golden(
        weight,
        indices,
        offsets,
        scaleGradByFreq,
        mode,
        sparse,
        perSampleWeights,
        includeLastOffset,
        paddingIdx,
        output=None,
        offset2bag=None,
        bagSize=None,
        maxIndices=None,
        **kwargs,
    ):
        del output, offset2bag, bagSize, maxIndices
        y, offset2bag_ref, bag_size_ref, max_indices_ref = _golden_full_reference(
            _as_torch(weight),
            _as_torch(indices),
            _as_torch(offsets),
            _as_torch(perSampleWeights),
            mode,
            includeLastOffset,
            paddingIdx,
        )
        return [
            y,
            offset2bag_ref,
            bag_size_ref,
            max_indices_ref,
        ]

    @staticmethod
    def customize_inputs(weight, indices, offsets, *args, **kwargs):
        """aclnn 输入构造：1D offsets 排序 + 起点 0 + 截断到 indices 范围
        （与 kernel 路径 embedding_bag_input 同源语义）；2D indices 时 offsets
        不参与计算，按行宽构造 arange。返回输入张量序列（纯输出槽除外）。"""
        import torch

        per_sample_weights = args[3] if len(args) > 3 else None
        if indices is not None and indices.dim() == 2:
            new_offsets = torch.arange(
                0, indices.numel(), indices.shape[1], dtype=torch.int64, device=indices.device
            )
        elif offsets is not None:
            new_offsets = offsets.long()
            new_offsets, _ = torch.sort(new_offsets)
            limit = int(indices.numel()) if indices is not None else int(new_offsets.max())
            new_offsets = torch.clamp(new_offsets, max=limit)
            new_offsets[0] = 0
        else:
            new_offsets = offsets
        return [weight, indices, new_offsets, per_sample_weights]

    class ThirdPartyImpl:
        def __call__(
            self,
            weight,
            indices,
            offsets,
            scaleGradByFreq=False,
            mode=1,
            sparse=False,
            perSampleWeights=None,
            includeLastOffset=False,
            paddingIdx=-1,
            **kwargs,
        ):
            y, offset2bag, bag_size, max_indices = _embedding_bag_torch(
                weight,
                indices,
                offsets,
                perSampleWeights,
                mode,
                includeLastOffset,
                paddingIdx,
            )
            return [y, offset2bag, bag_size, max_indices]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class TorchEmbeddingBagTestSpec:
    """torch e2e 测试规范（torch 入参，已在设备上）

    Parameters follow the torch dispatcher schema:
    _embedding_bag(weight, indices, offsets, scale_grad_by_freq, mode(int),
    sparse, per_sample_weights, include_last_offset, padding_idx)
    -> (output, offset2bag, bag_size, max_indices).
    """

    def golden(
        weight,
        indices,
        offsets,
        scale_grad_by_freq=False,
        mode=1,
        sparse=False,
        per_sample_weights=None,
        include_last_offset=False,
        padding_idx=-1,
        **kwargs,
    ):
        y, offset2bag_ref, bag_size_ref, max_indices_ref = _golden_full_reference(
            _as_torch(weight),
            _as_torch(indices),
            _as_torch(offsets),
            _as_torch(per_sample_weights),
            mode,
            include_last_offset,
            padding_idx,
        )
        return [
            y,
            offset2bag_ref,
            bag_size_ref,
            max_indices_ref,
        ]

    class ThirdPartyImpl:
        def __call__(
            self,
            weight,
            indices,
            offsets,
            scale_grad_by_freq=False,
            mode=1,
            sparse=False,
            per_sample_weights=None,
            include_last_offset=False,
            padding_idx=-1,
            **kwargs,
        ):
            y, offset2bag, bag_size, max_indices = _embedding_bag_torch(
                weight,
                indices,
                offsets,
                per_sample_weights,
                mode,
                include_last_offset,
                padding_idx,
            )
            return [y, offset2bag, bag_size, max_indices]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }
