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
# TTK golden for embedding_dense_grad_v2（kernel/geir、aclnn、e2e-torch 三通路 + 三方比对）。
#
# 真值来源: torch.ops.aten.embedding_dense_backward（Embedding 反向数学，V2 与
# V1 仓 embedding_dense_grad 及共用 aclnn API 数学同源）：将相同索引对应 grad
# 的行累加到输出对应行；padding_idx ∈ [0, num_weights) 时输出第 padding_idx 行
# 置 0；scale_grad_by_freq 时按词频缩放；输出 (num_weights, grad.shape[-1])。
#
# 分工（参考 xlogy/Atanh 多通路模式）:
#   - kernel/geir: embedding_dense_grad_v2（op_name 注册；geir 的 golden 解析
#     固定走 kernel 层，TestSpec 通路无关）——numpy 入参，sort_indices/pos_idx
#     为 Sort 前处理输入（input.py 已按稳定排序对齐），先 scatter 还原原始
#     indices 再调 aten 参照；
#   - e2e torch:   torch.ops.aten.embedding_dense_backward（torch_npu 端到端，
#     经 op-plugin 映射至 aclnnEmbeddingDenseBackward）——CPU torch.Tensor 参照，
#     后端路由由 aclnn 通路承担（通路分工）；
#   - aclnn:       aclnnEmbeddingDenseBackward（V1/V2 共用 API，内部按平台/shape
#     路由 V1/V2）——按 C 头文件参数全序位置传参，out 为输出占位形参；
#   - third_party: torch 原生 API 三方参照（tolerance=cross_check 三方比对），
#     远端类形式绑参（bind_params），跨通路形参名不同，名字优先、位置兜底。
#
# 精度口径:
#   - golden（Enable）: fp16/bf16 grad 升 fp32 计算、结果回原 dtype（NPU kernel
#     内部按 fp32 累加，CPU 原生低精度累加与 NPU 存在系统性偏差）；
#   - golden（Promote，cross_check 判据自动升档）: 入参已被 TTK 按
#     DTYPE_PROMOTE_MAP 抬档（fp16/bf16→fp32、fp32→fp64），grad.dtype 已非
#     fp16/bf16，透传不回转，保留高精度真值（回转会打回原档致三方比对伪失败）；
#   - third_party: 原生 dtype 计算，不做精度提升（与被测 NPU 腿同精度档）。
#
# 消费路径:
#   1. kernel/geir 模式直挂: ttk kernel|geir --plugin <assets>
#   2. e2e   模式直挂: ttk e2e   --plugin <assets>（e2e_torch_* CSV）
#   3. aclnn 模式直挂: ttk aclnn  --plugin <assets>（aclnnEmbeddingDenseBackward_* CSV）
# ----------------------------------------------------------------------------

import numpy
import torch

__spec__ = {
    # kernel / geir 通路（geir 的 golden 解析固定 pathway="kernel"，TestSpec 通路无关）
    "embedding_dense_grad_v2": "EmbeddingDenseGradV2TestSpec",
    "EmbeddingDenseGradV2": "EmbeddingDenseGradV2TestSpec",
    # e2e torch 通路（CSV api_name）
    "torch.ops.aten.embedding_dense_backward": "EmbeddingDenseGradV2TorchSpec",
    # aclnn 通路（V1/V2 共用 API）
    "aclnnEmbeddingDenseBackward": "EmbeddingDenseGradV2AclnnSpec",
}


def _backward(grad, indices, num_weights, padding_idx, scale_grad_by_freq):
    """torch.ops.aten.embedding_dense_backward 参照（torch.Tensor 入参出参）。

    fp16/bf16 grad 升 fp32 计算、结果回原 dtype（NPU kernel fp32 累加口径）；
    Promote 下入参已抬档（grad.dtype 非 fp16/bf16），透传不回转。indices 非
    int32/int64 时归一（aten 契约：float64→int64、其余→int32，覆盖 aclnn
    CSV 的 indices 9 种 dtype 强转路径）。
    """
    import torch

    grad_dtype = grad.dtype
    if grad_dtype in (torch.float16, torch.bfloat16):
        grad = grad.to(torch.float32)
    if indices.dtype not in (torch.int32, torch.int64):
        indices = indices.to(torch.int64 if indices.dtype == torch.float64 else torch.int32)
    result = torch.ops.aten.embedding_dense_backward(
        grad, indices, int(num_weights), int(padding_idx), bool(scale_grad_by_freq)
    )
    if grad_dtype in (torch.float16, torch.bfloat16):
        result = result.to(grad_dtype)
    return result


def _restore_indices(sort_indices, pos_idx):
    """Sort 前处理还原：indices[argsort[i]] = sorted[i] → 原始 indices 序列。

    torch.Tensor 入参（三方远端）；1D 展平后按 pos_idx scatter 回原位。
    """
    import torch

    if not isinstance(sort_indices, torch.Tensor):
        sort_indices = torch.from_numpy(numpy.asarray(sort_indices))
    if not isinstance(pos_idx, torch.Tensor):
        pos_idx = torch.from_numpy(numpy.asarray(pos_idx))
    indices_shape = sort_indices.shape
    flat_sort = sort_indices.reshape(-1)
    flat_pos = pos_idx.reshape(-1).to(torch.int64)
    indices = torch.zeros_like(flat_sort)
    indices.scatter_(-1, flat_pos, flat_sort)
    return indices.reshape(indices_shape)


class _TorchEmbeddingDenseBackward:
    """torch 三方参照 — torch.ops.aten.embedding_dense_backward 原生 API
    （原生 dtype 计算，不做精度提升；与被测 NPU 腿同精度档参与三方比对）。

    远端类形式绑参（bind_params），跨通路形参名不同：
      kernel/geir: grad / sort_indices / pos_idx + num_weights / padding_idx / scale_grad_by_freq
      aclnn:       grad / indices + numWeights / paddingIdx / scaleGradByFreq
      e2e:         grad_output / indices + num_weights / padding_idx / scale_grad_by_freq
    pool 顺序 attrs 在前、named 在后（纯位置取参会错位），故名字优先、位置
    兜底；kernel/geir 的 Sort 前处理输入先 scatter 还原原始 indices；indices
    非 int32/int64 时归一（aten 只收 Int/Long，覆盖 aclnn 通路 9 种 dtype）。
    """

    def __call__(self, *args, **kwargs):
        import torch

        def _pick(names, idx):
            for n in names:
                if n in kwargs:
                    return kwargs[n]
            return args[idx]

        grad = _pick(("grad", "grad_output"), 0)
        num_weights = kwargs.get("num_weights", kwargs.get("numWeights", 0))
        padding_idx = kwargs.get("padding_idx", kwargs.get("paddingIdx", -1))
        scale_grad_by_freq = kwargs.get("scale_grad_by_freq", kwargs.get("scaleGradByFreq", False))

        if "indices" in kwargs:
            indices = kwargs["indices"]
        elif "sort_indices" in kwargs:
            indices = _restore_indices(kwargs["sort_indices"], kwargs.get("pos_idx"))
        else:
            indices = _pick((), 1)
        # indices 非 int32/int64 时归一（同 _backward：aten 只收 Int/Long；
        # aclnn 通路远端腿按 CSV 声明 dtype 送达，如 int8/float32/bool）
        if not isinstance(indices, torch.Tensor):
            indices = torch.as_tensor(numpy.asarray(indices))
        if indices.dtype not in (torch.int32, torch.int64):
            indices = indices.to(torch.int64 if indices.dtype == torch.float64 else torch.int32)
        result = torch.ops.aten.embedding_dense_backward(
            grad, indices, int(num_weights), int(padding_idx), bool(scale_grad_by_freq)
        )
        return [result]


class _EmbeddingDenseBackwardGraph(torch.nn.Module):
    """E2E torch_graph：torch.ops.aten.embedding_dense_backward 计算图封装。

    forward 形参名对齐 aten schema（grad_output/indices/num_weights/
    padding_idx/scale_grad_by_freq，_split_params 按名分派）。
    """

    def forward(self, grad_output, indices, num_weights, padding_idx=-1, scale_grad_by_freq=False):
        return torch.ops.aten.embedding_dense_backward(
            grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
        )


class EmbeddingDenseGradV2TestSpec:
    """embedding_dense_grad_v2 测试规范（kernel/geir 通路，numpy 入参）。

    参数名与序 follow embedding_dense_grad_v2_def.cpp（无输出）:
    INPUT grad, sort_indices, pos_idx; ATTR num_weights (REQUIRED),
    padding_idx (OPTIONAL, -1), scale_grad_by_freq (OPTIONAL, false)。
    sort_indices/pos_idx 为 Sort 前处理输入（input.py 已按稳定排序对齐），
    golden 先 scatter 还原原始 indices 再调 aten 参照。

    golden（Enable）: fp16/bf16 升 fp32 计算回原 dtype（"float16" 子串同时
    命中 bfloat16）；Promote（cross_check 自动升档）下 TTK 已抬档入参，
    透传不回转。
    """

    def golden(grad, sort_indices, pos_idx, *, num_weights, padding_idx=-1, scale_grad_by_freq=False, **kwargs):
        del kwargs
        import torch

        grad_dtype = grad.dtype
        # "float16" 同时命中 float16/bfloat16（子串），升 fp32 计算
        if "float16" in grad_dtype.name:
            grad = grad.astype("float32")
        grad_t = torch.from_numpy(grad)
        indices = _restore_indices(torch.from_numpy(sort_indices), torch.from_numpy(pos_idx))
        result = _backward(grad_t, indices, num_weights, padding_idx, scale_grad_by_freq)
        # 回原 dtype（Promote 下 grad_dtype 已是抬档后 dtype，不回转）
        if "float16" in grad_dtype.name:
            return [result.numpy().astype(grad_dtype, copy=False)]
        return [result.numpy()]

    third_party = {"torch": _TorchEmbeddingDenseBackward}

    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }


class EmbeddingDenseGradV2TorchSpec:
    """embedding_dense_grad_v2 e2e torch 通路测试规范 —
    torch.ops.aten.embedding_dense_backward（torch_npu 端到端，经 op-plugin
    映射至 aclnnEmbeddingDenseBackward；后端双分支路由由 aclnn 通路覆盖）。

    参数序 follow aten schema（SymInt num_weights / padding_idx 哨兵 -1 /
    bool scale_grad_by_freq）；前缀一致 shape 契约（grad_output.shape[:-1]
    == indices.shape）由 CSV 保证。golden 直接收 CPU torch.Tensor（参数计划
    按 schema 位置排布），fp16/bf16 升 fp32 计算回原 dtype；Promote 下
    透传不回转。torch_graph 供 e2e 图模式（fx 捕获）。
    """

    def golden(grad_output, indices, num_weights=0, padding_idx=-1, scale_grad_by_freq=False, **kwargs):
        del kwargs
        return [_backward(grad_output, indices, num_weights, padding_idx, scale_grad_by_freq)]

    third_party = {"torch": _TorchEmbeddingDenseBackward}
    torch_graph = _EmbeddingDenseBackwardGraph

    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }


class EmbeddingDenseGradV2AclnnSpec:
    """embedding_dense_grad_v2 aclnn 通路测试规范 — aclnnEmbeddingDenseBackward
    （V1/V2 共用 API，内部按平台/shape 路由 V1/V2，数学同源）。

    参数序 follow aclnnEmbeddingDenseBackwardGetWorkspaceSize（去 workspaceSize
    与 executor）: grad, indices, numWeights, paddingIdx, scaleGradByFreq, out
    （输出占位，忽略）。golden 收 torch.Tensor；fp16/bf16 升 fp32 计算回原
    dtype；Promote 下透传不回转；indices 9 种 dtype 强转路径同 _backward。
    """

    def golden(grad, indices, numWeights=0, paddingIdx=-1, scaleGradByFreq=False, out=None, **kwargs):
        del out, kwargs
        return [_backward(grad, indices, numWeights, paddingIdx, scaleGradByFreq)]

    third_party = {"torch": _TorchEmbeddingDenseBackward}

    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }
