#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# TTK golden for foreach_copy（kernel/geir / aclnn / e2e-torch，无 tf 通路）。
#
# 真值来源: ops-nn/foreach/foreach_copy
#   - op_api/aclnn_foreach_copy.h/.cpp: y_{i}=x_{i}（i=0..n-1，列表逐成员复制）
#   - foreach_utils/op_host/foreach_tiling_class.h:
#       tensorDataCountList[i] = x[i].GetShapeSize() → kernel 只按**源**成员
#       元素数复制；y[i] ≥ x[i] 放大形态下 y 的头部被写入、尾部保持输出缓冲
#       原有内容（tiling 检查强制 y ≥ x，src > dst 直接报错）。
#   - IsValidDtypeMapping（aclnn_foreach_copy.cpp）: x.dtype == out.dtype，
#       或 fp32→fp16/bf16、fp16→fp32、bf16→fp32（复制含 Cast，RNE）；
#       x 列表 / out 列表各自 dtype 一致、两列表长度相等、format 仅 ND 系。
#
# 尾部（tail）语义与各通路输出缓冲初始化方式对齐：
#   - aclnn: out 占位张量（随机数）整 storage 拷贝上板
#     （copy_torch_tensor_to_hbm 按 storage().nbytes() 拷贝），kernel 只写
#     头部，尾部回落为占位数据 → golden **原地改写** out 占位张量（头部写
#     x、尾部保持原值）后原样返回，与 HBM 读回逐位一致。非连续 out 视图
#     经 staging（连续化克隆）头部平铺拷贝后 copy_ 按逻辑元素写回，对齐
#     op_api 的 Contiguous → kernel → ViewCopy 回写链。
#   - kernel/geir: 输出缓冲按 golden shape 采纳、numpy.ones 实配
#     （kernel/golden.py _alloc_output_buffers），kernel 只写头部 → golden
#     尾部填 1。输出 shape/dtype 取自 kwargs（output_ori_shapes /
#     output_dtypes，嵌套结构：首槽即 y 列表）。
#   - e2e torch: torch._foreach_copy_ 为同形 in-place 语义（shape 不兼容
#     直接报错），extension 用例 self/src 同形 → 克隆 self 后原位复制。
#
# 为何 aclnn/kernel 不配 third_party（不走 cross_check）：
#   out 是纯输出槽——TTK 三方派发只送输入（aclnn/worker.py _aclnn_xpu_inputs
#   剔纯输出；xpu_attrs 只透传 C header 形参名，非形参键被 pure_attrs 滤除），
#   远端三方拿不到 out 的 shape/dtype；而 extension 用例过半为 y[i] > x[i]
#   放大形态（L1 311/597），三方只能按 x 形状产出，cross_check 的逐成员
#   元素数前置校验（third_party.size != output.size → FAIL）必然失败。
#   故 aclnn/kernel 走两方精度标准（浮点 mix_tolerance / 整型 binary_equal），
#   golden 与 NPU 逐位对齐即可覆盖放大 / 非连续 / 混合 dtype 全部形态；
#   此时 --provider/--config 无三方采集动作（无害）。e2e 用例基本同形，
#   三方（src 克隆）元素数与输出一致，可走 cross_check。
#
# 消费路径:
#   1. kernel 模式: ttk kernel --plugin <本目录>
#   2. geir  模式: ttk geir  --plugin <本目录>（复用 kernel spec）
#   3. aclnn 模式: ttk aclnn --plugin <本目录>
#   4. e2e   模式: ttk e2e   --plugin <本目录>（torch._foreach_copy_）
# ----------------------------------------------------------------------------

import logging

import numpy

__spec__ = {
    # kernel/geir（CSV op_name 为 opInterface 名，GE 算子名 F 规则并存注册）
    "foreach_copy": "ForeachCopyKernelSpec",
    "ForeachCopy": "ForeachCopyKernelSpec",
    # aclnn（CSV api_name）
    "aclnnForeachCopy": "ForeachCopyAclnnSpec",
    # e2e torch（torch._foreach_copy_，经 op-plugin ForeachCopyKernelOpApi）
    "torch._foreach_copy_": "TorchForeachCopySpec",
}

_TORCH_DTYPE_NAMES = {
    "float16": "float16",
    "bfloat16": "bfloat16",
    "float32": "float32",
    "float64": "float64",
    "double": "float64",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
    "bool": "bool",
}

# aclnn / kernel / geir：两方精度（浮点 mix_tolerance、整型/布尔按位相等）。
# 复制语义本身逐位确定（cast 两侧同为 RNE），容差只兜底极端量化差异。
_TOLERANCE = {
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
    "float32": {"standard": "mix_tolerance"},
    "float64": {"standard": "mix_tolerance"},
    "int8": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "uint16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "uint32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint64": {"standard": "binary_equal"},
    "bool": {"standard": "binary_equal"},
}

# e2e torch：同形 in-place 复制，三方（src 克隆）元素数与输出一致，
# 浮点可用 cross_check；cross_check 仅支持 fp16/bf16/fp32，其余按位相等。
_E2E_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "float64": {"standard": "mix_tolerance"},
    "int8": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "uint16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "uint32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint64": {"standard": "binary_equal"},
    "bool": {"standard": "binary_equal"},
}


def _as_list(value):
    """TensorList 槽位规整为 list（单张量/嵌套 tuple 均可）。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _to_torch(value):
    """numpy → torch 桥接（kernel 通路 numpy 入参）；torch 张量直通。

    bfloat16 的 numpy 载体（ml_dtypes / void）torch 不接受：按 int16 位模式
    重建 torch.bfloat16，保留原始位型。
    """
    import torch

    if isinstance(value, torch.Tensor):
        return value
    array = numpy.asarray(value)
    if "bfloat16" in str(array.dtype):
        return torch.from_numpy(numpy.ascontiguousarray(array).view(numpy.int16)).view(torch.bfloat16)
    return torch.from_numpy(numpy.ascontiguousarray(array))


def _to_numpy(value):
    """torch → numpy 桥接（kernel 通路 golden 输出契约）。

    bfloat16 按 int16 位模式导出再重铸 ml_dtypes.bfloat16（环境缺包时退
    float32——仅影响极少数无 ml_dtypes 环境，比对侧 dtype 解析会显式暴露）。
    """
    import torch

    if not isinstance(value, torch.Tensor):
        return numpy.asarray(value)
    tensor = value.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        try:
            import ml_dtypes

            return tensor.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
        except ImportError:
            return tensor.view(torch.float32).numpy()
    return tensor.numpy()


def _torch_dtype(dtype_name):
    import torch

    return getattr(torch, _TORCH_DTYPE_NAMES.get(str(dtype_name), str(dtype_name)))


def foreach_copy_aclnn_golden(x, out=None, **kwargs):
    """aclnn 通路 golden —— aclnnForeachCopy(x, out)。

    参数名/顺序对齐 aclnnForeachCopyGetWorkspaceSize（函数形式按位绑定）：
    x/out 均为 TensorList（CPU torch 张量，成员可能为非连续 as_strided 视
    图）；out 为纯输出占位（随机初始化，golden 生成先于设备执行，故原地
    改写会被整 storage 带上板，kernel 以相同值覆写头部、尾部不动）。

    返回 out 成员列表（顶层扁平，与 flat_output_tensor_indexes 一一对应）。
    """
    import torch

    del kwargs
    x_list = _as_list(x)
    if out is None:
        return [_to_numpy(t.detach().clone()) for t in x_list]
    out_list = _as_list(out)
    for slot, out_i in enumerate(out_list):
        if out_i is None or slot >= len(x_list) or x_list[slot] is None:
            continue
        x_t = _to_torch(x_list[slot])
        try:
            if tuple(x_t.shape) == tuple(out_i.shape):
                # 同形：copy_ 按逻辑元素复制（含 dtype cast 与 strided 视图），
                # 等价 op_api 的 Contiguous → ViewCopy 链
                out_i.copy_(x_t)
            else:
                # 放大形态（y[i] ≥ x[i]）：kernel 只写前 x.numel 个元素，尾部
                # 保持占位数据。staging 强制连续化后平铺头部拷贝，再按逻辑元素
                # 写回原视图
                count = min(x_t.numel(), out_i.numel())
                staging = out_i.detach().clone(memory_format=torch.contiguous_format)
                if count:
                    staging.reshape(-1)[:count].copy_(x_t.reshape(-1)[:count])
                out_i.copy_(staging)
        except RuntimeError:
            # broadcast 视图（stride 含 0，多元素单地址）：torch 禁止 copy_ 写
            # 入。被测侧 C++ ViewCopy 逐元素末写者胜，头部不覆盖全视图时落回
            # 占位单值；golden 保持视图原样（占位值）与之对齐——若被测实际
            # 语义不同将以精度 FAIL 暴露，而非此处 GOLDEN_FAILURE 崩掉
            logging.warning(
                "[%s] out[%d] is an unwritable view (broadcast/overlap); golden leaves it as-is",
                "aclnnForeachCopy", slot,
            )
    return list(out_list)


def foreach_copy_kernel_golden(x, **kwargs):
    """kernel / geir 通路 golden —— foreach_copy(x) → y。

    入参 x 为 TensorList（numpy 数组）；输出 dtype 取自 kwargs（output_dtypes
    嵌套结构首槽即 y 列表；Promote 场景为抬档值，头值不受影响），shape 取 x
    成员自身。

    为何 shape 用 x 而非 CSV 声明的 y：geir 执行的 GE 图按算子 InferShape 推
    输出 = 输入 shape（放大形态 y[i] > x[i] 在 GE 侧不存活，实测输出数组恒为
    x 形状）；kernel 路径下 x 形状 golden 亦成立（_alloc_output_buffers 按
    golden shape 采纳分配，kernel 头部拷贝恰好写满）。dtype 仍按声明 y dtype
    （Cast 映射 fp32→fp16/bf16 等），与被测输出 dtype 对齐。返回 numpy 成员
    列表。
    """
    import torch

    x_list = _as_list(x)
    out_dtypes = kwargs.get("output_dtypes") or ()
    y_dtypes = _as_list(out_dtypes[0]) if out_dtypes else None

    results = []
    for slot, x_i in enumerate(x_list):
        if x_i is None:
            continue
        x_t = _to_torch(x_i)
        if y_dtypes is not None and slot < len(y_dtypes) and y_dtypes[slot]:
            dtype = _torch_dtype(y_dtypes[slot])
        else:
            dtype = x_t.dtype
        y_t = x_t.detach().to(dtype)
        results.append(_to_numpy(y_t))
    return results


def torch_foreach_copy_golden(self, src, non_blocking=False, **kwargs):
    """e2e torch 通路 golden —— torch._foreach_copy_(self, src, non_blocking)。

    in-place 语义：克隆 self 后 torch._foreach_copy_ 原位复制（CPU copy_
    含 dtype cast 与同形约束，与被测侧 op-plugin 行为一致）。参数按 API 签
    名位序绑定（self/src），non_blocking 在 CPU 参考上无语义（忽略）。

    结果回转 CSV 声明的 self dtype：cross_check 自动 Promote 会把 self 抬
    档（fp16/bf16→fp32），而 NPU 写回真实 fp16/bf16 self 必然量化——不回
    转时 mixed dtype 用例（self fp16 ← src fp32）golden 恒高精度、NPU 恒
    量化，三方比对虚假 FAIL（实测 |t-g|≈0.25 即 fp16 半 ULP）。同 dtype 用
    例值为原档可精确表示，回转无损。声明 dtype 经 kwargs["tensor_dtypes"]
    （嵌套结构首槽即 self 列表）。
    """
    del non_blocking
    import torch

    targets = [t.detach().clone(memory_format=torch.preserve_format) for t in _as_list(self)]
    sources = _as_list(src)
    if targets:
        torch._foreach_copy_(targets, sources)
    declared = _as_list((kwargs.get("tensor_dtypes") or ())[0]) if kwargs.get("tensor_dtypes") else None
    if declared is None:
        return targets
    return [t.to(_torch_dtype(declared[i])) if i < len(declared) and declared[i] else t
            for i, t in enumerate(targets)]


class _TorchForeachCopyE2e:
    """e2e torch 三方参照 —— 远端（GPU）只送 src（in-place self 槽被
    output_tensor_indexes 滤除），同形用例下克隆 src 即与输出逐值一致。"""

    def __call__(self, src=None, **kwargs):
        del kwargs
        return [t.detach().clone() for t in _as_list(src)]


class ForeachCopyKernelSpec:
    """foreach_copy kernel/geir spec —— numpy 承载，尾部填 1。"""

    golden = staticmethod(foreach_copy_kernel_golden)
    tolerance = _TOLERANCE


class ForeachCopyAclnnSpec:
    """aclnnForeachCopy spec —— torch 承载，out 占位原位改写（放大形态尾部
    逐位对齐 HBM 读回）。不配 third_party，理由见文件头。"""

    golden = staticmethod(foreach_copy_aclnn_golden)
    tolerance = _TOLERANCE


class TorchForeachCopySpec:
    """torch._foreach_copy_ e2e spec —— 同形 in-place 复制。"""

    golden = staticmethod(torch_foreach_copy_golden)
    third_party = {"torch": _TorchForeachCopyE2e}
    tolerance = _E2E_TOLERANCE
