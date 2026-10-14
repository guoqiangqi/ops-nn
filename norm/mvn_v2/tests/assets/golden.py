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
"""MVNV2 TestSpec（Kernel / GEIR 通路）。

对标识别
    MVNV2 无原生竞品 API：PyTorch / TF 都没有 MeanVarianceNormalization 融合算子，
    spec.yaml `reference_oracle.absent: true`，ONNX MeanVarianceNormalization 仅为
    语义基准。故 golden 与 third_party 均用 **Torch 小算子拼接**，cross_check
    level = L0（小算子拼接 → L0）。计算过程不以 numpy 代替 torch 小算子；numpy 只
    用于 Kernel 通路的入出参转换。

公式（spec.yaml math_semantics / DESIGN §1）
    mean     = reduce_mean(x, axes, keepdims=True)
    residual = x - mean
    variance = reduce_mean(residual * residual, axes, keepdims=True)
    y        = residual / (sqrt(variance) + eps)   # eps 加在 sqrt 之后，不在方差内部
    输出 shape 与 dtype 均与输入一致。

通路
    Kernel —— CSV `op_name` = mvnv2，入出参 numpy.ndarray。
    GEIR   —— 复用 Kernel 注册名；op_type `MVNV2` 的 snake 形式 `mvn_v2` 一并注册。
    ACLNN  —— 不在范围：`norm/mvn_v2` 无 op_api 目录，REQUIREMENTS §5.5 记
              `aclnnMVNV2` 待新建，构建产物无 aclnn 符号，故不注册 `aclnnMVNV2`
              （通路以构建产物为准，不按文档超前注册）。
    golden 双形态自适应：收 numpy 返 numpy、收 torch.Tensor 返 torch.Tensor。

精度口径（三分）
    golden      —— fp64 累加，输出 cast 回**收到的** dtype。Promote（cross_check
                   自动开启）下收到 fp32（原 fp16）/ fp64（原 fp32）即输出
                   fp32 / fp64，既不砍回 FP32 也不 cast_back 回原 dtype；native
                   （两方）下收到 fp16 即输出 fp16。
                   取 fp64 而非 spec `accumulator_dtype: float32`：kernel 用 Kahan
                   累加 + 两轮中心化修正（mvn_v2_kernel.h `KahanAccumulateScalar` /
                   `correctionPass`），本身已接近 fp64；golden 若只做朴素 fp32 规约
                   会比被测更粗，颠倒 oracle 关系。实测 401408 个 fp16 常量 65504
                   全轴规约：朴素 fp32 标杆输出 1.0，真值应为 0。
    third_party —— 竞品原生口径：按收到的原 dtype 直算，不升精度、不 cast。与
                   golden 粒度不同，cross_check ratio 分母不会因同实现同粒度归零。

axes 归一（逐值对齐 host tiling `mvn_v2_tiling_arch35.cpp`）
    host 行为：属性缺省 → 默认 {0,2,3}，且 rank < 4 并等于默认值时按 rank 过滤
    （:638-644）；`OP_CHECK_IF(axesVec[i] < 0 || axesVec[i] >= rank)` → GRAPH_FAILED
    （:646-651）；`FuseAxisFourSteps` 用 `isR[axis] = true` 布尔掩码标规约轴
    （:66-68），因此重复轴天然幂等。golden 逐条对应：
      - 缺省 / NaN 标量 → 默认 (0, 2, 3) 中 < rank 的轴。
      - **重复轴去重** —— `torch.mean` / `tf.reduce_mean` 遇重复轴直接报错
        （"dim N appears multiple times in the list of dims"），而 host 掩码幂等，
        去重才是与设备一致的语义。这是本次修复的根因。
      - 负轴 / 越界轴 → 抛 ValueError。host 直接 GRAPH_FAILED、spec
        `global_constraints` 亦要求 `0 <= axis < rank(x)`；golden 不得为设备拒绝的
        输入伪造真值，也不得静默改用例迁就实现。
      - 显式 `[]` → 保留为空，等价每元素自成 size-1 规约组（spec.yaml notes /
        DESIGN §2）。不可交给 `torch.mean(dim=[])`：空 dim 会被解释为全轴规约。

边界
    空 tensor            → 同 shape 空输出（host isEmpty 分支 SetBlockDim(1) 直接返回；
                           0 元素规约会得 nan，必须短路）。
    axes=[] 且 eps != 0  → 全 0：residual = 0、variance = 0 → 0 / (0 + eps) = 0。
    axes=[] 且 eps == 0  → 0 / 0 = nan，按 IEEE，不夹 0（spec.yaml §2 / DESIGN §2）。
    rank-0 标量          → 默认轴按 rank 过滤后为空，等价 size-1 规约。
"""

import math

__spec__ = {"mvnv2": "MVNV2TestSpec", "mvn_v2": "MVNV2TestSpec"}

_DEFAULT_AXES = (0, 2, 3)
_RANK_4 = 4


def _is_missing(axes):
    """属性缺省判定：None，或框架把缺省 ListInt 落成的 NaN 标量（0-d 亦覆盖）。"""
    if axes is None:
        return True
    if isinstance(axes, (list, tuple)) or getattr(axes, "ndim", 0) >= 1:
        return False
    try:
        return math.isnan(float(axes))
    except (TypeError, ValueError):
        return False


def _axis_items(axes):
    """把 axes 摊平成 python 标量列表：torch.Tensor / ndarray / 标量 / 序列通吃。

    不做范围处理，也不吞非法类型——静默回退到默认轴会让 golden 算出与用例无关的
    真值（旧实现 `np.isnan(ndarray)` 抛 ValueError 被 except 吞掉即此坑）。
    """
    if hasattr(axes, "detach"):
        axes = axes.detach().cpu().reshape(-1).tolist()
    elif hasattr(axes, "tolist") and not isinstance(axes, (list, tuple)):
        axes = axes.tolist()
    if isinstance(axes, (list, tuple)):
        return [a.tolist() if hasattr(a, "tolist") else a for a in axes]
    return [axes]


def _axis_int(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("MVNV2 axes contains NaN.")
        if not value.is_integer():
            raise ValueError(f"MVNV2 axes entry {value} is not an integer.")
    return int(value)


def _normalize_axes(axes, rank):
    """解析规约轴为升序去重元组（可为空）。语义见模块 docstring「axes 归一」。"""
    if _is_missing(axes):
        return tuple(a for a in _DEFAULT_AXES if a < rank)
    items = _axis_items(axes)
    # host: rank < 4 且显式值恰为默认 {0,2,3} 时按 rank 过滤，而不是判越界。
    if rank < _RANK_4 and tuple(items) == _DEFAULT_AXES:
        items = [a for a in items if a < rank]
    resolved = []
    for item in items:
        axis = _axis_int(item)
        if axis < 0 or axis >= rank:
            raise ValueError(
                f"MVNV2 axes entry {axis} out of range [0, {rank}): host tiling "
                "OP_CHECK_IF(axesVec[i] < 0 || axesVec[i] >= rank) rejects it with "
                "GRAPH_FAILED, so no golden is fabricated for it."
            )
        if axis not in resolved:
            resolved.append(axis)
    return tuple(sorted(resolved))


def _to_torch(x):
    """入参 → torch.Tensor。返回 (tensor, 出参是否需要转回 numpy)。

    numpy↔torch 优先走 ttk utilities，ImportError 时回退 as_tensor（兼容 np 标量 /
    0-d / F-order / 只读数组）。MVNV2 只支持 float16 / float32（def.cpp DataType），
    不涉及 bf16-as-void / complex32 / 4-bit 桥接。
    """
    import numpy
    import torch

    if isinstance(x, torch.Tensor):
        return x, False
    arr = x if isinstance(x, numpy.ndarray) else numpy.asarray(x)
    try:
        from ttk.utilities.dtypes import numpy_to_torch_tensor
    except ImportError:
        return torch.as_tensor(numpy.ascontiguousarray(arr)), True
    return numpy_to_torch_tensor(arr), True


def _from_torch(tensor, as_numpy):
    if not as_numpy:
        return tensor
    try:
        from ttk.utilities.dtypes import torch_to_numpy_tensor
    except ImportError:
        return tensor.detach().cpu().numpy()
    return torch_to_numpy_tensor(tensor)


def _mvn_v2(x, eps, axes, compute_dtype):
    """Torch 小算子拼接。axes 须已归一；compute_dtype=None 表示按 x.dtype 原生直算。

    输出 dtype 恒等于 x.dtype —— Promote 下即「收到什么 dtype 就返回什么 dtype」。
    """
    import torch

    if x.numel() == 0:
        return torch.empty_like(x)

    out_dtype = x.dtype
    if compute_dtype is None or x.dtype == compute_dtype:
        x_compute = x
    else:
        x_compute = x.to(compute_dtype)

    if axes:
        mean = torch.mean(x_compute, dim=axes, keepdim=True)
        residual = x_compute - mean
        variance = torch.mean(residual * residual, dim=axes, keepdim=True)
    else:
        # 显式 axes=[] / rank-0：每元素自成 size-1 规约组 → mean = x、residual = 0、
        # variance = 0。eps == 0 时 0/0 按 IEEE 得 nan，不夹 0。
        residual = x_compute - x_compute
        variance = residual * residual

    y = residual / (torch.sqrt(variance) + float(eps))
    return y if y.dtype == out_dtype else y.to(out_dtype)


class MVNV2TestSpec:
    """MVNV2 kernel / GEIR 测试规范。"""

    @staticmethod
    def golden(x, eps=1.0e-9, axes=None, **kwargs):
        # kwargs 收框架注入的 golden_mode / original_output_dtypes / testcase_name 等。
        # 输出 dtype 恒等于收到 dtype，Promote 与 native 由 dtype 自然区分，无需分支。
        del kwargs
        import torch

        tensor, as_numpy = _to_torch(x)
        resolved = _normalize_axes(axes, tensor.dim())
        return [_from_torch(_mvn_v2(tensor, eps, resolved, torch.float64), as_numpy)]

    class ThirdPartyImpl:
        """竞品原生口径：按收到的原 dtype 直算，不升精度、不 cast。"""

        def __init__(self, *, eps=1.0e-9, axes=None, **kwargs):
            del kwargs
            self.eps = float(eps)
            self.axes = axes

        def __call__(self, x, **kwargs):
            del kwargs
            tensor, as_numpy = _to_torch(x)
            resolved = _normalize_axes(self.axes, tensor.dim())
            return [_from_torch(_mvn_v2(tensor, self.eps, resolved, None), as_numpy)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L0"},
        "float32": {"standard": "cross_check", "level": "L0"},
    }
