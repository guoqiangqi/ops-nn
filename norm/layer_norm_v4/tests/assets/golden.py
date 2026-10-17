#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""LayerNormV4 golden（TestSpec 多通路）。

注册键与通路（键必须与用例 CSV 完全一致）：
  - ``layer_norm_v4``                  Kernel / GEIR（共用 op_name，见 def.cpp）
  - ``aclnnLayerNorm``                 ACLNN（api_name，形参名来自 aclnn_layer_norm.h）
  - ``aclnnLayerNormWithImplMode``     ACLNN（多 implMode 属性）
  - ``aclnnFastLayerNorm``             ACLNN（直通 LayerNormV4 的高性能入口）
  - ``torch.nn.functional.layer_norm`` E2E（torch 侧唯一原生通路）

不存在的通路（grep 实测证据，按仓内惯例显式声明）：
  - tf/onnx E2E：canndev ``ops/built-in/framework/tf_plugin/layer_norm_plugin.cc`` 等
    插件对接的是经典 LayerNorm 算子，不含 LayerNormV4/aclnnFastLayerNorm 的插件，
    故本文件不注册 tf 键。

精度口径：
  - golden 在 CPU 求真值，内部提升到 float32（任一输入为 float64 时提升到 float64），
    返回前按通路声明 cast 回目标 dtype（Kernel：y 随 x、mean/rstd 恒 float32）。
    该升精度只作用于 golden，不影响 third_party 的输入契约。
  - third_party 采用原生 ``torch.ops.aten.native_layer_norm`` 直调：接收与 NPU 相同
    值/shape/dtype 的逻辑输入，适配层不做任何 .float()/.to() 升精度。
  - aclnnFastLayerNorm 官方文档声明累加序优化存在精度差异，其 tolerance 单独放宽一档。
  - implMode 只影响 NPU 侧实现选择（高精度/高性能/keep-fp16），golden 恒按高精度
    语义计算；高性能模式用例的额外容差经 CSV 的 precision_tolerances 列声明。
"""

__spec__ = {
    "layer_norm_v4": "LayerNormV4KernelSpec",
    "aclnnLayerNorm": "AclnnLayerNormSpec",
    "aclnnLayerNormWithImplMode": "AclnnLayerNormWithImplModeSpec",
    "aclnnFastLayerNorm": "AclnnFastLayerNormSpec",
    "torch.nn.functional.layer_norm": "TorchLayerNormSpec",
}

# 存量兼容入口：旧 __golden__ loader（仅 Kernel 命名空间；GEIR 复用 Kernel 键）。
__golden__ = {
    "kernel": {
        "layer_norm_v4": "layer_norm_v4_golden",
    },
}

import numpy as np
import torch

try:
    import ml_dtypes

    _BF16 = np.dtype(ml_dtypes.bfloat16)
except ImportError:  # pragma: no cover
    _BF16 = None

# 阈值校准依据（TTK stat_rel_err 判据：mere < th 且 mare < 10*th）：
# 实测 21 个仓内 kernel 用例 mere ~1e-6，mare 上界 ~1.7%，超限元素全部是
# |y|~1e-6 量级的近零抵消值（绝对误差 ~1e-9，bf16 的 2-ulp 级），属 NPU 与
# CPU 参考的正常舍入差。threshold 取 4e-3 与用例 CSV precision_tolerances
# (0.004) 口径对齐；f32 必须显式声明，否则落到框架默认 2^-13=1.22e-4，
# 对抵消元素的 mare 过苛；bf16 按 eps 放宽一倍。
_TOLERANCE = {
    "float32": {"standard": "stat_rel_err", "threshold": 4e-3},
    "float16": {"standard": "stat_rel_err", "threshold": 4e-3},
    "bfloat16": {"standard": "stat_rel_err", "threshold": 8e-3},
}

# aclnnFastLayerNorm：接口文档声明“累加序优化导致精度存在差异”，阈值放宽一档。
_FAST_TOLERANCE = {
    "float32": {"standard": "stat_rel_err", "threshold": 8e-3},
    "float16": {"standard": "stat_rel_err", "threshold": 8e-3},
    "bfloat16": {"standard": "stat_rel_err", "threshold": 1.6e-2},
}


def _as_int_list(normalized_shape):
    """int 数组/Tensor/list/tuple -> python int 列表（归约轴大小 R1..Rj）。"""
    if normalized_shape is None:
        return []
    if isinstance(normalized_shape, torch.Tensor):
        return [int(v) for v in normalized_shape.detach().cpu().reshape(-1).tolist()]
    if isinstance(normalized_shape, np.ndarray):
        return [int(v) for v in normalized_shape.reshape(-1).tolist()]
    if isinstance(normalized_shape, (list, tuple)):
        return [int(v) for v in normalized_shape]
    return [int(normalized_shape)]


def _to_torch(arr):
    """numpy（含 ml_dtypes bfloat16）-> CPU torch.Tensor。"""
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu()
    data = np.ascontiguousarray(arr)
    if _BF16 is not None and data.dtype == _BF16:
        return torch.from_numpy(data.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(data)


def _resolve_np_dtype(dt):
    if isinstance(dt, np.dtype):
        return dt
    name = str(dt)
    if name in ("bfloat16", "bf16") and _BF16 is not None:
        return _BF16
    alias = {
        "float16": "float16",
        "fp16": "float16",
        "half": "float16",
        "float32": "float32",
        "fp32": "float32",
        "float": "float32",
        "float64": "float64",
        "fp64": "float64",
        "double": "float64",
    }
    return np.dtype(alias.get(name, name))


def _shape_of(t):
    if isinstance(t, torch.Tensor):
        return tuple(int(v) for v in t.shape)
    if isinstance(t, np.ndarray):
        return tuple(int(v) for v in t.shape)
    return ()


def _is_absent(tensor):
    """可选输入缺席：None 或 0 元素（TTK 对 absent 输入以空数组传入）。"""
    if tensor is None:
        return True
    try:
        return tensor.numel() == 0
    except AttributeError:
        return tensor.size == 0


def _effective_norm_dims(x, normalized_shape, gamma):
    """归一化维度 R1..Rj 的可靠推导。

    算子语义上 R1..Rj == gamma.shape == x 的尾部 j 维（j 为 normalized_shape
    输入的元素个数）。Kernel/GEIR 用例中 normalized_shape 输入按
    input_data_ranges 随机生成（值不可信，仅元素个数有意义），因此仅当传入值
    与 x 尾部维度自洽时才信任（ACLNN/E2E 的语义值场景），否则按
    gamma.shape / x 尾部维度推导——与算子 tiling 只读 ns 张量 shape 的行为对齐。
    """
    ns = _as_int_list(normalized_shape)
    x_shape = _shape_of(x)
    if (
        ns
        and all(v > 0 for v in ns)
        and tuple(x_shape[len(x_shape) - len(ns) :]) == tuple(ns)
    ):
        return ns
    if not _is_absent(gamma):
        return [int(v) for v in _shape_of(gamma)]
    j = len(ns)
    if 0 < j <= len(x_shape):
        return [int(v) for v in x_shape[len(x_shape) - j :]]
    return []


def _fill_param(tensor, normalized_shape, value, dtype):
    """可选参数缺席时按算子语义补全：gamma 空 -> 全 1，beta 空 -> 全 0。"""
    if not _is_absent(tensor):
        return tensor
    return torch.full(normalized_shape, value, dtype=dtype)


def _native_layer_norm(x, normalized_shape, weight, bias, eps):
    """CPU 真值：至少 float32 计算（任一输入 float64 时用 float64）。"""
    compute = (
        torch.float64
        if any(t.dtype == torch.float64 for t in (x, weight, bias))
        else torch.float32
    )
    y, mean, rstd = torch.ops.aten.native_layer_norm(
        x.to(compute),
        normalized_shape,
        weight.to(compute),
        bias.to(compute),
        float(eps),
    )
    return y, mean, rstd


# ---------------------------------------------------------------------------
# Kernel / GEIR golden：输入为 numpy.ndarray，参数名与顺序来自 layer_norm_v4_def.cpp
# （x, normalized_shape, gamma, beta；属性 epsilon）。
# ---------------------------------------------------------------------------


def _kernel_golden(x, normalized_shape, gamma=None, beta=None, epsilon=1e-5, **kwargs):
    x_t = _to_torch(x)
    ns = _effective_norm_dims(x_t, normalized_shape, gamma)
    w_t = _fill_param(
        _to_torch(gamma) if not _is_absent(gamma) else None, ns, 1.0, x_t.dtype
    )
    b_t = _fill_param(
        _to_torch(beta) if not _is_absent(beta) else None, ns, 0.0, x_t.dtype
    )
    y, mean, rstd = _native_layer_norm(x_t, ns, w_t, b_t, float(epsilon))

    out_dtypes = kwargs.get("output_dtypes") or []
    src_dtype = x.dtype if isinstance(x, np.ndarray) else np.dtype("float32")
    y_dt = _resolve_np_dtype(out_dtypes[0]) if len(out_dtypes) > 0 else src_dtype
    mean_dt = (
        _resolve_np_dtype(out_dtypes[1]) if len(out_dtypes) > 1 else np.dtype("float32")
    )
    rstd_dt = (
        _resolve_np_dtype(out_dtypes[2]) if len(out_dtypes) > 2 else np.dtype("float32")
    )
    return [
        y.numpy().astype(y_dt, copy=False),
        mean.to(torch.float32).numpy().astype(mean_dt, copy=False),
        rstd.to(torch.float32).numpy().astype(rstd_dt, copy=False),
    ]


def layer_norm_v4_golden(
    x, normalized_shape, gamma=None, beta=None, epsilon=1e-5, **kwargs
):
    """旧 ``__golden__`` 兼容入口，与 Kernel TestSpec 共用同一计算核心。"""
    return _kernel_golden(x, normalized_shape, gamma, beta, epsilon=epsilon, **kwargs)


class _KernelTorchThirdParty:
    """Kernel/GEIR 三方标杆：原生 aten 直调，不做任何升精度。"""

    def __call__(
        self, x, normalized_shape, gamma=None, beta=None, epsilon=1e-5, **kwargs
    ):
        ns = _effective_norm_dims(x, normalized_shape, gamma)
        w = _fill_param(gamma, ns, 1.0, x.dtype)
        b = _fill_param(beta, ns, 0.0, x.dtype)
        y, mean, rstd = torch.ops.aten.native_layer_norm(x, ns, w, b, float(epsilon))
        return [y, mean, rstd]


class LayerNormV4KernelSpec:
    """Kernel/GEIR TestSpec；参数与约束遵循 layer_norm_v4_def.cpp。"""

    golden = _kernel_golden
    third_party = {"torch": _KernelTorchThirdParty}
    tolerance = _TOLERANCE


# ---------------------------------------------------------------------------
# ACLNN golden：输入为 torch.Tensor，形参名与顺序来自 aclnn_layer_norm.h
# （input, normalizedShape, weightOptional, biasOptional, eps, out,
#   meanOutOptional, rstdOutOptional[, implMode]）。
# ---------------------------------------------------------------------------


def _aclnn_golden(
    input,
    normalizedShape=None,
    weightOptional=None,
    biasOptional=None,
    eps=1e-5,
    out=None,
    meanOutOptional=None,
    rstdOutOptional=None,
    **kwargs,
):
    ns = _effective_norm_dims(input, normalizedShape, weightOptional)
    w = _fill_param(weightOptional, ns, 1.0, input.dtype)
    b = _fill_param(biasOptional, ns, 0.0, input.dtype)
    y, mean, rstd = _native_layer_norm(input, ns, w, b, float(eps))

    y_dt = out.dtype if out is not None else input.dtype
    mean_dt = meanOutOptional.dtype if meanOutOptional is not None else torch.float32
    rstd_dt = rstdOutOptional.dtype if rstdOutOptional is not None else torch.float32
    return [y.to(y_dt), mean.to(mean_dt), rstd.to(rstd_dt)]


def _aclnn_impl_mode_golden(
    input,
    normalizedShape=None,
    weightOptional=None,
    biasOptional=None,
    eps=1e-5,
    out=None,
    meanOutOptional=None,
    rstdOutOptional=None,
    implMode=0,
    **kwargs,
):
    # implMode 只选择 NPU 侧实现（0 高精度/1 高性能/2 keep-fp16），golden 恒按高精度语义。
    del implMode
    return _aclnn_golden(
        input,
        normalizedShape,
        weightOptional,
        biasOptional,
        eps=eps,
        out=out,
        meanOutOptional=meanOutOptional,
        rstdOutOptional=rstdOutOptional,
        **kwargs,
    )


class _AclnnTorchThirdParty:
    """ACLNN 三方标杆：原生 aten 直调，不做任何升精度。"""

    def __call__(
        self,
        input,
        normalizedShape=None,
        weightOptional=None,
        biasOptional=None,
        eps=1e-5,
        **kwargs,
    ):
        ns = _effective_norm_dims(input, normalizedShape, weightOptional)
        w = _fill_param(weightOptional, ns, 1.0, input.dtype)
        b = _fill_param(biasOptional, ns, 0.0, input.dtype)
        y, mean, rstd = torch.ops.aten.native_layer_norm(input, ns, w, b, float(eps))
        return [y, mean, rstd]


class AclnnLayerNormSpec:
    """aclnnLayerNorm TestSpec；mean/rstd 经接口层 Cast 支持多种输出 dtype。"""

    golden = _aclnn_golden
    third_party = {"torch": _AclnnTorchThirdParty}
    tolerance = _TOLERANCE


class AclnnLayerNormWithImplModeSpec:
    """aclnnLayerNormWithImplMode TestSpec；implMode 仅影响 NPU 实现选择。"""

    golden = _aclnn_impl_mode_golden
    third_party = {"torch": _AclnnTorchThirdParty}
    tolerance = _TOLERANCE


class AclnnFastLayerNormSpec:
    """aclnnFastLayerNorm TestSpec；out 与 input 同 dtype，累加序差异放宽容差。"""

    golden = _aclnn_golden
    third_party = {"torch": _AclnnTorchThirdParty}
    tolerance = _FAST_TOLERANCE


# ---------------------------------------------------------------------------
# E2E golden：torch.nn.functional.layer_norm（单输出 y）。
# ---------------------------------------------------------------------------


def _e2e_golden(input, normalized_shape, weight=None, bias=None, eps=1e-5, **kwargs):
    ns = _effective_norm_dims(input, normalized_shape, weight)
    weight = None if _is_absent(weight) else weight
    bias = None if _is_absent(bias) else bias
    return [torch.nn.functional.layer_norm(input, ns, weight, bias, float(eps))]


class TorchLayerNormSpec:
    """E2E TestSpec；third_party 即 torch 原生 F.layer_norm。"""

    golden = _e2e_golden
    third_party = {"torch": "torch.nn.functional.layer_norm"}
    tolerance = _TOLERANCE
