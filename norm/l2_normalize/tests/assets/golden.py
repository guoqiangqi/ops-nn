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
TTK TestSpec for l2_normalize (kernel / GEIR 通路, arch35/Ascend950).

通路支持表（依据仓内公共 REG_OP、OpDef 和实际目录结构）:

| 通路   | 支持 | 依据 |
|--------|------|------|
| kernel | ✅   | op_kernel/arch35 有 arch35 实现 |
| geir   | ✅   | common/inc/op_graph/op_nn_proto_extend.h 有公共 REG_OP(L2Normalize) |
| aclnn  | ❌   | canndev / ops-nn 均无 op_api/l2_normalize,无 aclnnL2Normalize |
| e2e    | ❌   | strings libtorch_npu.so | grep -i "aclnnL2Normalize\\|L2Normalize" = 0 命中 |
| tf     | ❌   | Ascend950(arch35/3510)融合白名单未启用canndev的L2Normalize融合Pass |
| onnx   | ❌   | canndev / ops-nn 均无L2Normalize的ONNX插件映射 |

三份资产各司其职:
    golden       —— 真值,torch 算子拼接(mul/sum/clamp/sqrt/div),fp64 计算
    third_party  —— 三方标杆,远端 GPU 原生 torch.nn.functional.normalize
    tolerance    —— 浮点输出 cross_check(NPU/竞品 相对 golden 的误差比值)

公式源自 ascend910b 的算法规格(dynamic/l2_normalize.py:63-70),不是被测内核:

    s = sum(x*x, axis, keepdims=True)
    n = sqrt(max(s, eps))            # eps 作用在“平方和”上,先 max 后 sqrt
    y = x / n

⚠️ 别套用 l2_normalize_grad 的 max(sqrt(s), eps):那是反向算子的口径,前向不同。

axis 实现语义（依据公共 REG_OP、l2_normalize_def.cpp 与 Host ResolveAxis；
重复轴是non-contract鲁棒性行为）:
    - 元素取值 [-rank, rank),负值加 rank;
    - 实现按集合处理(排序去重)，但公开支持面不承诺重复轴;
    - 空列表 = 不归约,每个元素自成一组(y = x / sqrt(max(x*x, eps)))。

Canonical IO order (l2_normalize_def.cpp):
    inputs : x
    outputs: y(同 x dtype/shape)
    attrs  : axis(OPTIONAL ListInt={}), eps(OPTIONAL float=1e-4)
"""

import ast
import math

import numpy as np
import torch
import torch.nn.functional as F

# Spec.tolerance 只认官方四标准:stat_rel_err / binary_equal / cross_check / quant
# (close、requant 是 CLI 专用别名,写进 Spec 会 InvalidSpecError)。
_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
}


def _attr(kwargs, name, default):
    """取属性:优先顶层 kwargs,其次 attributes 字典;CSV 里可能是字符串。"""
    v = kwargs.get(name)
    if v is None:
        attrs = kwargs.get("attributes")
        if isinstance(attrs, dict):
            v = attrs.get(name)
    if v is None:
        return default
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return default
    return v


def _resolve_axes(axis, rank):
    """负轴归一 + 去重 + 排序;返回 list[int]。空列表表示不归约。"""
    if axis is None:
        return []
    if isinstance(axis, (int, np.integer)):
        axis = [int(axis)]
    elif isinstance(axis, (list, tuple, np.ndarray)):
        axis = [int(a) for a in axis]
    else:
        return []
    resolved = set()
    for a in axis:
        resolved.add(a + rank if a < 0 else a)
    return sorted(resolved)


def _normalize(xf, axes, eps):
    """已经是目标精度的 torch.Tensor 进 / 出。全部是 torch 库算子拼接,不手写 numpy 公式。"""
    sq = xf * xf
    s = sq.sum(dim=axes, keepdim=True) if axes else sq
    n = torch.sqrt(torch.clamp(s, min=eps))
    return xf / n


def _compute(x, **kwargs):
    """torch.Tensor 进 / 出(fp64 真值),返回 [y],顺序照 def.cpp。

    fp64 而非 fp32:平方和是长归约,fp32 golden 自带规约误差、可能误 flag 内核;
    L2 归一化无对消,fp64 即数学真值。与 l2_normalize_grad 的 fp64 golden 约定一致。
    """
    axes = _resolve_axes(_attr(kwargs, "axis", []), x.dim())
    eps = float(_attr(kwargs, "eps", 1e-4))
    return [_normalize(x.to(torch.float64), axes, eps)]


class _L2NormalizeNative:
    """三方标杆:远端 GPU 原生 torch.nn.functional.normalize。

    PyTorch 的 eps 是范数下限，而本算子的 eps 是平方和下限；对正 eps 使用
    sqrt(eps) 后两者数学等价。axis 为空时给每个元素临时增加一个长度为 1 的维度，
    以保留“每个元素自成一组”的公开语义。eps<=0 仅用于内部 non-contract 回归，
    其平方和下限等价于 0，不扩大公开支持面。
    参数名与 def.cpp 逐字一致(x / axis / eps)。
    """

    def __init__(self, *, axis=(), eps=1e-4, **_):
        self.axis = axis
        self.eps = float(eps)

    def __call__(self, x, **_):
        axes = _resolve_axes(self.axis, x.dim())
        native_eps = math.sqrt(self.eps) if self.eps > 0.0 else 0.0
        if axes:
            y = F.normalize(x, p=2.0, dim=tuple(axes), eps=native_eps)
        else:
            y = F.normalize(x.unsqueeze(-1), p=2.0, dim=-1, eps=native_eps).squeeze(-1)
        return [y]


class L2NormalizeSpec:
    """kernel / GEIR 通路 spec:golden 收 numpy.ndarray、返 list[np.ndarray](fp64 真值)。"""

    def golden(x, **kwargs):
        outs = _compute(torch.from_numpy(np.ascontiguousarray(x)), **kwargs)
        return [o.numpy().astype(np.float64) for o in outs]

    def customize_inputs(x, **kwargs):
        """Inject deterministic IEEE-754 values for explicitly named DFX cases.

        Random ranges cannot guarantee NaN, infinities or signed zero.  The GEIR
        invoke-path generator marks the cases that need exact values in their
        testcase names; all ordinary cases keep the framework-generated input.
        """
        name = str(kwargs.get("testcase_name", ""))
        if "_dfx_special_" not in name or x.size == 0:
            return (x,)

        data = np.array(x, copy=True)
        flat = data.reshape(-1)
        if "zero_eps" in name:
            pattern = np.array([0.0, -0.0], dtype=data.dtype)
        elif "signed_zero" in name:
            pattern = np.array([0.0, -0.0, 1.0, -1.0], dtype=data.dtype)
        else:
            pattern = np.array(
                [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, -1.0, 0.25, -0.25],
                dtype=data.dtype,
            )
        flat[:] = np.resize(pattern, flat.size)
        return (data,)

    third_party = {"torch": _L2NormalizeNative}
    tolerance = _TOL


def l2_normalize_golden(x, **kwargs):
    """保留 __golden__ 约定入口(上库件,签名照 def.cpp),与 Spec 共用同一实现。"""
    return L2NormalizeSpec.golden(x, **kwargs)[0]


__spec__ = {"l2_normalize": "L2NormalizeSpec"}
__golden__ = {"kernel": {"l2_normalize": "l2_normalize_golden"}}

# 【不存在】aclnn 通路:canndev/ops-nn 均无 op_api/l2_normalize，本算子 CMakeLists.txt 也明确
#           使用 aclnn_exclude；A2 亦无公共 aclnn。
# 【不存在】e2e 通路:torch_npu 二进制无 aclnnL2Normalize 引用，且仓内无对应注册包装。
# 【不支持】tf 通路:canndev虽有Square→Sum→Maximum→Rsqrt→Mul融合Pass,但Ascend950对应的
#           arch35/3510融合白名单未启用该Pass;ATC探针最终图保留五个原语节点。
# 【不存在】onnx 通路:canndev/ops-nn均无built-in L2Normalize的ONNX插件映射。
# 【不涉及】caffe 通路:canndev contrib 存在遗留Caffe解析插件,但它绑定的是FP16/NC1HWC0等不兼容
#            contrib契约,不属于canonical built-in REG_OP或本次arch35交付通路。
