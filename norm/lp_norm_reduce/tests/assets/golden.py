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
"""LpNormReduce 多通路 golden(TestSpec 范式)。

docs/REQUIREMENTS.md 的通路支持结论：

| 通路   | 支持 | 依据 |
|--------|------|------|
| kernel | ✅   | op_kernel/lp_norm_reduce.cpp + arch35 DAG |
| geir   | ✅   | common/inc/op_graph/op_nn_proto_extend.h 的 REG_OP(LpNormReduce) |
| aclnn  | ❌   | 无 op_api/ 目录，CMake 用 ACLNNTYPE aclnn_exclude，A2 侧也无 aclnnLpNormReduce |
| e2e    | ❌   | strings libtorch_npu.so | grep -i "aclnnLpNorm\\|LpNormReduce" 命中 0 |

kernel 与 geir 共用注册键(算子蛇形名)，故 __spec__ 只有一条。
"""

import hashlib
import os

# golden 在 CPU 侧计算，不需要 NPU 后端；关闭 torch 的设备后端自动加载，
# 避免 torch_npu 与当前 CANN 版本不匹配时 import torch 直接抛 RuntimeError。
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:
    _bf16 = None

__spec__ = {
    # kernel + geir 共用同一个注册键
    "lp_norm_reduce": "LpNormReduceKernelSpec",
}
__golden__ = {"kernel": {"lp_norm_reduce": "lp_norm_reduce_golden"}}

# p 的两个无穷哨兵，与 canndev lp_norm_reduce.py 的 Constant.CONST_INF 一致
P_SENTINEL_POS_INF = 2147483647
P_SENTINEL_NEG_INF = -2147483648

# 三方精度(cross_check)需要竞品 GPU 环境；未就绪时用本机 stat_rel_err 判，
# 通过 LPNR_CROSS_CHECK=1 切到三方标准。
_CROSS = os.environ.get("LPNR_CROSS_CHECK", "0") == "1"
_STANDARD = "cross_check" if _CROSS else "stat_rel_err"

_TOL = {
    "float32": {"standard": _STANDARD, "level": "L1"},
    "float16": {"standard": _STANDARD, "level": "L1"},
    "bfloat16": {"standard": _STANDARD, "level": "L1"},
}


def _attr(kwargs, name, default):
    """CSV 里的 attributes 可能是字符串，统一转成 default 的类型。"""
    v = kwargs.get(name)
    if v is None and isinstance(kwargs.get("attributes"), dict):
        v = kwargs["attributes"].get(name)
    if v is None:
        return default
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "false", "yes", "no"):
            return s in ("true", "yes")
        try:
            return type(default)(v)
        except (TypeError, ValueError):
            return default
    return v


def _to_torch(a):
    """NumPy（含 ml_dtypes.bfloat16）到 Torch 的位保真转换。"""
    a = np.ascontiguousarray(a)
    if a.dtype.name == "bfloat16":
        if _bf16 is None:
            raise RuntimeError("bfloat16 golden requires the ml-dtypes package")
        return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(a)


def _to_numpy(t):
    """Torch 到 NumPy（含 ml_dtypes.bfloat16）的位保真转换。"""
    if t.dtype == torch.bfloat16:
        if _bf16 is None:
            raise RuntimeError("bfloat16 golden requires the ml-dtypes package")
        return t.contiguous().view(torch.uint16).numpy().view(_bf16)
    return t.numpy()


def _normalize_axes(rank, axes):
    """空列表表示全轴；负轴 +rank；重复轴去重，保持首次出现顺序。"""
    if axes is None:
        axes = []
    if not isinstance(axes, (list, tuple)):
        raise TypeError("axes must be a list or tuple of integers")
    if rank == 0:
        if axes:
            raise ValueError("rank-0 input only accepts empty axes")
        return ()
    if len(axes) == 0:
        return tuple(range(rank))
    out = []
    for a in axes:
        a = int(a)
        if a < -rank or a >= rank:
            raise ValueError(f"axis {a} is outside [-{rank}, {rank})")
        a = a + rank if a < 0 else a
        if a not in out:
            out.append(a)
    return tuple(out)


def _integer_power(base, exponent):
    """用整数 p 做 exponentiation-by-squaring，不经 float(p) 降精度。"""
    result = torch.ones_like(base)
    factor = base
    remaining = int(exponent)
    while remaining:
        if remaining & 1:
            result = result * factor
        remaining >>= 1
        if remaining:
            factor = factor * factor
    return result


def _reduce_lp(x, p, dims, keepdim):
    """LpNormReduce 的归约段语义。只做归约，不做 1/p 次开方，epsilon 不参与计算。

    - p == INT32_MAX  -> max(|x|)
    - p == INT32_MIN  -> min(|x|)
    - p == 0          -> 非零元素个数(NaN != 0 成立，计入)
    - p == 1          -> sum(|x|)
    - p >= 2          -> sum(|x|^p)

    除 INT32_MIN sentinel 外的有限负 p 非法；无穷分支的归约域为空也非法。
    """
    if p < 0 and p != P_SENTINEL_NEG_INF:
        raise ValueError("finite negative p is not supported")

    a = torch.abs(x)
    has_empty_reduction = any(a.shape[dim] == 0 for dim in dims)
    if p == P_SENTINEL_POS_INF:
        if has_empty_reduction:
            raise ValueError("+inf reduction over an empty domain is undefined")
        return torch.amax(a, dim=dims, keepdim=keepdim)
    if p == P_SENTINEL_NEG_INF:
        if has_empty_reduction:
            raise ValueError("-inf reduction over an empty domain is undefined")
        return torch.amin(a, dim=dims, keepdim=keepdim)
    if p == 0:
        return torch.ne(a, 0).to(a.dtype).sum(dim=dims, keepdim=keepdim)
    if p == 1:
        return a.sum(dim=dims, keepdim=keepdim)
    return _integer_power(a, p).sum(dim=dims, keepdim=keepdim)


def _compute(x, **kwargs):
    """全程 torch.Tensor 进、list[torch.Tensor] 出。"""
    p = int(_attr(kwargs, "p", 2))
    axes = _attr(kwargs, "axes", [])
    keepdim = bool(_attr(kwargs, "keepdim", False))

    # 只向上兜底(fp16/bf16 在 CPU 上算子覆盖不全)，不向下砍精度
    calc = x if x.dtype in (torch.float32, torch.float64) else x.to(torch.float32)
    dims = _normalize_axes(calc.dim(), axes)
    return [_reduce_lp(calc, p, dims, keepdim).to(x.dtype)]


def _customize_inputs(x, **kwargs):
    """按用例名注入确定性特殊值，覆盖随机均匀分布取不到的语义。

    - `zeros_*`  ：约 1/3 元素置精确 0（含少量 -0.0）。p=0 的"非零元素个数"语义
                   只有输入里真有 0 才验得到；均匀随机取不到精确 0。
    - `infnan_*` ：注入 +inf/-inf/NaN/±0.0，验 IEEE 传播口径。
    - 其余用例原样返回。

    种子取自 testcase_name 的 md5（不用内置 hash()，它跨进程不稳定），
    保证 NPU 侧与 golden 侧拿到同一份输入且可复现。
    """
    name = str(kwargs.get("testcase_name", ""))
    if not (name.startswith("zeros_") or name.startswith("infnan_")):
        return (x,)

    arr = np.asarray(x)
    if arr.size == 0:
        return (x,)
    seed = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    flat = arr.reshape(-1).copy()
    n = flat.size

    if name.startswith("zeros_"):
        idx = rng.choice(n, size=max(1, n // 3), replace=False)
        flat[idx] = 0.0
        # 留一小撮 -0.0：|-0.0| == 0，同样不该计入非零个数
        flat[idx[: max(1, idx.size // 10)]] = -0.0
    else:
        specials = np.array([np.inf, -np.inf, np.nan, 0.0, -0.0], dtype=flat.dtype)
        k = min(n, max(specials.size, n // 20))
        idx = rng.choice(n, size=k, replace=False)
        flat[idx] = specials[rng.integers(0, specials.size, size=k)]

    return (np.ascontiguousarray(flat.reshape(arr.shape)),)


class _Compose:
    """竞品标杆：用 torch 原生算子按算法语义拼接（在远端 GPU server 上执行）。

    参数名与 op_host/lp_norm_reduce_def.cpp 的属性名逐字一致。
    """

    def __init__(self, *, p=2, axes=(), keepdim=False, epsilon=1e-12, **kwargs):
        self.p = int(p)
        self.axes = list(axes) if axes is not None else []
        self.keepdim = bool(keepdim)
        # epsilon 不参与计算，仅为签名对齐保留
        self.epsilon = float(epsilon)

    def __call__(self, x, **kwargs):
        if self.p < 0 and self.p != P_SENTINEL_NEG_INF:
            raise ValueError("finite negative p is not supported")

        # 竞品路径独立使用 PyTorch 高层算子拼接，不调用本地 golden 的 _compute/_integer_power。
        # 输入先升到FP32、输出再回落到原dtype，保证 cross_check 比较的是同一输出精度。
        calc = x if x.dtype in (torch.float32, torch.float64) else x.to(torch.float32)
        dims = _normalize_axes(calc.dim(), self.axes)
        a = torch.abs(calc)
        has_empty_reduction = any(a.shape[dim] == 0 for dim in dims)
        if self.p == P_SENTINEL_POS_INF:
            if has_empty_reduction:
                raise ValueError("+inf reduction over an empty domain is undefined")
            result = torch.amax(a, dim=dims, keepdim=self.keepdim)
        elif self.p == P_SENTINEL_NEG_INF:
            if has_empty_reduction:
                raise ValueError("-inf reduction over an empty domain is undefined")
            result = torch.amin(a, dim=dims, keepdim=self.keepdim)
        elif self.p == 0:
            result = torch.count_nonzero(a, dim=dims).to(a.dtype)
            if self.keepdim:
                for dim in sorted(dims):
                    result = result.unsqueeze(dim)
        elif self.p == 1:
            result = torch.sum(a, dim=dims, keepdim=self.keepdim)
        else:
            result = torch.sum(torch.pow(a, self.p), dim=dims, keepdim=self.keepdim)
        return [result.to(x.dtype)]


class LpNormReduceKernelSpec:
    """kernel + geir 共用。golden 收 numpy.ndarray，返 numpy.ndarray。

    参数名取自 op_host/lp_norm_reduce_def.cpp：p / axes / keepdim / epsilon。
    """

    def golden(x, p=2, axes=None, keepdim=False, epsilon=1.0e-12, **kwargs):
        attributes = kwargs.get("attributes")
        if isinstance(attributes, dict):
            p = attributes.get("p", p)
            axes = attributes.get("axes", axes)
            keepdim = attributes.get("keepdim", keepdim)
            epsilon = attributes.get("epsilon", epsilon)
        t = _to_torch(x)
        outs = _compute(
            t,
            p=p,
            axes=[] if axes is None else axes,
            keepdim=keepdim,
            epsilon=epsilon,
            **kwargs,
        )
        od = kwargs.get("output_dtypes") or []
        od = [d[0] if isinstance(d, (list, tuple)) else str(d) for d in od]
        res = []
        for i, o in enumerate(outs):
            arr = _to_numpy(o)
            # 全轴归约且 keepdim=false 时算子输出是 rank-0 标量，
            # 用例 CSV 按 (1,) 表达同一块数据，这里对齐成 1 维避免 shape 告警
            if arr.ndim == 0:
                arr = arr.reshape(1)
            if i < len(od) and str(arr.dtype) != od[i]:
                arr = arr.astype(_bf16 if od[i] == "bfloat16" else od[i])
            res.append(arr)
        return res

    customize_inputs = _customize_inputs
    third_party = {"torch": _Compose}
    tolerance = _TOL


def lp_norm_reduce_golden(x, p=2, axes=None, keepdim=False, epsilon=1.0e-12, **kwargs):
    """兼容旧TTK入口；参数名与op_host定义一致。"""
    attributes = kwargs.get("attributes")
    if isinstance(attributes, dict):
        p = attributes.get("p", p)
        axes = attributes.get("axes", axes)
        keepdim = attributes.get("keepdim", keepdim)
        epsilon = attributes.get("epsilon", epsilon)

    is_numpy = isinstance(x, np.ndarray)
    tensor = _to_torch(x) if is_numpy else x
    output = _compute(
        tensor,
        p=p,
        axes=[] if axes is None else axes,
        keepdim=keepdim,
        epsilon=epsilon,
        **kwargs,
    )[0]
    if output.dim() == 0:
        output = output.reshape(1)
    return _to_numpy(output) if is_numpy else output


# 【不存在】aclnn 通路：本算子无 op_api/ 目录，op_host/CMakeLists.txt 用
#   ACLNNTYPE aclnn_exclude 显式排除；canndev A2 侧只有 level0 l0op::LpNormReduce
#   且全仓无 L2 调用者，无 aclnnLpNormReduce 接口与文档。
# 【不存在】e2e(torch 单算子) 通路：
#   strings $(python3 -c "import torch_npu,os;print(os.path.dirname(torch_npu.__file__))")/lib/libtorch_npu.so \
#     | grep -i "aclnnLpNorm\|LpNormReduce"  命中 0。
