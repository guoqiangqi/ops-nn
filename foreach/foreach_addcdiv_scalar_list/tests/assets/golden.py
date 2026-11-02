#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""foreach_addcdiv_scalar_list 三方 Golden — 标量列表除加。

公式: y[i] = x1[i] + scalars[i] * (x2[i] / x3[i])，scalars[i] 为第 i 个
tensor 的标量系数。商先除后乘（除先结合序），商为工作精度单独舍入，
乘加为融合(fma)求值（s·q 精确积 + x1 单次舍入），仅最终一次舍入回
原生 dtype。支持 fp16/fp32/bf16。

精度语义（纯函数：收到什么精度就在该精度算）:
  - 工作精度由收到输入的 dtype 决定: fp16/bf16 输入按算子契约在 fp32
    opmath 域计算后单次舍入回原生 dtype; fp32 输入在 fp32 域直算;
    fp64 输入的乘加求和在 fp64 真值域直算。输出 dtype 与收到输入的
    dtype 一致。商（x2/x3）为算子 opmath 契约的 fp32 单独舍入中间量
    （含其溢出 ±inf/下溢 ±0 语义），不随收到精度抬高。
  - 不读取任何 TTK 模式字段（golden_mode 等）: 调用方抬升输入精度时，
    golden 在抬升后的精度对乘加求和取真值（如收到 fp64 即 fp64 直出），
    输出量化的对齐职责属比对器/容差设计。
"""

__spec__ = {
    "foreach_addcdiv_scalar_list": "ForeachAddcdivScalarListKernelSpec",
    "ForeachAddcdivScalarList": "ForeachAddcdivScalarListKernelSpec",
    "aclnnForeachAddcdivScalarList": "AclnnForeachAddcdivScalarListSpec",
    "torch._foreach_addcdiv": "TorchForeachAddcdivScalarListSpec",
    "torch._foreach_addcdiv.ScalarList": "TorchForeachAddcdivScalarListSpec",
}

import numpy as np

# 精度标准: 计算类浮点走三方交叉比对(cross_check); 逐 dtype 数值容差与
# 算子 spec.yaml 的 numerical_tolerance 一致(fp32=5e-4, fp16=1e-3,
# bf16=2^-7; bf16 档按混合比对口径须覆盖其输出量化噪声(半 ulp 2^-8),
# 取生态默认档), metric=max_relative, level 为 cross_check 比对预设档位注记。
_TOLERANCE = {
    "float16": {
        "standard": "cross_check",
        "level": "L1",
        "rtol": 1.0e-3,
        "atol": 1.0e-3,
        "metric": "max_relative",
    },
    "float32": {
        "standard": "cross_check",
        "level": "L1",
        "rtol": 5.0e-4,
        "atol": 5.0e-4,
        "metric": "max_relative",
    },
    "bfloat16": {
        "standard": "cross_check",
        "level": "L1",
        "rtol": 2.0**-7,
        "atol": 2.0**-7,
        "metric": "max_relative",
    },
}


def _to_scalar(v):
    import torch

    if isinstance(v, np.ndarray):
        return v.reshape(-1)[0].item()
    if isinstance(v, torch.Tensor):
        return v.reshape(-1)[0].item()
    return v


def _to_scalars(v):
    import torch

    if isinstance(v, (np.ndarray, torch.Tensor)):
        return v.reshape(-1).tolist()
    return [_to_scalar(t) for t in v]


def _work_dtype(out_dtype):
    """工作精度: fp16/bf16 按算子契约在 fp32 opmath 域计算; 其余 dtype 原精度直算。"""
    import torch

    if out_dtype == torch.float16 or out_dtype == torch.bfloat16:
        return torch.float32
    return out_dtype


# ---------------- 除先计算 ----------------


def _compute_divfirst(x1l, x2l, x3l, scalars):
    """div-first 计算：q = x2/x3 先除，乘加按融合(fma)语义求值。

    商为 fp32 单独舍入（算子 opmath 域契约：三种 dtype 输入统一提升到
    fp32 计算中间量，除法即设备端 std::fma(alpha, t1/t2, input) 求值序中
    的 fp32 商，含其溢出 ±inf/下溢 ±0 语义）。标量乘商与 x1 的加法在
    工作精度求值：s·q 的精确积在 fp64 域求出后与 x1 求和、仅最终一次
    舍入回工作精度（fp32 工作域与设备端单次舍入的融合乘加一致；fp64
    工作域为抬升精度下的真值求和）。

    f64 求和在 |x1| 小于积的 f64 ulp 时会把 x1 吸收，和恰落相邻 fp32
    可表示值中点（完美平局）则 round-half-to-even 落到偶尾数侧；真实
    fma 的精确和由 x1 打破平局、按偏离方向定向舍入。此处以 two-sum
    误差项判别平局并按精确和的偏离方向调整落点（与融合单次舍入对齐，
    IEEE fma 单次舍入的数学定义，仅 fp32 工作域）。fp64 工作域的舍入
    目标即 f64 栅格，平局定向在 f64 表示界内不可分辨，直接取 f64 求和值。
    """
    import torch

    if len(x1l) == 0:
        return []
    # 商：除法在 fp32 域单独舍入（opmath 契约；输入为 fp32 栅格值时
    # .to(fp32) 逐位无损）
    q = torch._foreach_div(
        [t.to(torch.float32) for t in x2l], [t.to(torch.float32) for t in x3l]
    )
    to32 = x1l[0].dtype == torch.float32
    result = []
    for qi, x1i, s in zip(q, x1l, scalars):
        a64 = x1i.to(torch.float64)
        p64 = qi.to(torch.float64) * s
        sum64 = a64 + p64
        if to32:
            # Knuth two-sum：精确和 = sum64 + err（f64 域逐位精确）
            bv = sum64 - a64
            err = (a64 - (sum64 - bv)) + (p64 - bv)
            # sum64 恰为相邻 fp32 可表示值中点（尾数低 29 位 == 2^28）且精确
            # 和偏离中点时，将 sum64 朝偏离方向移 1 个 f64 ulp，使 .to(f32)
            # 的 RNE 落到真实 fma 的同侧
            bits = sum64.view(torch.int64)
            tie = (bits & 0x1FFFFFFF) == 0x10000000
            towardInf = bits >= 0
            bits = torch.where(
                tie & (err > 0), torch.where(towardInf, bits + 1, bits - 1), bits
            )
            bits = torch.where(
                tie & (err < 0), torch.where(towardInf, bits - 1, bits + 1), bits
            )
            result.append(bits.view(torch.float64).to(torch.float32))
        else:
            result.append(sum64)
    return result


class _TorchForeachAddcdivScalarListImpl:
    def __init__(self, scalars, **kwargs):
        self._scalars = _to_scalars(scalars)

    def __call__(self, x1, x2, x3, **kwargs):
        import torch

        return list(torch._foreach_addcdiv(x1, x2, x3, self._scalars))


class _TorchForeachAddcdivScalarListE2EImpl:
    def __init__(self, scalars, **kwargs):
        self._scalars = _to_scalars(scalars)

    def __call__(self, *args, scalars=None):
        import torch

        return list(torch._foreach_addcdiv(args[0], args[1], args[2], self._scalars))


_THIRD_PARTY = {"torch": _TorchForeachAddcdivScalarListImpl}
_E2E_THIRD_PARTY = {"torch": _TorchForeachAddcdivScalarListE2EImpl}


class ForeachAddcdivScalarListKernelSpec:
    """Kernel 路径 — list[np.ndarray] -> list[np.ndarray]。div-first 计算，
    工作精度随收到输入的 dtype（fp16/bf16 经 fp32 opmath 域），输出 dtype
    与收到输入一致。"""

    def golden(x1, x2, x3, scalars, **kwargs):
        import torch

        def _np_to_torch(t):
            # bf16 无 numpy 原生 dtype: torch.from_numpy 对 ml_dtypes.bfloat16
            # 数组抛 TypeError, 经 uint16 位视图携带位型投递(不经 f32 中转)
            arr = np.ascontiguousarray(t)
            if arr.dtype.name == "bfloat16":
                return (
                    torch.from_numpy(arr.view("uint16"))
                    .view(torch.bfloat16)
                    .reshape(t.shape)
                )
            return torch.from_numpy(arr).reshape(t.shape)

        # reshape(t.shape): 0-dim 输入经 ascontiguousarray 会升为 (1,)，此处恢复原 shape
        x1l = [_np_to_torch(t) for t in x1]
        x2l = [_np_to_torch(t) for t in x2]
        x3l = [_np_to_torch(t) for t in x3]
        s = _to_scalars(scalars)
        out_dtype = x1l[0].dtype if x1l else torch.float32
        work = _work_dtype(out_dtype)
        f1 = [t.to(work) for t in x1l]
        f2 = [t.to(work) for t in x2l]
        f3 = [t.to(work) for t in x3l]
        y = _compute_divfirst(f1, f2, f3, s)
        result = [t.to(out_dtype) for t in y]
        # 输出侧对称: bf16 经 uint16 位视图回 numpy, 按输入数组自带 dtype 还原位型
        return [
            r.view(torch.uint16).numpy().view(np.asarray(t).dtype)
            if r.dtype == torch.bfloat16
            else r.numpy()
            for r, t in zip(result, x1)
        ]

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class AclnnForeachAddcdivScalarListSpec:
    """ACLNN 路径 — list[torch.Tensor] -> list[torch.Tensor]。div-first 计算，
    工作精度随收到输入的 dtype（fp16/bf16 经 fp32 opmath 域），输出 dtype
    与收到输入一致。"""

    def golden(x1, x2, x3, scalars, out=None, **kwargs):
        import torch

        s = _to_scalars(scalars)
        out_dtype = x1[0].dtype if x1 else torch.float32
        work = _work_dtype(out_dtype)
        f1 = [t.to(work) for t in x1]
        f2 = [t.to(work) for t in x2]
        f3 = [t.to(work) for t in x3]
        y = _compute_divfirst(f1, f2, f3, s)
        if out is not None:
            # out 容器为调用方持有的输出缓冲, 工作精度结果经 copy_ 写入
            # 原生 dtype 容器, 量化发生在该调用方边界
            for o, r in zip(out, y):
                o.copy_(r)
            return list(out)
        return [t.to(out_dtype) for t in y]

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class TorchForeachAddcdivScalarListSpec:
    """E2E 路径 — list[torch.Tensor] -> list[torch.Tensor]。与其他通路同一
    纯函数语义：工作精度随收到输入的 dtype（fp16/bf16 经 fp32 opmath 域），
    输出 dtype 与收到输入一致。"""

    def golden(x1, x2, x3, scalars, **kwargs):
        import torch

        s = _to_scalars(scalars)
        out_dtype = x1[0].dtype if x1 else torch.float32
        work = _work_dtype(out_dtype)
        f1 = [t.to(work) for t in x1]
        f2 = [t.to(work) for t in x2]
        f3 = [t.to(work) for t in x3]
        y = _compute_divfirst(f1, f2, f3, s)
        return [t.to(out_dtype) for t in y]

    third_party = _E2E_THIRD_PARTY
    tolerance = _TOLERANCE
