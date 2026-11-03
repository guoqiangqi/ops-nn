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
import math

import numpy as np

import torch

# ---------------------------------------------------------------------------
# ±inf 编码（Float 属性无法稳定序列化 ±inf，全链路统一编码）
# ---------------------------------------------------------------------------
INF_POS_SENTINEL = 2147483647.0
INF_NEG_SENTINEL = -2147483648.0
INF_SENTINEL_TOL = 1.0


def _normalize_axes(axes, rank):
    """空 axes -> 全轴；负轴 +rank 折算；去重（首次出现）；升序。"""
    if isinstance(axes, torch.Tensor):
        axes = axes.tolist()
    axes_list = list(axes) if axes else []
    if not axes_list:
        axes_list = list(range(rank))
    seen = set()
    for a in axes_list:
        if not -rank <= a < rank:
            raise ValueError(f"axis {a} out of range for rank {rank}")
        seen.add(a + rank if a < 0 else a)
    return sorted(seen)


# ===========================================================================
# Thirdparty golden class（核心计算，供 SIMT/第三方框架调用）
# ===========================================================================
class LpNormReduceV2:
    """LpNormReduceV2 golden: y = sum(|x|^p) along axes.

    The framework calls __init__ and __call__ with the same named parameters.
    Input dtype conversion (fp16/bf16 -> fp32) is done in __init__; __call__
    performs pure computation. The final result cast is in the return
    statement (per framework convention, return-statement casts are allowed).

    third_party（三方标杆，torch vendor）：golden 走 abs().pow().sum() 小算子拼接，
    三方走 7 分块独立序幂和——两条独立舍入轨迹互为交叉校验；
    ThirdPartyImpl.__call__ 计入性能比对时间。
    """

    # 精度判据（Spec.tolerance 按 dtype 路由，见 ttk docs/Precision_Comparison.md）：
    #   float32 -> cross_check L1（三方交叉，ratio 门限 mare 5.0 / mere 1.5 / rmse 1.5，
    #     分母 2^-14 夹底；前提=三方与 golden 独立误差源，见 ThirdPartyImpl 注释）。
    #     用例输出元素数必须 >=64（rmse/mere 为两个 N 样本估计之比，F 分布：
    #     N=64 单例失败 1.75e-4、N=32 达 5.9e-3、N<=4 必挂）——ST 用例已全量
    #     对齐（输出 <128 的 f32 常规 p 用例已 bump，6 个标量输出用例转 f16）。
    #   float16/bfloat16 -> stat_rel_err（阈值 fp16 2^-10 / bf16 2^-7，判定
    #     mere<th 且 mare<10th）。不用 cross_check：三方与 golden 均为 fp32 内部
    #     累加后 cast 低精度输出，1-ulp straddle 率 ~2^-14/元素，三方 rmse 常为
    #     0（cast 逐位一致）→ 夹底门限退化为绝对 1.5x2^-11/2^-8，输出量级 >1e3
    #     处不可达且 ~8%/轮 翻转；低精度输出的三方比对无统计信息量。
    # CSV 的 precision_tolerances/absolute_precision 为 legacy 字段，仅 close/cosine
    # 读取，stat_rel_err/cross_check 下无效。
    # 不用 mixed（生态默认）：逐元素 atol+rtol 门可通过，但 max_abs_error_limit 为
    # 固定绝对硬上限（fp32 1e-2），本算子无界 reduce 输出（|g| 至 1.7e11）下独立
    # fp32 求和序 ulp 级偏差 0.06~6.6e5，一般 p 用例全部越限；mixed 适用于输出
    # 量级有界的逐元素算子（如 softmax 0~1）。
    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "stat_rel_err"},
    }

    def __init__(self, x, p=2.0, axes=None, keepdim=False, epsilon=1e-12, **kwargs):
        """Receive raw inputs; pre-convert low-precision tensors to fp32."""
        self._orig_dtype = x.dtype
        # 输入转换前置：fp16/bf16 -> fp32（__call__ 内不再做转换）
        self._x = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        self._p = float(p)
        self._keepdim = bool(keepdim)
        # epsilon 不参与计算（家族签名对齐保留）
        self._rank = x.dim()
        self._axes = _normalize_axes(axes, self._rank)

    def __call__(self, x, p=2.0, axes=None, keepdim=False, epsilon=1e-12, **kwargs):
        """Pure computation on pre-converted data (no dtype conversion here)."""
        dims = tuple(self._axes)
        p = self._p

        if math.isclose(p, INF_POS_SENTINEL, rel_tol=0.0, abs_tol=INF_SENTINEL_TOL):
            result = self._x.abs().amax(dim=dims, keepdim=self._keepdim)
        elif math.isclose(p, INF_NEG_SENTINEL, rel_tol=0.0, abs_tol=INF_SENTINEL_TOL):
            result = self._x.abs().amin(dim=dims, keepdim=self._keepdim)
        elif p == 0.0:
            # NaN != 0 -> counts as non-zero; ±0 counts as zero.
            # torch.sum(dtype=...) avoids .float() attribute conversion in __call__
            result = torch.sum(
                self._x != 0, dim=dims, keepdim=self._keepdim, dtype=torch.float32
            )
        else:
            # General p (including negative): sum(|x|^p)
            # x=0 with p<0 gives inf (matches PyTorch vector_norm(ord<0))
            result = self._x.abs().pow(p).sum(dim=dims, keepdim=self._keepdim)

        # Result cast is in the return statement (framework allows this)
        return result.to(self._orig_dtype)

    # -----------------------------------------------------------------------
    # 三方标杆（torch vendor，框架按 vendor 自动转换 numpy->torch.Tensor）
    # 精度设计：三方与 golden 必须是两条独立的舍入轨迹（cross_check 的三比值
    # 分母依赖三方误差 ~ulp 级）。不可用 torch 现成归约接口（vector_norm 与
    # golden 的 abs().pow().sum() 共享同一套 aten 归约内核，块划分对称时
    # |b-g| 塌缩到亚 ulp → rmse_party 落到 2^-14 夹底之下 → 门限退化为
    # 绝对 9.2e-5 ≈ 0.09 ulp，物理不可达，ST 18 用例 rmse(5.02>1.5) 根因；
    # 翻转序同理不可用——torch 块划分对翻转对称时逐位相等，实测多个 R 塌缩）。
    # 采用 7 分块（与 torch 的 8/128 网格不可通约，划分永不重合）：
    #   R<=7  ：显式倒序线性（与 golden 的正序不同轨迹）
    #   R>7   ：pad 到 7 的倍数 -> reshape(...,n7//7,7) -> sum(-1) -> sum(-1)
    # 误差 pairwise 级（~1.4 ulp），独立于 golden 的 aten 级联。
    # 映射点（精确路径，序无关，保留现成接口）：
    #   p=0        -> vector_norm(x, 0)  = 非零计数（norm 即幂和）
    #   p=±inf 哨兵 -> vector_norm(x, ±inf) = max/min|x|（norm 即幂和）
    #   一般 p     -> 直接 7 分块幂和（与 golden 同式、不同序）
    #   负 p 含零  -> 0^负=inf，与 golden 语义一致
    # -----------------------------------------------------------------------
    class ThirdPartyImpl:
        """三方实现：7 分块独立序幂和（cross_check 的独立误差源）。"""

        # 7 与 torch 归约内核的 8/128 网格不可通约
        PARTY_CHUNK = 7

        def __init__(self, x, p=2.0, axes=None, keepdim=False, epsilon=1e-12, **kwargs):
            """判断/转换/属性预处理全部前置（__call__ 只留纯计算）。"""
            self._orig_dtype = x.dtype
            self._x = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
            pf = float(p)
            if math.isclose(
                pf, INF_POS_SENTINEL, rel_tol=0.0, abs_tol=INF_SENTINEL_TOL
            ):
                self._ord = float("inf")
            elif math.isclose(
                pf, INF_NEG_SENTINEL, rel_tol=0.0, abs_tol=INF_SENTINEL_TOL
            ):
                self._ord = float("-inf")
            else:
                self._ord = pf
            self._dims = tuple(_normalize_axes(axes, x.dim()))
            self._keepdim = bool(keepdim)
            # epsilon 不参与计算（家族签名对齐保留）

        def __call__(self, x, **kwargs):
            if self._ord == 0.0 or math.isinf(self._ord):
                # 精确路径（计数/最值，序无关）：norm 即幂和
                result = torch.linalg.vector_norm(
                    self._x, self._ord, dim=self._dims, keepdim=self._keepdim
                )
                return [result.to(self._orig_dtype)]

            # 幂项计算镜像 kernel 的模式划分（误差总体与 NPU 同构，三方比对
            # 的比值才有意义）：p=1 abs / p=2 平方（均精确）；其余走
            # exp(p*ln|x|) 超越函数路径（与 golden 的 torch.pow 不同实现，
            # ulp 级差异与 NPU 的硬件 exp/log 同量级——p<0 时幂和被最小
            # |x| 项支配，逐元素 pow 噪声主导 |a-g|，三方若无同构噪声则
            # 比值退化为 pow 噪声/序噪声 > 1.5 误判）。
            xa = self._x.abs()
            if self._ord == 1.0:
                pv = xa
            elif self._ord == 2.0:
                pv = xa * xa
            else:
                pv = torch.exp(torch.log(xa) * self._ord)
            rest = [d for d in range(pv.dim()) if d not in self._dims]
            # 归约轴（升序）移至末尾后展平，再按 7 分块求和
            t = pv.permute(rest + list(self._dims))
            flat = t.flatten(len(rest))
            n = flat.shape[-1]
            if n == 0:
                result = flat.sum(dim=-1)  # 空归约轴：全 0（与 golden 一致）
            elif n <= self.PARTY_CHUNK:
                acc = flat[..., n - 1].clone()
                for i in range(n - 2, -1, -1):
                    acc = acc + flat[..., i]
                result = acc
            else:
                c = self.PARTY_CHUNK
                n7 = -(-n // c) * c
                pad = torch.zeros(flat.shape[:-1] + (n7,), dtype=flat.dtype)
                pad[..., :n] = flat
                result = (
                    pad.reshape(flat.shape[:-1] + (n7 // c, c)).sum(dim=-1).sum(dim=-1)
                )
            if self._keepdim:
                for pos in self._dims:
                    result = result.unsqueeze(pos)
            return [result.to(self._orig_dtype)]

    third_party = {"torch": ThirdPartyImpl}


# ---------------------------------------------------------------------------
# __spec__ registration: framework uses this to discover the golden class
# key 必须与 CSV 的 op_name 完全一致（snake_case，skill 规则 1 / SpecLoader.load 按
# op_name 查索引；PascalCase 会导致 spec miss → 服务端退化 api 模式报
# "cannot resolve api"）
# ---------------------------------------------------------------------------
__spec__ = {
    "lp_norm_reduce_v2": "LpNormReduceV2",
}


# ===========================================================================
# TTK 兼容层（numpy <-> torch 转换 + __golden__ 注册）
# ===========================================================================
def _is_bf16_numpy(arr):
    """ml_dtypes bfloat16 numpy 数组识别（torch.from_numpy 不支持该 dtype）。"""
    return isinstance(arr, np.ndarray) and arr.dtype.name == "bfloat16"


def _bf16_numpy_to_torch(arr):
    """ml_dtypes bfloat16 -> torch.bfloat16（uint16 位视图无损搬运）。"""
    return torch.from_numpy(np.ascontiguousarray(arr).view(np.uint16)).view(
        torch.bfloat16
    )


def _torch_to_bf16_numpy(tensor):
    """torch.bfloat16 -> ml_dtypes bfloat16 numpy（int16 位视图无损搬运）。"""
    import ml_dtypes

    return tensor.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)


def _tensor_dtype_bf16():
    import ml_dtypes

    return ml_dtypes.bfloat16


def _lp_norm_reduce_core(x_tensor, p, axes, keepdim):
    """调用 thirdparty 类完成核心计算（torch 域）。"""
    golden = LpNormReduceV2(x_tensor, p=p, axes=axes, keepdim=keepdim)
    return golden(x_tensor, p=p, axes=axes, keepdim=keepdim)


def lp_norm_reduce_v2_golden(
    x, *, p=2.0, axes=[], keepdim=False, epsilon=1e-12, **kwargs
):
    """Golden function for lp_norm_reduce_v2 (TTK kernel mode).

    All the parameters (names and order) follow lp_norm_reduce_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor（dtype 与 x 一致）
    """
    # epsilon 不参与计算（Reduce 段语义，参数为家族签名对齐保留）
    _ = epsilon
    if isinstance(x, torch.Tensor):
        return _lp_norm_reduce_core(x, p, list(axes), keepdim).numpy()
    if _is_bf16_numpy(x):
        res = _lp_norm_reduce_core(_bf16_numpy_to_torch(x), p, list(axes), keepdim)
        return _torch_to_bf16_numpy(res)
    res = _lp_norm_reduce_core(torch.from_numpy(x), p, list(axes), keepdim)
    return res.numpy().astype(x.dtype, copy=False)


# ---------------------------------------------------------------------------
# __golden__ registration: TTK 框架使用此注册发现 golden 函数
# ---------------------------------------------------------------------------
__golden__ = {
    "kernel": {"lp_norm_reduce_v2": "lp_norm_reduce_v2_golden"},
}
