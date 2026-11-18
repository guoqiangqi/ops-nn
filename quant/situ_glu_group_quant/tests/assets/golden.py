#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""situ_glu_group_quant Golden（TTK __spec__ 模式，参照 fused_adam 的 golden.py 先例）。

参考实现逐位复刻 cann-recipes-infer SituGluGroupQuant kernel 语义（已在真机与原算子
22 case 逐字节对拍验证）：
  1. gate = x 前半，up = x 后半（kernel 固定方向）
  2. gate 支路 beta * tanh(g/beta) * sigmoid(g)；up 支路 linear_beta * tanh(u/linear_beta)
  3. 两支路先 round-trip 到输入 dtype 再相乘（kernel 的
     kRoundToInput），True 时保留 fp32 中间结果
  4. act = 输入 dtype(gate_branch * up_branch)
  5. 每 32 元素一组取 amax，按 bf16 指数字段求 e8m0 scale（OCP 口径）：
       exp 字段 e（含 inf/nan 的 0xFF）-> e8m0 = clamp(e - 8, 0, 255)；
       inf/nan -> 0xFF；e <= 8 -> recip = 0；否则 recip = 2^(8-e)
  6. y = e4m3fn：bf16 输入路径积在 bf16 域舍入后 cast（SAT）；fp16 输入路径积在
     fp32 域直接 cast（对齐 ComputeDataVF 的 half 分支）
  7. y_scale = 每行 groupCount 个 e8m0 字节（reshape 为 [.., groupCount/2, 2]）

用例约束（与 recipes 上游场景一致）：
  - EPR = x.shape[-1] / 2 必须是 64 的倍数（保证 groupCount 为偶数，y_scale 无
    对齐尾字节；EPR%32!=0 的尾组行为是 recipes 原样遗留，golden 不覆盖）
  - group_index 由 customize_inputs 修为满额（sum == 总行数），padding 行不进
    TTK 用例（稀疏契约已由 bench 0xA5 哨兵对拍覆盖）
"""

import os

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import numpy as np
import torch

__spec__ = {
    # aclnnSituGluGroupQuant: 真实 aclnn 接口符号（op_api/aclnn_situ_glu_group_quant.h）
    "aclnnSituGluGroupQuant": "AclnnSituGluGroupQuantSpec",
}

# 输入修补钩子（参照 fused_adam / apply_adam_w_quant 的 customize_inputs）
__input__ = {
    "aclnn": {"aclnnSituGluGroupQuant": "customize_inputs"},
}

_GROUP = 32  # MXFP8 group size
_E4M3_EMAX = 8  # OCP scale 偏移


def _to_torch(t):
    if isinstance(t, torch.Tensor):
        return t
    return torch.as_tensor(np.asarray(t))


def _reference(x, group_index, beta, linear_beta, activate_left=False, weight=None):
    """Core reference. x: torch tensor on CPU of any rank; returns (y, y_scale)."""
    if not torch.is_tensor(x):
        x = _to_torch(x)
    orig_shape = tuple(x.shape)
    last = orig_shape[-1]
    epr = last // 2
    rows = x.numel() // last
    in_dtype = x.dtype

    xf = x.reshape(rows, last).float()
    # activate_left (owner decision, mirrors situ_mx_quant normal path):
    #   true  -> gate = first half, up = second half (recipes original)
    #   false -> gate = second half, up = first half (situ normal default, new)
    if activate_left:
        gate = xf[:, :epr]
        up = xf[:, epr:]
    else:
        gate = xf[:, epr:]
        up = xf[:, :epr]

    # Activation formulas mirror the kernel instruction chain step by step
    # (SituActivationVF: Muls/Exp/Adds/Div/Muls/Adds), same as the verified
    # bench C++ reference - do NOT use torch.tanh/torch.sigmoid builtins, their
    # numerics differ from the exp-composed chain and flip bf16 round boundaries.
    # KNOWN LIMITATION: torch.exp is correctly rounded while the device Exp
    # instruction is a hardware approximation; for inputs whose fp32 activation
    # lands within a few e-8 of a bf16 rounding midpoint (verified example:
    # bench case c06/c07 element [25,553], act_f32 sits 2e-8 above the midpoint)
    # the exit cast can round one bf16 ulp apart, which may shift a boundary y
    # byte by +/-1 e4m3 code. Both the port and the recipes original produce the
    # SAME byte on device (verified 0x40), so such elements are expected CPU
    # golden vs NPU divergences, not kernel defects.
    def _tanh_chain(v, scale):
        return scale * (2.0 / (1.0 + torch.exp(-2.0 * v / scale)) - 1.0)

    gb = _tanh_chain(gate, beta) * (1.0 / (1.0 + torch.exp(-gate)))
    # linear_beta <= 0 disables the up-branch tanh soft-clamp: u = up
    # passthrough (kernel TPL_LINEAR_DISABLED caliber)
    if linear_beta <= 0:
        ub = up.reshape(rows, epr)
    else:
        ub = _tanh_chain(up, linear_beta)
    # fp32 activation chain; weight scale is applied in fp32 BEFORE the single
    # exit rounding to T (kernel removed all intermediate Cast round-trips)
    act_f32 = gb.reshape(rows, epr) * ub.reshape(rows, epr)
    if weight is not None:
        w = _to_torch(weight).float().reshape(-1)
        act_f32 = act_f32.reshape(rows, epr) * w[:rows].unsqueeze(-1)
    act = act_f32.to(in_dtype)
    actf = act.float()

    # group-wise amax -> bf16 exponent field E (bits[14:7], kernel mask 0x7F80).
    # bf16 path: act is already bf16, exponent extracted in place.
    # fp16 path: kernel casts half -> bf16 with CAST_TRUNC first (ComputeMaxExpOcpVF
    # half branch), i.e. fp16 exponent rebased (bias 15 -> 127, E = e16 + 112) and
    # the mantissa truncated - the exponent is what matters here.
    gc = epr // _GROUP
    amax_g = actf.reshape(rows, gc, _GROUP).abs().amax(dim=-1)
    # NOTE (onboard-verified): a NaN group produces e8m0 = 0 and y = +0 on the
    # device (the whole group is zeroed). An inf amax cannot occur because the
    # activation is bounded (|act| <= beta * linear_beta), so "special" means NaN only.
    if in_dtype == torch.float16:
        bits16 = amax_g.to(torch.float16).view(torch.int16).to(torch.int32)
        e16 = (bits16 & 0x7C00) >> 10
        exp_bits = e16 + 112
    else:
        exp_bits = (
            amax_g.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0x7F80
        ) >> 7
    special = torch.isnan(amax_g)

    e8m0 = torch.clamp(exp_bits - _E4M3_EMAX, min=0, max=255).to(torch.uint8)
    e8m0 = torch.where(special, torch.zeros_like(e8m0), e8m0)

    # kernel halfScale = scaleBias(0x7f00, bf16 of 2^127) - sharedExp((E-8)<<7),
    # i.e. bf16 exponent field (255-E) -> value 2^(128-E)*2^7 = 2^(135-E).
    # Strictly positive shared exponent (E > 8) required, else recip = 0.
    e = exp_bits.to(torch.float32)
    recip = torch.where(
        (exp_bits > _E4M3_EMAX) & ~special,
        torch.exp2(127 + _E4M3_EMAX - e),
        torch.zeros_like(e),
    )  # (rows, gc)

    # NaN groups are zeroed end-to-end on the device (y = +-0, scale = 0)
    special_group = special.unsqueeze(-1)  # (rows, gc, 1)

    # quantize: bf16 path rounds the product back to bf16 (kernel T-domain mul);
    # fp16 path keeps the fp32 product (ComputeDataVF half branch casts to float)
    prod = actf.reshape(rows, gc, _GROUP) * recip.unsqueeze(-1)
    if in_dtype == torch.bfloat16:
        prod = prod.to(torch.bfloat16).float()
    # e4m3fn cast with SATURATION: the kernel quant cast runs in SatMode::SAT
    # (clamps to +-448 on overflow), while torch's fp32->float8_e4m3fn cast maps
    # out-of-range values to NaN. Clamp in the fp32 domain first; NaN inputs
    # survive the clamp and still map to the e4m3fn NaN encoding.
    y = prod.reshape(rows, epr)
    # inf keeps its sign (copysign); NaN positions are always POSITIVE zero on
    # the device (e4m3 0x00) - onboard verified: the NaN-group zeroing does not
    # propagate any input-sign XOR, the quant cast of NaN in SAT mode yields +0
    special_zero = torch.copysign(torch.zeros_like(y), actf)
    special_zero = torch.where(torch.isnan(actf), torch.zeros_like(y), special_zero)
    y = torch.where(
        special_group.expand(-1, -1, _GROUP).reshape(rows, epr), special_zero, y
    )
    y = y.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    # y_scale: gc e8m0 bytes per row, viewed as [gc/2, 2]. The e8m0 byte IS the
    # payload: reinterpret the bits (uint8 -> float8_e8m0fnu), never a numeric
    # cast (e.g. 118 would round to the nearest power of two, corrupting it).
    mx = e8m0.reshape(rows, gc // 2, 2).view(torch.float8_e8m0fnu)

    out_shape = orig_shape[:-1]
    y = y.reshape(*out_shape, epr)
    mx = mx.reshape(*out_shape, gc // 2, 2)
    return y, mx


def customize_inputs(x, weight, groupIndex=None, *unused_attrs, **kwargs):
    """TTK 输入修补钩子（参照 fused_adam 的 customize_inputs）。

    修补规则（随机输入 -> 合法输入）：
    - group_index 修为满额分布：总行数 rows = numel(x) / x.shape[-1]，
      按当前 token 槽位数均分（rows 均分有余则并入最后一个专家），
      保证 sum(tokens) == rows -> 无 padding 行（TTK 输出 buffer 不受
      稀疏契约控制，padding 场景由 bench 0xA5 哨兵对拍覆盖）。
    入参/返回均为 aclnn 头的输入序列（不含输出）；torch 路径原地 copy_，
    numpy 路径原地 [...] 写回。
    """
    xt = _to_torch(x)
    rows = xt.numel() // xt.shape[-1]

    if groupIndex is None:
        return x, weight, groupIndex
    tk = _to_torch(groupIndex)
    n = tk.numel()
    base = rows // n
    vals = [base] * n
    vals[-1] += rows - base * n
    tgt = torch.tensor(vals, dtype=tk.dtype)

    if torch.is_tensor(groupIndex):
        groupIndex.copy_(tgt.to(groupIndex.dtype))
        return x, weight, groupIndex
    arr = np.asarray(groupIndex)
    arr[...] = tgt.numpy().astype(arr.dtype)
    return x, weight, arr


class AclnnSituGluGroupQuantSpec:
    """ACLNN 路径 — (x, group_index) -> (y, y_scale)。"""

    @staticmethod
    def golden(
        x,
        weight=None,
        groupIndex=None,
        beta=1.0,
        linear_beta=0.0,
        activateLeft=False,
        axis=-1,
        quantMode=0,
        dstType=36,
        dstTypeMax=0.0,
        roundMode="rint",
        groupListType=1,
        yOut=None,
        yScaleOut=None,
        **kwargs,
    ):
        if axis != -1:
            raise ValueError(f"axis only supports -1 currently, but got {axis}")
        if quantMode != 0:
            raise ValueError(
                f"quant_mode only supports 0 currently, but got {quantMode}"
            )
        if dstType != 36:
            raise ValueError(f"dst_type only supports 36 currently, but got {dstType}")
        if dstTypeMax < 0:
            raise ValueError(f"dst_type_max must be >= 0, but got {dstTypeMax}")
        if roundMode != "rint":
            raise ValueError(
                f"round_mode only supports rint currently, but got {roundMode}"
            )
        if groupListType != 1:
            raise ValueError(
                "group_list_type=0 (cumsum mode) is reserved and not supported yet, pass 1, but got "
                f"{groupListType}"
            )
        y, mx = _reference(
            x,
            groupIndex,
            float(beta),
            float(linear_beta),
            bool(activateLeft),
            weight,
        )
        return [y, mx]

    # 逐位复刻参考（与原 recipes 算子 22 case 字节对拍验证）：量化输出按位比对，
    # 不走 mix_tolerance 的 Promote 升精度 golden（bf16->fp32 会在 amax 指数
    # 边界引入假差异，weight 逐 token 缩放下被放大）。
    tolerance = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e8m0": {"standard": "binary_equal"},
    }
    customize_inputs = customize_inputs
