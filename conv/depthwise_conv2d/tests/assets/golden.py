#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK golden plugin for DepthwiseConv2D (kernel/geir flow).

golden 数学：深度卷积 = groups=C_in 的分组卷积，参考实现用 torch.nn.functional.conv2d
在 CPU 上计算，fp16/bf16 输入先升 fp32 计算再转回，保证 golden 精度。
"""

__spec__ = {
    "depthwise_conv2d": "DepthwiseConv2DTestSpec",
    "DepthwiseConv2D": "DepthwiseConv2DTestSpec",
}

# GEIR（GE 图模式）通路注册：GE IR DepthwiseConv2D 与 kernel 模式同一套输入/属性，
# 数值合同一致，计算核共用下面的 TestSpec.golden（见文件末 GEIR 段说明）。
__golden__ = {
    "geir": {
        "depthwise_conv2d": "depthwise_conv2d_geir_golden",
        "DepthwiseConv2D": "depthwise_conv2d_geir_golden",
    }
}

import numpy as np
import torch
import torch.nn.functional as F


HF32_SHIFT = 13


def simulate_hf32_precision(data):
    """HF32 精度模拟：fp32 尾数 RNE 到 10 bit（低 13 bit 舍入，指数保持 8 bit）。

    来源：fp32 depthwise 在图上会被改写成 Conv2D(groups=C) → Conv2DV2，
    conv_fusion_utils_pass 里 enable_hf32 = (fmap 为 FLOAT) 且
    _op_impl_mode_enum ∈ {0x1, 0x2, 0x40}（默认 1），并带 fixed_shift_value = 13；
    Conv2DV2 的 HF32 通路据此把输入尾数压到 10 bit（等价于 fp16 的尾数宽度，
    但保留 fp32 指数范围），因此 fp32 真值必须做同样的截断才能对上设备。
    """
    arr = np.ascontiguousarray(data)
    # Promote 模式下 TTK 会把 fp32 输入抬成 float64，先落回 fp32 再做 HF32 截断；
    # fp16/bf16（尾数 <= 10 bit）本身已是 HF32 网格上的点，截断是幂等 no-op。
    if arr.dtype == np.float64:
        arr = arr.astype(np.float32)
    if arr.dtype != np.float32:
        return data
    bits = arr.view(np.uint32)
    shift = HF32_SHIFT
    mask = np.uint32((1 << shift) - 1)
    half = np.uint32(1 << (shift - 1))
    low = bits & mask
    base = bits & np.uint32(~mask & 0xFFFFFFFF)
    lsb = (bits >> np.uint32(shift)) & np.uint32(1)
    round_up = (low > half) | ((low == half) & (lsb == np.uint32(1)))
    rounded = base + round_up.astype(np.uint32) * np.uint32(1 << shift)
    return rounded.view(np.float32)


class DepthwiseConv2DTestSpec:
    @staticmethod
    def golden(x, w, *args, **kwargs):
        strides = list(kwargs.get("strides", [1, 1, 1, 1]))
        pads = list(kwargs.get("pads", [0, 0, 0, 0]))
        dilations = list(kwargs.get("dilations", [1, 1, 1, 1]))
        data_format = kwargs.get("data_format", "NCHW")
        padding_mode = str(kwargs.get("padding", "") or "").upper()
        bias = args[0] if args and args[0] is not None else None

        # 量化输入输出 INT32；fp16/bf16 升 fp32 比对（容差覆盖低精度舍入）；其余与输入一致
        if x.dtype in (np.int8, np.int16):
            out_dtype = np.int32
        elif x.dtype in (np.float16,) or str(x.dtype) == "bfloat16":
            out_dtype = np.float32
        else:
            out_dtype = x.dtype

        # 空/退化输入防线：TTK 版本差异可能以非 4D 形态传空 filter（隔离环境实测崩溃），
        # 统一返回空数组（0 元素），与空输出图（0 字节）按 size=0 对齐
        if (
            x is None
            or w is None
            or x.ndim < 2
            or w.ndim < 2
            or x.size == 0
            or w.size == 0
        ):
            return [np.zeros((0,), dtype=out_dtype)]
        # bf16（ml_dtypes）不能进 torch.from_numpy，先升 float32；fp16/fp32 语义不变
        # fp32 在设备侧走 HF32（融合后 Conv2DV2 的 enable_hf32=true、
        # fixed_shift_value=13），输入尾数先 RNE 到 10 bit 才能与设备对齐；
        # bf16/fp16 输入不受影响。
        # fp32 输入在图上固定走 HF32：融合链里
        # enable_hf32 = (fmap 为 FLOAT) 且 _op_impl_mode_enum ∈ {0x1,0x2,0x40}（默认 1），
        # 并不读 CSV 的 enable_hf32 属性；Promote 模式下输入还可能被抬成 float64。
        # fp16/bf16 输入截断后不变，因此这里对所有浮点输入统一做 HF32 截断即可。
        x = simulate_hf32_precision(x)
        w = simulate_hf32_precision(w)
        # 注意：bias 不参与 HF32 截断——设备侧 bias 由 fixpipe 在 fp32 上相加
        # （实测只对 x/filter 做 HF32 才能与设备逐 bit 对齐）
        bt = bias
        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        bt = (
            torch.from_numpy(np.ascontiguousarray(bt, dtype=np.float32))
            if bt is not None
            else None
        )

        if data_format == "NHWC":
            # x: [N,H,W,C] -> [N,C,H,W]
            xt = xt.permute(0, 3, 1, 2)
            # filter HWCN [kh,kw,C,M] -> [C*M,1,kh,kw]（组主序）
            kh, kw, _, _ = wt.shape
            wt = wt.permute(2, 3, 0, 1).reshape(-1, 1, kh, kw)
            sh, sw = strides[1], strides[2]
            dh, dw = dilations[1], dilations[2]
        else:
            # filter NCHW [C*M,1,kh,kw] 直接可用
            sh, sw = strides[2], strides[3]
            dh, dw = dilations[2], dilations[3]
        groups = xt.shape[1]
        in_h, in_w = int(xt.shape[2]), int(xt.shape[3])
        kh, kw = int(wt.shape[2]), int(wt.shape[3])

        # padding attr 覆盖 pads（与 infershape 三层取值一致：_padding > "padding" > pads）
        if padding_mode == "SAME":
            pt, pb, pl, pr = DepthwiseConv2DTestSpec._same_pads(
                in_h, in_w, kh, kw, sh, sw, dh, dw
            )
        elif padding_mode == "VALID":
            pt, pb, pl, pr = 0, 0, 0, 0
        else:
            pt, pb, pl, pr = pads[0], pads[1], pads[2], pads[3]

        if pt != pb or pl != pr:
            xt = F.pad(xt, (int(pl), int(pr), int(pt), int(pb)))
            pad2 = (0, 0)
        else:
            pad2 = (int(pt), int(pl))

        # 零张量/零输出通道守卫：depthwise outC=filterN*filterC，为 0 时直接给零数组
        if data_format == "NHWC":
            out_c = int(w.shape[2]) * int(w.shape[3])
        else:
            out_c = int(w.shape[0]) * int(w.shape[1])
        if out_c == 0 or in_h == 0 or in_w == 0:
            oh = max((in_h + pt + pb - dh * (kh - 1) - 1) // sh + 1, 0)
            ow = max((in_w + pl + pr - dw * (kw - 1) - 1) // sw + 1, 0)
            if data_format == "NHWC":
                shape = (xt.shape[0], oh, ow, out_c)
            else:
                shape = (xt.shape[0], out_c, oh, ow)
            return [np.zeros(shape).astype(out_dtype)]

        yt = F.conv2d(
            xt,
            wt,
            bt,
            stride=(int(sh), int(sw)),
            padding=pad2,
            dilation=(int(dh), int(dw)),
            groups=int(groups),
        )
        if data_format == "NHWC":
            yt = yt.permute(0, 2, 3, 1)
        return [yt.numpy().astype(out_dtype)]

    @staticmethod
    def _same_pads(in_h, in_w, kh, kw, sh, sw, dh, dw):
        def one(i, k, s, d):
            eff = (k - 1) * d + 1
            out = -(-i // s)
            total = max((out - 1) * s + eff - i, 0)
            before = total // 2
            return before, total - before

        pt, pb = one(in_h, kh, sh, dh)
        pl, pr = one(in_w, kw, sw, dw)
        return pt, pb, pl, pr


# ---------------------------------------------------------------------------
# GEIR 通路（GE 图模式）
# ---------------------------------------------------------------------------
# GE IR 为 DepthwiseConv2D（op_graph/depthwise_conv2d_proto.h），属性面与 kernel
# 模式完全同构（strides/pads REQUIRED、dilations、data_format、offset_x），数值
# 合同一致（y = depthwise_conv(x, filter) + bias），故 GEIR 通路复用上面的计算核，
# 不新增第二份数值实现（避免两份实现漂移）。
#
# 与 kernel 模式唯一的差异是默认值：GE IR / def.cpp 的 data_format 默认 NHWC
# （ATTR(data_format, String, "NHWC")），而计算核的历史默认是 NCHW，因此这里在
# 入口补齐 GE 默认值，再交给计算核。GEIR CSV 仍建议显式声明 data_format
# （tests/st/arch35/ttk_geir_depthwise_conv2d.csv 即显式声明 NCHW）。
GEIR_DEPTHWISE_DEFAULT_DATA_FORMAT = "NHWC"


def depthwise_conv2d_geir_golden(x, w, *args, **kwargs):
    """GEIR（GE 图模式）入口：补 GE 默认属性后委托 kernel 通路同一计算核。"""
    if not kwargs.get("data_format"):
        kwargs["data_format"] = GEIR_DEPTHWISE_DEFAULT_DATA_FORMAT
    return DepthwiseConv2DTestSpec.golden(x, w, *args, **kwargs)
