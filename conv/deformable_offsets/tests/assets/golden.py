#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU golden and independent torch reference for the DeformableOffsets forward operator.

Contract (``deformable_offsets_def.cpp`` / arch35 kernel ``deformable_offsets.h``):
  * NHWC tensors, offsets channel layout ``[component(0=x, 1=y, 2=mask), group, kh, kw]``;
  * sampled coordinate ``pointH = oh*strideH - padU + kh*dilH + offY`` (W analogous);
  * bilinear interpolation with per-neighbour out-of-bound -> 0 (``__floorf`` + 4 corners);
  * ``y[n, oh*kH+kh, ow*kW+kw, c] = mask * sum(weight_ij * x[n, hi, wj, c])``.
  The ``modulated`` attribute is declared by the OpDef but is NOT consumed by the
  forward kernel (the mask component is always read and multiplied), so the
  reference always applies the mask, exactly like the kernel.
  Low precision (fp16/bf16) is computed in fp32 and cast back to the output dtype,
  mirroring the kernel float accumulation.

Non-finite support contract (FR-04): the arch35 kernel leaves ``floor`` of a
NaN/Inf coordinate undefined (``__floorf`` then a float->int cast has no defined
value).  The golden therefore REJECTS non-finite offsets explicitly instead of
silently producing a fabricated value or skipping the comparison.
"""

import numpy as np
import torch


__input__ = {"kernel": {"deformable_offsets": "deformable_offsets_input"}}
__golden__ = {"kernel": {"deformable_offsets": "deformable_offsets_golden"}}
__spec__ = {"deformable_offsets": "DeformableOffsetsKernelSpec"}


def _is_bf16(arr):
    return arr.dtype.name == "bfloat16"


def _to_fp32(arr):
    """Convert an input numpy array (fp16/bf16/fp32) to fp32 for computation."""
    if _is_bf16(arr):
        import ml_dtypes  # noqa: F401  (registers the bfloat16 numpy dtype)

        return arr.astype(np.float32)
    return arr.astype(np.float32)


def _cast_back(arr_fp32, dst_dtype):
    """Cast an fp32 result back to the requested output dtype."""
    if dst_dtype is None:
        return arr_fp32
    if isinstance(dst_dtype, str):
        name = dst_dtype
    else:
        name = np.dtype(dst_dtype).name
    if name == "bfloat16":
        import ml_dtypes

        return arr_fp32.astype(ml_dtypes.bfloat16)
    return arr_fp32.astype(np.dtype(name))


def _hw_components(seq, data_format):
    """Extract the (H, W) entries from a 4-length NHWC/NCHW attribute list."""
    seq = list(seq)
    h_idx = data_format.index("H")
    w_idx = data_format.index("W")
    return seq[h_idx], seq[w_idx]


def _resolve_output_dtype(default_dtype, **kwargs):
    out_dtypes = kwargs.get("output_dtypes")
    if out_dtypes:
        return out_dtypes[0]
    return default_dtype


def deformable_offsets_golden(
    x,
    offsets,
    strides,
    pads,
    ksize,
    dilations=(1, 1, 1, 1),
    data_format="NHWC",
    deformable_groups=1,
    modulated=True,
    **kwargs,
):
    """Kernel golden for ``deformable_offsets``.

    Parameter names/order follow ``deformable_offsets_def.cpp`` (inputs then attrs).
    Inputs are ``numpy.ndarray``. Returns ``[y]``.
    """
    out_dtype = _resolve_output_dtype(x.dtype, **kwargs)

    x_f = _to_fp32(x)
    off_f = _to_fp32(offsets)

    # FR-04: the arch35 kernel has no defined behaviour for NaN/Inf offsets
    # (__floorf + float->int cast is undefined). Reject instead of fabricating.
    if not np.isfinite(off_f).all():
        raise ValueError(
            "deformable_offsets golden does not support non-finite (NaN/Inf) "
            "offsets: the arch35 kernel leaves such coordinates undefined, so "
            "the reference rejects them rather than producing a fabricated value."
        )

    n, in_h, in_w, in_c = x_f.shape
    _, out_h, out_w, off_c = off_f.shape

    k_h, k_w = int(ksize[0]), int(ksize[1])
    stride_h, stride_w = _hw_components(strides, data_format)
    dil_h, dil_w = _hw_components(dilations, data_format)
    pad_u, pad_d, pad_l, pad_r = (int(p) for p in pads)
    stride_h, stride_w = int(stride_h), int(stride_w)
    dil_h, dil_w = int(dil_h), int(dil_w)
    groups = int(deformable_groups)

    # Shape self-consistency (matches infershape contract).
    exp_out_h = (in_h + pad_u + pad_d - ((k_h - 1) * dil_h + 1)) // stride_h + 1
    exp_out_w = (in_w + pad_l + pad_r - ((k_w - 1) * dil_w + 1)) // stride_w + 1
    assert (exp_out_h, exp_out_w) == (out_h, out_w), (
        f"offsets H/W {(out_h, out_w)} != conv out {(exp_out_h, exp_out_w)}"
    )
    assert off_c == 3 * groups * k_h * k_w, (
        f"offsets channel {off_c} != 3*groups*kH*kW={3 * groups * k_h * k_w}"
    )
    assert in_c % groups == 0, f"in_c {in_c} not divisible by groups {groups}"
    cpg = in_c // groups  # channels per group

    comp_stride = groups * k_h * k_w  # stride between (x, y, mask) components
    group_stride = k_h * k_w

    y = np.zeros((n, out_h * k_h, out_w * k_w, in_c), dtype=np.float32)

    for bn in range(n):
        for oh in range(out_h):
            for ow in range(out_w):
                for kh in range(k_h):
                    for kw in range(k_w):
                        base = kh * k_w + kw
                        for g in range(groups):
                            ch = g * group_stride + base
                            off_x = off_f[bn, oh, ow, 0 * comp_stride + ch]
                            off_y = off_f[bn, oh, ow, 1 * comp_stride + ch]
                            mask = off_f[bn, oh, ow, 2 * comp_stride + ch]

                            point_h = oh * stride_h - pad_u + kh * dil_h + off_y
                            point_w = ow * stride_w - pad_l + kw * dil_w + off_x

                            h0 = int(np.floor(point_h))
                            w0 = int(np.floor(point_w))
                            dh = point_h - h0
                            dw = point_w - w0

                            gc = slice(g * cpg, (g + 1) * cpg)
                            acc = np.zeros(cpg, dtype=np.float32)
                            # four neighbours with per-corner boundary -> 0
                            for hh, wgt_h in ((h0, 1.0 - dh), (h0 + 1, dh)):
                                if hh < 0 or hh >= in_h:
                                    continue
                                for ww, wgt_w in ((w0, 1.0 - dw), (w0 + 1, dw)):
                                    if ww < 0 or ww >= in_w:
                                        continue
                                    acc += (wgt_h * wgt_w) * x_f[bn, hh, ww, gc]

                            out_row = oh * k_h + kh
                            out_col = ow * k_w + kw
                            y[bn, out_row, out_col, gc] = mask * acc

    return [_cast_back(y, out_dtype)]


def deformable_offsets_input(
    x,
    offsets,
    strides,
    pads,
    ksize,
    dilations=(1, 1, 1, 1),
    data_format="NHWC",
    deformable_groups=1,
    modulated=True,
    **kwargs,
):
    """Custom input generator for special DeformableOffsets cases.

    Keyed on ``testcase_name``:
      * ``*zero_offset*`` -> set x/y offset components to 0 and mask to 1
        (degenerates to a regular gather at integer positions).
    Otherwise inputs are returned unchanged.
    """
    name = kwargs.get("testcase_name", "") or ""
    if "zero_offset" not in name:
        return [x, offsets]

    k_h, k_w = int(ksize[0]), int(ksize[1])
    groups = int(deformable_groups)
    comp_stride = groups * k_h * k_w

    new_off = np.array(offsets, copy=True)
    # component 0 (x offset) and 1 (y offset) -> 0
    new_off[..., 0 * comp_stride : 1 * comp_stride] = 0
    new_off[..., 1 * comp_stride : 2 * comp_stride] = 0
    # component 2 (mask) -> 1
    one = np.ones(1, dtype=new_off.dtype)[0]
    new_off[..., 2 * comp_stride : 3 * comp_stride] = one
    return [x, new_off]


class DeformableOffsetsTorchCompetitor:
    """Independent torch reference for the Kernel/GEIR ``deformable_offsets`` entry.

    Receives ``torch.Tensor`` inputs (TTK converts numpy -> torch for the kernel
    path), computes the bilinear sampling with pure torch tensor ops on the
    configured device (CPU/GPU), and returns ``[y]``.  It never calls the NPU DUT
    nor any deformable-convolution entry: the offsets sub-operator is recomposed
    from tensor primitives only, so it cross-checks the numpy golden instead of
    reproducing it.

    The math is bit-for-bit equivalent to the kernel: ``torch.floor`` + per-corner
    out-of-bound zeroing with fp32 accumulation; the mask component is always
    applied (the forward kernel ignores ``modulated``).
    """

    def __init__(
        self,
        strides,
        pads,
        ksize,
        dilations=(1, 1, 1, 1),
        data_format="NHWC",
        deformable_groups=1,
        modulated=True,
        **kwargs,
    ):
        self.stride_h, self.stride_w = _hw_components(strides, data_format)
        self.dil_h, self.dil_w = _hw_components(dilations, data_format)
        self.pad_u, self.pad_l = int(pads[0]), int(pads[2])
        self.k_h, self.k_w = int(ksize[0]), int(ksize[1])
        self.groups = int(deformable_groups)

    def __call__(self, x, offsets, **kwargs):
        x = x.to(torch.float32)
        offsets = offsets.to(torch.float32)
        n, in_h, in_w, in_c = x.shape
        _, out_h, out_w, _ = offsets.shape

        k_h, k_w = self.k_h, self.k_w
        cpg = in_c // self.groups
        comp_stride = self.groups * k_h * k_w
        group_stride = k_h * k_w

        y = torch.zeros((n, out_h * k_h, out_w * k_w, in_c), dtype=torch.float32)

        oh = torch.arange(out_h, dtype=torch.float32).view(1, out_h, 1, 1, 1)
        ow = torch.arange(out_w, dtype=torch.float32).view(1, 1, out_w, 1, 1)
        kh = torch.arange(k_h, dtype=torch.float32).view(1, 1, 1, k_h, 1)
        kw = torch.arange(k_w, dtype=torch.float32).view(1, 1, 1, 1, k_w)
        bn = torch.arange(n, dtype=torch.int64).view(n, 1, 1, 1, 1)

        for g in range(self.groups):
            bx = 0 * comp_stride + g * group_stride
            by = 1 * comp_stride + g * group_stride
            bm = 2 * comp_stride + g * group_stride
            off_x = offsets[:, :, :, bx : bx + group_stride].reshape(
                n, out_h, out_w, k_h, k_w
            )
            off_y = offsets[:, :, :, by : by + group_stride].reshape(
                n, out_h, out_w, k_h, k_w
            )
            mask = offsets[:, :, :, bm : bm + group_stride].reshape(
                n, out_h, out_w, k_h, k_w
            )

            point_h = oh * self.stride_h - self.pad_u + kh * self.dil_h + off_y
            point_w = ow * self.stride_w - self.pad_l + kw * self.dil_w + off_x

            h0 = torch.floor(point_h).to(torch.int64)
            w0 = torch.floor(point_w).to(torch.int64)
            dh = (point_h - h0.to(torch.float32)).unsqueeze(-1)
            dw = (point_w - w0.to(torch.float32)).unsqueeze(-1)

            xg = x[:, :, :, g * cpg : (g + 1) * cpg]

            acc = None
            for dhh, wh in ((0, 1.0 - dh), (1, dh)):
                hh = h0 + dhh
                for dww, ww_ in ((0, 1.0 - dw), (1, dw)):
                    ww = w0 + dww
                    valid = (hh >= 0) & (hh < in_h) & (ww >= 0) & (ww < in_w)
                    hhc = hh.clamp(0, in_h - 1)
                    wwc = ww.clamp(0, in_w - 1)
                    v = xg[bn, hhc, wwc, :]
                    v = torch.where(valid.unsqueeze(-1), v, torch.zeros_like(v))
                    term = (wh * ww_) * v
                    acc = term if acc is None else acc + term

            acc = acc * mask.unsqueeze(-1)

            out_row = (oh * k_h + kh).to(torch.int64)
            out_col = (ow * k_w + kw).to(torch.int64)
            y[bn, out_row, out_col, g * cpg : (g + 1) * cpg] = acc

        return [y]


class DeformableOffsetsKernelSpec:
    """Kernel / GEIR spec — numpy golden, torch third_party baseline."""

    golden = staticmethod(deformable_offsets_golden)
    third_party = {"torch": DeformableOffsetsTorchCompetitor}
    customize_inputs = staticmethod(deformable_offsets_input)

    tolerance = {
        "float32": {"standard": "stat_rel_err"},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }
