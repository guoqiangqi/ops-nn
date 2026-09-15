#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Golden data generation function for MaxPool3DGrad (no argmax, recomputes argmax
internally) —— P039 修复版（与 max_pool3d_grad_input.py 成对替换）。

根因与修复见 max_pool3d_grad_input.py 文件头。本文件要点：
  1. 前向 indices 与反向都改在"手动非对称 pad 后"的域上做（padding=0），
     与 TF-SAME 的窗口集合完全一致（原实现对奇数 SAME pad 少算最后一个窗）。
  2. 反向输出是 padded 形状，最后裁掉 pad 区域得到原始输入形状的 golden。
"""
import numpy as np
from copy import deepcopy
import torch
import torch.nn.functional as F

from .registry import register_golden


def _pool_pads_tf(d, h, w, kd, kh, kw, sd, sh, sw, padding, pads):
    """TF 语义非对称 pad，返回 (前d,后d, 前h,后h, 前w,后w)。"""
    if padding == "SAME":
        od = (d + sd - 1) // sd
        oh = (h + sh - 1) // sh
        ow = (w + sw - 1) // sw
        pd = max((od - 1) * sd + kd - d, 0)
        ph = max((oh - 1) * sh + kh - h, 0)
        pw = max((ow - 1) * sw + kw - w, 0)
        return (pd // 2, pd - pd // 2, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2)
    if padding == "VALID":
        return (0, 0, 0, 0, 0, 0)
    if pads and len(pads) == 6:
        return (pads[0], pads[1], pads[2], pads[3], pads[4], pads[5])
    return (0, 0, 0, 0, 0, 0)


@register_golden(["max_pool3d_grad"])
def max_pool3d_grad(context):
    input_x = deepcopy(context.input_arrays[0])
    input_dtype = input_x.dtype
    attr_ksize = context.other_compilation_params.get("ksize", [])
    attr_strides = context.other_compilation_params.get("strides", [])
    attr_padding = context.other_compilation_params.get("padding", "SAME")
    attr_pads = context.other_compilation_params.get("pads", [])
    attr_data_format = context.other_compilation_params.get("data_format", "NDHWC")
    kd, kh, kw = attr_ksize[1], attr_ksize[2], attr_ksize[3]
    sd, sh, sw = attr_strides[1], attr_strides[2], attr_strides[3]
    # 统一用 fp32 做 golden（torch max_pool3d 不支持 fp16）
    x_np = input_x.astype(np.float32)
    grads_np = deepcopy(context.input_arrays[2]).astype(np.float32)
    if attr_data_format == "NDHWC":
        x_ncdhw = x_np.transpose(0, 4, 1, 2, 3)
        grads_ncdhw = grads_np.transpose(0, 4, 1, 2, 3)
    else:
        x_ncdhw = x_np
        grads_ncdhw = grads_np

    dd, hh, ww = x_ncdhw.shape[2], x_ncdhw.shape[3], x_ncdhw.shape[4]
    pdf, pdb, phf, phb, pwf, pwb = _pool_pads_tf(dd, hh, ww, kd, kh, kw, sd, sh, sw,
                                                 attr_padding, attr_pads)
    input_t = torch.from_numpy(x_ncdhw.copy())
    grads_t = torch.from_numpy(grads_ncdhw.copy())
    if (pdf, pdb, phf, phb, pwf, pwb) != (0, 0, 0, 0, 0, 0):
        # P039 修复：手动非对称 pad，池化/反传都在 padded 域（padding=0）
        input_t = F.pad(input_t, (pwf, pwb, phf, phb, pdf, pdb), value=float("-inf"))
    with torch.no_grad():
        _, indices = F.max_pool3d_with_indices(
            input_t, kernel_size=(kd, kh, kw), stride=(sd, sh, sw),
            padding=0, dilation=1, ceil_mode=False,
        )
        grad_x_pad = torch.ops.aten.max_pool3d_with_indices_backward(
            grads_t, input_t,
            kernel_size=(kd, kh, kw), stride=(sd, sh, sw),
            padding=0, dilation=1, ceil_mode=False, indices=indices,
        )
    # 裁掉 pad 区域：反向输出是 padded 形状 → 原始输入形状
    # （注意 [..., d, h, w, :] 会切到 C 维 —— 省略号后只能跟 3 个切片项）
    if (pdf, pdb, phf, phb, pwf, pwb) != (0, 0, 0, 0, 0, 0):
        grad_x_pad = grad_x_pad[..., pdf:pdf + dd, phf:phf + hh, pwf:pwf + ww]
    result = grad_x_pad.numpy().astype(input_dtype)
    if attr_data_format == "NDHWC":
        result = result.transpose(0, 2, 3, 4, 1)
    return result
