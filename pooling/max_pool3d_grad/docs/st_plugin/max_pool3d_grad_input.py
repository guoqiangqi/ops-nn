#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
MaxPool3DGrad ST 输入生成器 —— P039 修复版（与 max_pool3d_grad_golden.py 成对替换）。

根因（P039 调查结案）：原实现用 torch 的 padding=pad//2（对称 pad）仿真 TF-SAME，
但 TF-SAME 是非对称（前 pad//2 / 后 pad-pad//2）。pad 为奇数时（如 R1: pad_w=53、
R3: pad_w=65）torch 输出比 TF-SAME 少一个窗 → 本生成器产出的 orig_y/grads 比用例
声明形状少最后一行 → 框架按声明形状分配设备 buffer、按实际数组长度 H2D → 末行
76B 为陈旧 GM garbage → 大 kernel 与 SIMT 都把 garbage 散射进输出（R7 已证与
kernel 实现无关）。

修复：手动非对称 F.pad(-inf) + max_pool3d(padding=0)，输出尺寸恒等于 TF-SAME 的
ceil(dim/s)，与用例声明一致。CALCULATED 同理改为取全 6 个 pads（原代码只取了
前面 3 个且当对称用，非对称 CALCULATED 同样出错）。
"""
import numpy as np
from copy import deepcopy
import torch
import torch.nn.functional as F

from .registry import register_input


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
    # CALCULATED: pads = [d前,d后,h前,h后,w前,w后]
    if pads and len(pads) == 6:
        return (pads[0], pads[1], pads[2], pads[3], pads[4], pads[5])
    return (0, 0, 0, 0, 0, 0)


@register_input(["max_pool3d_grad"])
def _max_pool3d_grad_input(context):
    input_x = deepcopy(context.input_arrays[0])
    input_dtype = context.dyn_input_dtypes[0]
    input_shape = input_x.shape
    attr_ksize = context.other_compilation_params.get("ksize", [])
    attr_strides = context.other_compilation_params.get("strides", [])
    attr_padding = context.other_compilation_params.get("padding", "SAME")
    attr_pads = context.other_compilation_params.get("pads", [])
    attr_data_format = context.other_compilation_params.get("data_format", "NDHWC")
    kd, kh, kw = attr_ksize[1], attr_ksize[2], attr_ksize[3]
    sd, sh, sw = attr_strides[1], attr_strides[2], attr_strides[3]
    n, d, h, w, c = input_shape
    need_cast = hasattr(input_dtype, "name") and input_dtype.name in ("float16", "bfloat16")
    # 转 NCDHW，torch 只支持 fp32/bf16 做 max_pool3d，统一用 fp32
    x_np = input_x.astype(np.float32)
    if attr_data_format == "NDHWC":
        x_ncdhw = x_np.transpose(0, 4, 1, 2, 3)
    else:
        x_ncdhw = x_np

    dd, hh, ww = x_ncdhw.shape[2], x_ncdhw.shape[3], x_ncdhw.shape[4]
    pdf, pdb, phf, phb, pwf, pwb = _pool_pads_tf(dd, hh, ww, kd, kh, kw, sd, sh, sw,
                                                 attr_padding, attr_pads)
    x_t = torch.from_numpy(x_ncdhw.copy())
    if (pdf, pdb, phf, phb, pwf, pwb) != (0, 0, 0, 0, 0, 0):
        # P039 修复：手动非对称 pad（-inf 保证 pad 元素不可能成为窗口最大值），
        # 池化用 padding=0 —— 输出尺寸恒等于 TF-SAME ceil(dim/s)，与声明形状一致
        x_t = F.pad(x_t, (pwf, pwb, phf, phb, pdf, pdb), value=float("-inf"))
    with torch.no_grad():
        out_y, _ = F.max_pool3d_with_indices(
            x_t, kernel_size=(kd, kh, kw), stride=(sd, sh, sw),
            padding=0, dilation=1, ceil_mode=False,
        )
    od, oh, ow = out_y.shape[2], out_y.shape[3], out_y.shape[4]
    out_y_np = out_y.numpy()
    if need_cast:
        out_y_np = out_y_np.astype(input_dtype)
    if attr_data_format == "NDHWC":
        out_y_np = out_y_np.transpose(0, 2, 3, 4, 1)
    orig_y = np.zeros((n, od, oh, ow, c), dtype=input_dtype)
    orig_y[...] = out_y_np
    grads = np.zeros_like(orig_y)
    grads[...] = out_y_np
    return (input_x, orig_y, grads), (input_x, orig_y, grads)
