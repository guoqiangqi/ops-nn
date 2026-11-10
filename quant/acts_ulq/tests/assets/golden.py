#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""ActsULQ Golden：raw(kernel/geir)。

ActsULQ 前向（ULQ 激活线性量化，QAT fake quantization）：
    step           = 2**num_bits - 1
    eps            = 1.192092896e-07
    ori_clip_min   = fixed_min ? 0 : min(clamp_min, 0)
    ori_clip_max   = max(clamp_max, step * eps)
    scale          = (ori_clip_max - ori_clip_min) / step
    offset         = round(ori_clip_min / scale)
    clip_min       = scale * offset
    clip_max       = scale * (offset + step)
    clamped_x      = min(max(x, clip_min), clip_max)
    clamp_min_mask = (x >= clip_min)                     # 1.0 / 0.0
    clamp_max_mask = (x <= clip_max)                     # 1.0 / 0.0
    raw_x          = clamped_x / scale
    round_x        = round(raw_x)                        # half-to-even
    clamped_loss   = (round_x - raw_x) / step
    loss_m         = (offset - ori_clip_min / scale) / step
    x_clamped_loss = where(mask_min, clamped_loss, loss_m)
                     → where(mask_max, x_clamped_loss, loss_m)
    y              = round_x * scale

CANN 专有 QAT 算子，无单一 torch API 对应，third_party 用 torch 原生
小算子链式拼接作独立参考实现；kernel/geir 的 golden 为 numpy 独立实现，
两者构成交叉验证的两个独立实现。

clamp_min/clamp_max 是 numel==1 的标量张量（合法形态含 rank-0 ()、(1,)、
(1,1) 等），以标量值参与逐元素计算：4 个输出 shape 恒等于 x.shape
（rank-0 输入不被广播升维），y/x_clamped_loss 的 dtype 恒等于 x.dtype，
clamp_min_mask/clamp_max_mask 的 dtype 为 x.dtype 或 bool（用例声明，
bool 载体值 1/0 与 fp 1.0/0.0 逐元素语义等价），x 支持空 Tensor。

精度契约：fp16 输入升 fp32 中间计算、结果单次舍入（half-to-even）舍回
fp16，对齐设备 kernel 的 fp32 计算路径；fp32/fp64 输入按收到精度直算，
输出 dtype 与收到的输入 dtype 一致。
"""

import numpy as np

__spec__ = {
    "acts_ulq": "ActsULQKernelSpec",
    "ActsULQ": "ActsULQGeirSpec",
}

# 精度标准：量化计算类浮点走三方交叉比对（cross_check），比对阈值由 TTK 按
# level 预设档位执行；逐 dtype 数值容差（rtol/atol/metric）真值以 spec.yaml
# 的 numerical_tolerance 为准，不在此重复携带。
_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
}


def _acts_ulq_numpy(
    x, clamp_min, clamp_max, fixed_min=False, num_bits=8, out_dtypes=None
):
    """numpy 参考实现（kernel/geir golden 的计算核）。

    对齐设备 kernel 的 fp32 计算链：scale/loss 族走倒数乘
    （(a-b)*(1/step)）、raw_m/raw_x 走除法、round 一律 half-to-even；
    fp16 输入升 fp32 计算后单次舍回 fp16，fp32/fp64 输入按收到精度直算。
    clamp 标量归一为标量值参与计算，输出 shape 恒等于 x.shape。
    掩码输出（索引 1/2）可按用例声明的 output_dtypes 以 bool 载体产出
    （值 1/0，与 fp 1.0/0.0 逐元素语义等价）；其余输出及未声明时恒为 x dtype。
    """
    x_arr = np.asarray(x)
    out_dtype = x_arr.dtype
    if out_dtype == np.float16:
        calc = np.float32
        x_arr = x_arr.astype(np.float32)
    else:
        calc = out_dtype.type

    cmin = float(np.asarray(clamp_min).ravel()[0])
    cmax = float(np.asarray(clamp_max).ravel()[0])

    step = calc(2 ** int(num_bits) - 1)
    eps = calc(1.192092896e-07)
    inv_step = calc(1.0) / step

    if fixed_min:
        ori_clip_min = calc(0.0)
    else:
        ori_clip_min = np.minimum(calc(cmin), calc(0.0))
    ori_clip_max = np.maximum(calc(cmax), step * eps)

    # S3/S12b 走双精度中间值：参考实现的标量链经 python 浮点（双精度）商后落计算精度
    # 参与张量运算（scale 落 fl32 后消费，raw_m 为商的单次舍入）。纯 fp32 的
    # span×fl32(1/step) 双舍入与 fp32 直除在精确 tie 域（±0.5/±1 对称 clamp 的
    # -127.5）偏离正确舍入商，翻转 round 方向（栅格整体偏一档）。
    scale_f64 = (float(ori_clip_max) - float(ori_clip_min)) / float(step)
    scale = calc(scale_f64)
    raw_m = calc(float(ori_clip_min) / scale_f64)
    offset = np.rint(raw_m)

    clip_min = scale * offset
    clip_max = scale * (offset + step)

    clamped_x = np.clip(x_arr, clip_min, clip_max)

    clamp_min_mask = (x_arr >= clip_min).astype(calc)
    clamp_max_mask = (x_arr <= clip_max).astype(calc)

    raw_x = clamped_x / scale
    round_x = np.rint(raw_x)

    clamped_loss = (round_x - raw_x) * inv_step
    loss_m = (offset - raw_m) * inv_step

    x_clamped_loss = np.where(clamp_min_mask > calc(0.5), clamped_loss, loss_m)
    x_clamped_loss = np.where(clamp_max_mask > calc(0.5), x_clamped_loss, loss_m)

    y = round_x * scale

    results = [y, clamp_min_mask, clamp_max_mask, x_clamped_loss]
    final = []
    for i, r in enumerate(results):
        mask_bool = (
            i in (1, 2)
            and out_dtypes is not None
            and len(out_dtypes) == len(results)
            and str(out_dtypes[i]).lower() == "bool"
        )
        final.append(r.astype(np.bool_) if mask_bool else r.astype(out_dtype))
    return final


def _compute(x, clamp_min, clamp_max, fixed_min=False, num_bits=8):
    """torch 小算子拼接实现；入参支持 numpy.ndarray / torch.Tensor。

    numpy 入参返回 numpy list（kernel/geir），torch 入参返回 torch list
    （aclnn/e2e）。fp16 输入升 fp32 计算，输出转回原 dtype。
    """
    import torch

    numpy_in = not isinstance(x, torch.Tensor)
    if numpy_in:
        out_np_dtype = np.asarray(x).dtype
        t_x = torch.from_numpy(np.asarray(x))
        t_min = torch.from_numpy(np.asarray(clamp_min))
        t_max = torch.from_numpy(np.asarray(clamp_max))
    else:
        t_x, t_min, t_max = x, clamp_min, clamp_max

    # clamp 是 numel==1 标量张量：取标量值参与逐元素计算，
    # rank-0 的 x 不被广播升维（输出 shape 恒等于 x.shape）
    t_min = t_min.reshape(-1)[0]
    t_max = t_max.reshape(-1)[0]

    orig_dtype = t_x.dtype
    calc_dtype = torch.float32 if orig_dtype == torch.float16 else orig_dtype
    t_x = t_x.to(calc_dtype)
    t_min = t_min.to(calc_dtype)
    t_max = t_max.to(calc_dtype)

    step = torch.tensor(float(2 ** int(num_bits) - 1), dtype=calc_dtype)
    eps = torch.tensor(1.192092896e-07, dtype=calc_dtype)
    inv_step = torch.tensor(1.0, dtype=calc_dtype) / step
    zero = torch.tensor(0.0, dtype=calc_dtype)

    if fixed_min:
        ori_clip_min = torch.zeros_like(t_min)
    else:
        ori_clip_min = torch.minimum(t_min, zero)

    ori_clip_max = torch.maximum(t_max, step * eps)

    # third_party（竞品参照）保持与被测同 dtype 的张量计算链（fp32 张量域倒数乘、
    # 张量除法）——cross_check 的比值判定以竞品误差为基线，同口径实现构成
    # 「NPU 是否独差」的陪跑基准；高精度口径由 numpy 参考实现（上方）承载。
    scale = (ori_clip_max - ori_clip_min) * inv_step

    raw_m = ori_clip_min / scale
    offset = torch.round(raw_m)

    clip_min = scale * offset
    clip_max = scale * (offset + step)

    clamped_x = torch.minimum(torch.maximum(t_x, clip_min), clip_max)

    clamp_min_mask = (t_x >= clip_min).to(calc_dtype)
    clamp_max_mask = (t_x <= clip_max).to(calc_dtype)

    raw_x = clamped_x / scale
    round_x = torch.round(raw_x)

    clamped_loss = (round_x - raw_x) * inv_step
    loss_m = (offset - raw_m) * inv_step

    half = torch.tensor(0.5, dtype=calc_dtype)
    x_clamped_loss = torch.where(clamp_min_mask > half, clamped_loss, loss_m)
    x_clamped_loss = torch.where(clamp_max_mask > half, x_clamped_loss, loss_m)

    y = round_x * scale

    results = [y, clamp_min_mask, clamp_max_mask, x_clamped_loss]
    results = [r.to(orig_dtype) for r in results]
    if numpy_in:
        results = [r.numpy().astype(out_np_dtype, copy=False) for r in results]
    return results


def acts_ulq_golden(x, clamp_min, clamp_max, *, fixed_min=False, num_bits=8, **kwargs):
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray。

    TTK 自定义 golden 形态经 kwargs 下发用例元信息（output_dtypes 等）；
    掩码输出声明为 bool 时以 bool 载体产出，否则与 x dtype 一致。
    """
    out_dtypes = kwargs.get("output_dtypes")
    return _acts_ulq_numpy(x, clamp_min, clamp_max, fixed_min, num_bits, out_dtypes)


def _aclnn_golden(*args, **kwargs):
    """ACLNN 流程 — golden 收到 torch.Tensor，属性名兼容 snake/camel。"""
    import torch

    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    x = kwargs.get("x", tensors[0] if len(tensors) > 0 else None)
    clamp_min = kwargs.get("clamp_min", tensors[1] if len(tensors) > 1 else None)
    clamp_max = kwargs.get("clamp_max", tensors[2] if len(tensors) > 2 else None)
    fixed_min = kwargs.get("fixed_min", kwargs.get("fixedMin", False))
    num_bits = kwargs.get("num_bits", kwargs.get("numBits", 8))
    return _compute(x, clamp_min, clamp_max, fixed_min, num_bits)


def _torch_golden(x, clamp_min, clamp_max, *, fixed_min=False, num_bits=8, **kwargs):
    """E2E 流程 — golden 收到 torch.Tensor。"""
    del kwargs
    return _compute(x, clamp_min, clamp_max, fixed_min, num_bits)


class _TorchActsULQ:
    """third_party：torch 原生小算子拼接的独立参考实现（无单一 torch API 对应）。"""

    def __init__(self, *, fixed_min=False, num_bits=8, **kwargs):
        del kwargs
        self.fixed_min = bool(fixed_min)
        self.num_bits = int(num_bits)

    def __call__(self, x, clamp_min, clamp_max, **kwargs):
        del kwargs
        return _compute(x, clamp_min, clamp_max, self.fixed_min, self.num_bits)


class ActsULQKernelSpec:
    golden = staticmethod(acts_ulq_golden)
    third_party = {"torch": _TorchActsULQ}
    tolerance = _TOLERANCE


class ActsULQGeirSpec:
    golden = staticmethod(acts_ulq_golden)
    third_party = {"torch": _TorchActsULQ}
    tolerance = _TOLERANCE


class ActsULQAclnnSpec:
    golden = staticmethod(_aclnn_golden)
    third_party = {"torch": _TorchActsULQ}
    tolerance = _TOLERANCE


class ActsULQTorchSpec:
    golden = staticmethod(_torch_golden)
    third_party = {"torch": _TorchActsULQ}
    tolerance = _TOLERANCE
