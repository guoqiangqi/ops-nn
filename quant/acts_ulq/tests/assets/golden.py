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

CANN 专有 QAT 算子，无单一 torch API 对应。golden 与 third_party 同源 _compute
（torch 小算子拼接，一套代码），按数值口径分岔为两条腿：

    golden     S3/S12b 标量商走 fp64 中间值、商后单次舍入落链精度（精确商
               口径），clip 段按 numpy 参考语义逐位复刻（NaN payload 传播、
               相等含 ±0 取边界）——kernel/geir 的比对真值。
    third_party 纯 fp32 张量链（倒数乘 + 直除，竞品同口径陪跑）——cross_check
               的比值判定以竞品误差为基线，构成「NPU 是否独差」的参照。

两腿不再互为独立实现：交叉验证语义由「同一实现的两种数值口径 + NPU」三方
构成。

clamp_min/clamp_max 是 numel==1 的标量张量（合法形态含 rank-0 ()、(1,)、
(1,1) 等），以标量值参与逐元素计算：4 个输出 shape 恒等于 x.shape
（rank-0 输入不被广播升维），y/x_clamped_loss 的 dtype 恒等于 x.dtype，
clamp_min_mask/clamp_max_mask 的 dtype 为 x.dtype 或 bool（用例声明，
bool 载体值 1/0 与 fp 1.0/0.0 逐元素语义等价），x 支持空 Tensor。

精度契约：fp16 输入升 fp32 中间计算、结果单次舍入（half-to-even）舍回
fp16，对齐设备 kernel 的 fp32 计算路径；fp32/fp64 输入按收到精度直算，
输出 dtype 与收到的输入 dtype 一致。golden 腿的 S3/S12b 以 fp64 商为数学
真值（精确 tie 域正确舍入），third_party 腿保持与被测同精度的张量链。
"""

import numpy as np

__spec__ = {
    "acts_ulq": "ActsULQKernelSpec",
    "ActsULQ": "ActsULQKernelSpec",
}

# 精度标准：量化计算类浮点走三方交叉比对（cross_check），比对阈值由 TTK 按
# level 预设档位执行；逐 dtype 数值容差（rtol/atol/metric）真值以 spec.yaml
# 的 numerical_tolerance 为准，不在此重复携带。
_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
}


def _compute(x, clamp_min, clamp_max, fixed_min=False, num_bits=8, calc_dtype=None):
    """torch 小算子拼接实现；入参支持 numpy.ndarray / torch.Tensor。

    numpy 入参返回 numpy list（kernel/geir golden 腿），torch 入参返回 torch
    list（third_party/aclnn/e2e 腿）。fp16 输入升 fp32 计算，输出转回原 dtype。

    calc_dtype 是 S3/S12b 标量商的中间精度注入位（链精度恒按输入 dtype 映射：
    fp16→fp32、其余直算，与 calc_dtype 无关）：
    None（默认）＝商在链精度上直算——third_party 竞品口径；
    torch.float64＝golden 精确口径——商在 fp64 中间值上单次舍入落链精度。
    """
    import torch

    numpy_in = not isinstance(x, torch.Tensor)
    if numpy_in:
        x_arr = np.asarray(x)
        out_np_dtype = x_arr.dtype
        # fp16→fp32 升链走 numpy astype：NaN payload 位保真（torch 对小张量/
        # 标量的 dtype cast 会把 NaN 规格化成全 1 位模式）；数值两者同为精确升位
        up = np.float32 if out_np_dtype == np.float16 else out_np_dtype.type
        t_x = torch.from_numpy(x_arr.astype(up, copy=False))
        t_min = torch.from_numpy(np.asarray(clamp_min).astype(up, copy=False))
        t_max = torch.from_numpy(np.asarray(clamp_max).astype(up, copy=False))
    else:
        t_x, t_min, t_max = x, clamp_min, clamp_max

    # clamp 是 numel==1 标量张量：取标量值参与逐元素计算，
    # rank-0 的 x 不被广播升维（输出 shape 恒等于 x.shape）
    t_min = t_min.reshape(-1)[0]
    t_max = t_max.reshape(-1)[0]

    if numpy_in:
        chain = t_x.dtype
    else:
        orig_dtype = t_x.dtype
        chain = torch.float32 if orig_dtype == torch.float16 else orig_dtype
        t_x = t_x.to(chain)
        t_min = t_min.to(chain)
        t_max = t_max.to(chain)

    if calc_dtype is None:
        calc_dtype = chain

    step = torch.tensor(float(2 ** int(num_bits) - 1), dtype=chain)
    eps = torch.tensor(1.192092896e-07, dtype=chain)
    inv_step = torch.tensor(1.0, dtype=chain) / step
    zero = torch.tensor(0.0, dtype=chain)

    if fixed_min:
        ori_clip_min = torch.zeros_like(t_min)
    else:
        # numpy 参考语义的 minimum 复刻：NaN 传播 NaN 操作数、相等（含 ±0 异号）
        # 取右操作数（+0.0）；torch min/max 相等取左操作数，±0 符号位与参考口径不一致
        ori_clip_min = torch.where(
            torch.isnan(t_min), t_min, torch.where(t_min < zero, t_min, zero)
        )

    ori_clip_max = torch.maximum(t_max, step * eps)

    if calc_dtype == torch.float64:
        # golden 精确口径：S3/S12b 标量商走 fp64 中间值，商后单次舍入落链精度
        # （scale 落链精度后消费，raw_m 为商的单次舍入）。链精度的
        # span×fl32(1/step) 双舍入与直除在精确 tie 域（±0.5/±1 对称 clamp 的
        # -127.5）偏离正确舍入商，翻转 round 方向（栅格整体偏一档）。
        step_q = step.to(torch.float64)
        scale_q = (
            ori_clip_max.to(torch.float64) - ori_clip_min.to(torch.float64)
        ) / step_q
        scale = scale_q.to(chain)
        raw_m = (ori_clip_min.to(torch.float64) / scale_q).to(chain)
    else:
        # third_party（竞品参照）保持与被测同 dtype 的张量计算链（fp32 张量域倒数乘、
        # 张量除法）——cross_check 的比值判定以竞品误差为基线，同口径实现构成
        # 「NPU 是否独差」的陪跑基准；高精度口径由上方 golden 分支承载。
        scale = (ori_clip_max - ori_clip_min) * inv_step
        raw_m = ori_clip_min / scale

    offset = torch.round(raw_m)

    clip_min = scale * offset
    clip_max = scale * (offset + step)

    if calc_dtype == torch.float64:
        # numpy 参考语义的 clip 逐位复刻：NaN 传播 NaN 操作数（保 payload 位），
        # 相等（含 ±0 异号）取边界。torch 向量化 min/max 会把 NaN 规格化成
        # 全 1 位模式且相等取左操作数，NaN payload/±0 符号位与参考口径不一致。
        inner = torch.where(
            torch.isnan(t_x),
            t_x,
            torch.where(
                torch.isnan(clip_min),
                clip_min,
                torch.where(t_x > clip_min, t_x, clip_min),
            ),
        )
        clamped_x = torch.where(
            torch.isnan(inner),
            inner,
            torch.where(
                torch.isnan(clip_max),
                clip_max,
                torch.where(inner < clip_max, inner, clip_max),
            ),
        )
    else:
        clamped_x = torch.minimum(torch.maximum(t_x, clip_min), clip_max)

    clamp_min_mask = (t_x >= clip_min).to(chain)
    clamp_max_mask = (t_x <= clip_max).to(chain)

    raw_x = clamped_x / scale
    round_x = torch.round(raw_x)

    clamped_loss = (round_x - raw_x) * inv_step
    loss_m = (offset - raw_m) * inv_step

    half = torch.tensor(0.5, dtype=chain)
    x_clamped_loss = torch.where(clamp_min_mask > half, clamped_loss, loss_m)
    x_clamped_loss = torch.where(clamp_max_mask > half, x_clamped_loss, loss_m)

    y = round_x * scale

    results = [y, clamp_min_mask, clamp_max_mask, x_clamped_loss]
    if numpy_in:
        # 输出降位同样走 numpy astype（RNE 单舍入，NaN payload 位保真）
        return [r.numpy().astype(out_np_dtype, copy=False) for r in results]
    return [r.to(orig_dtype) for r in results]


def acts_ulq_golden_fp64(
    x, clamp_min, clamp_max, *, fixed_min=False, num_bits=8, **kwargs
):
    """Kernel / GEIR 流程 golden（fp64 中间商精确口径）— 收到 numpy.ndarray。

    TTK 自定义 golden 形态经 kwargs 下发用例元信息（output_dtypes 等）；
    掩码输出声明为 bool 时以 bool 载体产出，否则与 x dtype 一致。
    """
    import torch

    out = _compute(
        x, clamp_min, clamp_max, fixed_min, num_bits, calc_dtype=torch.float64
    )
    out_dtypes = kwargs.get("output_dtypes")
    if out_dtypes is not None and len(out_dtypes) == len(out):
        for i in (1, 2):
            if str(out_dtypes[i]).lower() == "bool":
                out[i] = out[i].astype(np.bool_)
    return out


class _TorchActsULQ:
    """third_party：torch 原生小算子拼接的竞品参照（fp32 口径陪跑）。"""

    def __init__(self, *, fixed_min=False, num_bits=8, **kwargs):
        del kwargs
        self.fixed_min = bool(fixed_min)
        self.num_bits = int(num_bits)

    def __call__(self, x, clamp_min, clamp_max, **kwargs):
        del kwargs
        return _compute(x, clamp_min, clamp_max, self.fixed_min, self.num_bits)


class ActsULQKernelSpec:
    golden = staticmethod(acts_ulq_golden_fp64)
    third_party = {"torch": _TorchActsULQ}
    tolerance = _TOLERANCE
