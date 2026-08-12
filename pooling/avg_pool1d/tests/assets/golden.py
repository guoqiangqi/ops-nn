#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
avg_pool1d 算子 Golden 脚本（TestSpec __spec__ 模式）。

注册路径：仅 Kernel/GEIR（注册名 "avg_pool1d"）。
  - SE §6.6 aclnn 接口仅为预留签名，无实现，不注册 ACLNN 通路。
  - 无 PyTorch 适配，不注册 E2E 通路。

Golden 函数实现来源：SE 文档第7章"Golden 计算"，使用 PyTorch 竞品接口
torch.nn.functional.avg_pool1d 实现，严格按 §5.2 计算公式与实现方式，确保精度对齐。

不对称 padding 适配：PyTorch avg_pool1d 的 padding 参数仅支持单个 int（对称 padding），
而本算子 REG_OP 的 pads 为 ListInt(2)（可不对称 padding）。
处理策略：
  - pads[0]==pads[1] 时直接使用 PyTorch 接口；
  - pads[0]!=pads[1] 时采用"手动 padding + PyTorch 接口(padding=0)"方式适配；
  - 输出长度按 SE §5.2 公式计算（含 ceil_mode 修正），并截断 PyTorch 输出
    （PyTorch padding=0 时不做 ceil_mode 修正，可能多输出 1 个窗口）；
  - count_include_pad=False + 不对称 padding 时，先用 count_include_pad=True 得到
    sum/divisor_padded（divisor_padded 为窗口在 padded 空间的实际元素数，ceil_mode 下
    可能小于 ksize），再按每个窗口的有效元素数 divisor_valid 修正分母。

float16 精度策略：不再在 Golden 中无条件提升 float16→float32。cross_check 自动 Promote
契约下，TTK 以 --golden-mode Promote 在调用 Golden 前完成 dtype 提升（float16→float32），
Golden 与 _torch_compute 只保持输入 dtype 不做降级，也不做回写 cast。
"""

import numpy as np
import torch
import torch.nn.functional as F

__spec__ = {
    "avg_pool1d": "AvgPool1DTestSpec",
}


def _torch_compute(x, ksize, strides, pad_left, pad_right, ceil_mode, count_include_pad):
    """
    共享 Torch 计算核心（Tensor -> Tensor）。

    Golden wrapper 与 ThirdPartyImpl 共同调用此核心，复用 avg_pool1d 的数学计算逻辑。
    约束（golden.md §0.2/§0.6）：
      - 不含 numpy/CPU 边界副作用：不调用 .cpu()/.numpy()/detach()
      - 不硬编码 float32；新建常量/临时 Tensor 继承输入 x 的 dtype/device
      - 不做 dtype cast 回写（Promote 由 TTK 在调用前完成）

    参数:
        x: torch.Tensor, shape (N, C, L) 或 (C, L) 或 >3D（内部适配为 3D）
        ksize / strides / pad_left / pad_right: int（已由 wrapper 预处理）
        ceil_mode / count_include_pad: bool（已由 wrapper 预处理）

    返回:
        y: torch.Tensor, 与 x 同 dtype/device, ndim 恢复为与 x 相同
    """
    orig_ndim = x.ndim
    orig_shape = list(x.shape)

    # 维度适配：avg_pool1d 在最后一维(L)上做池化，PyTorch 要求 3D 输入 (N, C, L)
    if orig_ndim > 3:
        front_shape = orig_shape[:-1]
        x = x.reshape(-1, 1, x.shape[-1])
    elif orig_ndim == 2:
        x = x.unsqueeze(0)

    L = x.shape[-1]

    if L == 0:
        # @constraint: SE 文档 §1.4 边界条件 — L==0 时输出 L_out=0
        # PyTorch avg_pool1d 不支持 L=0 输入，需提前返回空 tensor
        y_shape = list(x.shape)
        y_shape[-1] = 0
        y = x.new_zeros(y_shape)
    elif pad_left == pad_right:
        # 对称 padding：直接使用 PyTorch avg_pool1d 接口
        y = F.avg_pool1d(
            x,
            kernel_size=ksize,
            stride=strides,
            padding=pad_left,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
        )
    else:
        # 不对称 padding：手动 padding + PyTorch 接口(padding=0)
        x_padded = F.pad(x, (pad_left, pad_right), mode="constant", value=0)
        L_padded = L + pad_left + pad_right

        # 按 SE §5.2 公式计算正确的输出长度 L_out（含 ceil_mode 修正）。
        # PyTorch avg_pool1d 在 padding=0 时不做 ceil_mode 修正（即不会去掉
        # 完全落在 padding 区的最后一个窗口），可能比 SE 公式多输出 1 个窗口，
        # 因此需按 SE 公式计算 L_out 并截断 PyTorch 输出。
        if ceil_mode:
            L_out = (L_padded - ksize + strides - 1) // strides + 1
        else:
            L_out = (L_padded - ksize) // strides + 1
        if pad_left > 0 and (L_out - 1) * strides >= L + pad_left:
            L_out -= 1
        L_out = max(L_out, 0)

        if count_include_pad:
            # count_include_pad=True: divisor = min(win_end, L_padded) - win_start
            # （含 padding，按 SE §5.2 公式）。PyTorch count_include_pad=True 行为
            # 与此一致，直接使用接口结果并截断到正确 L_out。
            y = F.avg_pool1d(
                x_padded,
                kernel_size=ksize,
                stride=strides,
                padding=0,
                ceil_mode=ceil_mode,
                count_include_pad=True,
            )
            y = y[..., :L_out]
        else:
            # count_include_pad=False: divisor = 窗口与原始数据区的交集大小
            # PyTorch 接口在 padding=0 时无法区分原始元素与手动 padding 元素，
            # 需先用 count_include_pad=True 得到 sum/divisor_padded，再按
            # divisor_valid 修正分母。
            # 注意：ceil_mode=True 下部分窗口的 divisor_padded < ksize
            # （最后一个窗口可能部分超出 padded 右边界），不能简单乘 ksize。
            y_with_pad = F.avg_pool1d(
                x_padded,
                kernel_size=ksize,
                stride=strides,
                padding=0,
                ceil_mode=ceil_mode,
                count_include_pad=True,
            )
            y_with_pad = y_with_pad[..., :L_out]

            # 新建索引 Tensor 继承输入 dtype/device，禁止硬编码 float32
            w = torch.arange(L_out, device=x.device).to(x.dtype)
            win_start = strides * w
            win_end = win_start + ksize
            # divisor_padded: count_include_pad=True 时的实际分母
            padded_end = torch.clamp(win_end, max=float(L_padded))
            divisor_padded = padded_end - win_start
            # divisor_valid: count_include_pad=False 时的分母（窗口与原始数据区交集）
            valid_start = torch.clamp(win_start, min=float(pad_left))
            valid_end = torch.clamp(win_end, max=float(pad_left + L))
            divisor_valid = torch.clamp(valid_end - valid_start, min=1.0)
            # sum = y_with_pad * divisor_padded; result = sum / divisor_valid
            y = y_with_pad * divisor_padded.view(1, 1, -1) / divisor_valid.view(1, 1, -1)

    # 恢复原始维度
    if orig_ndim > 3:
        y = y.reshape(*front_shape, y.shape[-1])
    elif orig_ndim == 2:
        y = y.squeeze(0)

    return y


class AvgPool1DTestSpec:
    """avg_pool1d 算子 TestSpec，Kernel 与 GEIR 共用。"""

    def golden(x, *, ksize, strides, pads, ceil_mode=False, count_include_pad=False, **kwargs):
        """
        Golden function for avg_pool1d (Kernel/GEIR path).

        参数名和顺序遵循 @avg_pool1d_def.cpp（不含 Output）：
          Input: x (REQUIRED)
          Attr:  ksize (REQUIRED), strides (REQUIRED), pads (REQUIRED ListInt),
                 ceil_mode (OPTIONAL Bool false), count_include_pad (OPTIONAL Bool false)

        Args:
            x: numpy.ndarray, shape (N, C, L) 或 (C, L) 或 >3D, dtype float16/float32
            ksize/strides/pads/ceil_mode/count_include_pad: 算子属性
            **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                      full_soc_version, short_soc_version, testcase_name, golden_mode

        Returns:
            list[numpy.ndarray]: 单输出 y，shape (..., L_out), dtype 与输入一致
            （Promote 模式下 dtype 为提升后 dtype，由 TTK 负责与 NPU 输出比对）
        """
        x_t = torch.from_numpy(np.ascontiguousarray(x))
        result = _torch_compute(
            x_t, int(ksize), int(strides), int(pads[0]), int(pads[1]),
            bool(ceil_mode), bool(count_include_pad),
        )
        return [result.detach().cpu().numpy()]

    class ThirdPartyImpl:
        """torch provider 三方实现。

        __init__ 做属性预处理（int/bool 转换、pads 拆分为 pad_left/pad_right）；
        __call__ 调 _torch_compute，接收远端 provider 原始 dtype Tensor，不做降级。
        """

        def __init__(self, ksize, strides, pads, ceil_mode=False, count_include_pad=False, **kwargs):
            self.ksize = int(ksize)
            self.strides = int(strides)
            self.pad_left = int(pads[0])
            self.pad_right = int(pads[1])
            self.ceil_mode = bool(ceil_mode)
            self.count_include_pad = bool(count_include_pad)

        def __call__(self, x, **kwargs):
            return [_torch_compute(
                x, self.ksize, self.strides, self.pad_left, self.pad_right,
                self.ceil_mode, self.count_include_pad,
            )]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }
