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

# __spec__: TestSpec 注册表。
# TTK 测试框架通过此字典查找算子名 "avg_pool1d" 对应的 TestSpec 类，
# 然后调用 TestSpec.golden() 方法获取 CPU 参考结果，与 NPU 输出做精度比对。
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
      - 不做 dtype cast 回写（由 golden wrapper 统一处理提升和回写）

    ⚠️ float16 提升在 golden wrapper 中完成（不在 _torch_compute 内）：
    PyTorch F.avg_pool1d 内部调用 avg_pool2d，不支持 float16（Half）输入。
    golden wrapper 在调用 _torch_compute 前将 float16 提升为 float32，
    计算完成后将输出 astype 回写为原始 dtype。
    详见 golden wrapper 中的注释说明。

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
    # - >3D: 将前面所有维度展平为 N，中间插一个 C=1，保持最后一维 L 不变
    # - 2D:  在前面补一个 N=1，变成 (1, C, L)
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
        # ===== 分支一：对称 padding（pad_left == pad_right）=====
        # 当左右 padding 相等时，可直接调用 PyTorch avg_pool1d 接口。
        # 原因：PyTorch 的 padding 参数只接受单个 int（左右对称填充），
        # 正好匹配此场景。此分支下 PyTorch 行为与 SE §5.2 公式完全一致，
        # 无需任何额外修正。
        y = F.avg_pool1d(
            x,
            kernel_size=ksize,
            stride=strides,
            padding=pad_left,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
        )
    else:
        # ===== 分支二：不对称 padding（pad_left != pad_right）=====
        # PyTorch avg_pool1d 的 padding 参数只支持单个 int（对称填充），
        # 无法直接表达左右不同的 padding。因此采用两步策略：
        #   1. 先用 F.pad 手动在输入两端填充 0，得到 padded 输入；
        #   2. 再调用 PyTorch avg_pool1d（padding=0）在 padded 输入上计算。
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
            # ----- 子分支 2a：count_include_pad=True -----
            # "count_include_pad=True" 表示分母（divisor）包含 padding 元素，
            # 即 divisor = 窗口在 padded 空间中的实际元素数。
            # PyTorch 在 count_include_pad=True 时的行为与 SE §5.2 公式一致，
            # 因此直接使用接口结果，并截断到前面计算的 L_out（去掉多余的尾部窗口）。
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
            # ----- 子分支 2b：count_include_pad=False -----
            # "count_include_pad=False" 表示分母（divisor）不包含 padding 元素，
            # 即 divisor = 窗口与"原始数据区"的交集大小。
            #
            # 难点：我们在上一步已手动 padding，此时 PyTorch 接口在 padding=0 时
            # 无法区分哪些是原始数据、哪些是手动填充的 0，因此不能直接使用
            # count_include_pad=False 的接口结果。
            #
            # 解决方案（三步走）：
            #   1. 先用 count_include_pad=True 得到 y_with_pad = sum / divisor_padded；
            #   2. 反推出 sum = y_with_pad * divisor_padded；
            #   3. 再用正确分母 divisor_valid 修正：result = sum / divisor_valid。
            #
            # 注意：ceil_mode=True 下，最后一个窗口可能部分超出 padded 右边界，
            # 导致 divisor_padded < ksize，因此不能简单地把分母替换为 ksize，
            # 必须逐窗口计算 divisor_padded 和 divisor_valid。
            y_with_pad = F.avg_pool1d(
                x_padded,
                kernel_size=ksize,
                stride=strides,
                padding=0,
                ceil_mode=ceil_mode,
                count_include_pad=True,
            )
            y_with_pad = y_with_pad[..., :L_out]

            # 新建索引 Tensor：w = [0, 1, ..., L_out-1]，用于计算每个窗口的起止位置。
            # 必须继承输入 x 的 dtype/device，禁止硬编码 float32（Golden 规范要求）。
            w = torch.arange(L_out, device=x.device).to(x.dtype)
            win_start = strides * w          # 每个窗口在 padded 空间的起始索引
            win_end = win_start + ksize      # 每个窗口在 padded 空间的结束索引（开区间）
            # divisor_padded: count_include_pad=True 时的分母 = 窗口与 padded 空间的交集大小
            # （ceil_mode 下最后一个窗口可能超出 padded 右边界，需 clamp）
            padded_end = torch.clamp(win_end, max=float(L_padded))
            divisor_padded = padded_end - win_start
            # divisor_valid: count_include_pad=False 时的分母 = 窗口与"原始数据区"的交集大小
            # 原始数据区在 padded 空间中的范围是 [pad_left, pad_left + L)
            valid_start = torch.clamp(win_start, min=float(pad_left))
            valid_end = torch.clamp(win_end, max=float(pad_left + L))
            divisor_valid = torch.clamp(valid_end - valid_start, min=1.0)  # 至少为 1，避免除零
            # 最终结果 = sum / divisor_valid
            # 其中 sum = y_with_pad * divisor_padded（从 count_include_pad=True 的结果反推出 sum）
            # .view(1, 1, -1) 将 1D 索引张量 reshape 为 (1, 1, L_out) 以支持广播
            y = y_with_pad * divisor_padded.view(1, 1, -1) / divisor_valid.view(1, 1, -1)

    # 恢复原始维度：将前面展平/补一的维度还原为输入时的 shape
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
        # ===== numpy → torch → numpy 转换流程 =====
        # TTK 测试框架传入的 x 是 numpy.ndarray，而 Golden 计算使用 PyTorch。
        # 因此需要三步转换：
        #   1. numpy → torch：np.ascontiguousarray 确保内存连续，再 from_numpy 零拷贝转换；
        #   2. torch 计算：调用 _torch_compute 得到结果 Tensor；
        #   3. torch → numpy：detach() 脱离计算图，.cpu() 确保在 CPU，.numpy() 转回 ndarray。
        # 返回值为 list[ndarray]，即使单输出也要包在 list 中（TTK 接口约定）。

        # ⚠️ float16→float32 提升 + dtype 回写（偏离 golden.md §0.6 规范）：
        # PyTorch F.avg_pool1d 内部调用 avg_pool2d，avg_pool2d 不支持 float16（Half）输入，
        # 会报 RuntimeError: "avg_pool2d" not implemented for 'Half'。
        # TTK Promote 在 Kernel 通路会自动提升，但 GEIR 通路两方模式不做 Promote，
        # float16 直接传入 golden 会触发报错。因此必须在 golden wrapper 内做提升。
        # 输出需 astype 回写为原始 dtype，保证与 NPU 输出 dtype 一致。
        # Promote 模式下 orig_dtype 已是提升后 dtype（float32），回写为 no-op。
        orig_dtype = x.dtype
        x_t = torch.from_numpy(np.ascontiguousarray(x))
        if x_t.dtype == torch.float16:
            x_t = x_t.to(torch.float32)
        result = _torch_compute(
            x_t, int(ksize), int(strides), int(pads[0]), int(pads[1]),
            bool(ceil_mode), bool(count_include_pad),
        )
        return [result.detach().cpu().numpy().astype(orig_dtype)]

    class ThirdPartyImpl:
        """torch provider 三方实现。

        __init__ 做属性预处理（int/bool 转换、pads 拆分为 pad_left/pad_right）；
        __call__ 调 _torch_compute，接收远端 provider 原始 dtype Tensor，不做降级。
        """

        # ===== __init__：属性预处理（构造时执行一次）=====
        # 职责：将远端 provider 传入的原始属性做类型转换和拆分，
        # 存为实例属性供 __call__ 使用。这样 __call__ 每次调用时无需重复转换。
        #   - int()/bool(): 确保类型正确（provider 可能传入 numpy 标量等）
        #   - pads 拆分: pads 是 ListInt [pad_left, pad_right]，拆为两个独立 int
        def __init__(self, ksize, strides, pads, ceil_mode=False, count_include_pad=False, **kwargs):
            self.ksize = int(ksize)
            self.strides = int(strides)
            self.pad_left = int(pads[0])
            self.pad_right = int(pads[1])
            self.ceil_mode = bool(ceil_mode)
            self.count_include_pad = bool(count_include_pad)

        # ===== __call__：执行计算（每次前向推理时调用）=====
        # 职责：接收远端 provider 传来的 torch.Tensor（非 numpy），
        # 直接调用 _torch_compute 核心逻辑，不做 numpy 转换。
        # 与 golden 方法的区别：
        #   - golden: 输入是 numpy → 需转换 → 输出 numpy（用于 TTK 精度比对）
        #   - __call__: 输入是 torch.Tensor → 直接计算 → 输出 torch.Tensor（用于 E2E 集成）
        # 两者共享 _torch_compute 核心，确保数学逻辑完全一致。
        def __call__(self, x, **kwargs):
            return [_torch_compute(
                x, self.ksize, self.strides, self.pad_left, self.pad_right,
                self.ceil_mode, self.count_include_pad,
            )]

    # third_party: 注册三方实现，key "torch" 表示 PyTorch provider 路径。
    # TTK 在 E2E 测试时通过此字典找到 ThirdPartyImpl 类。
    third_party = {"torch": ThirdPartyImpl}

    # tolerance: 精度比对标准配置。
    # "standard": "cross_check" — 交叉验证模式。含义：
    #   不使用固定的 atol/rtol 绝对阈值，而是将 NPU 算子输出与三方实现（PyTorch）
    #   的输出做逐元素比对。这种方式适用于没有标准 golden 的场景，
    #   通过与成熟框架的输出交叉验证来判断算子正确性。
    # "level": "L1" — 精度级别 L1，表示标准精度要求（非宽松比对）。
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }
