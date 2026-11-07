#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""golden + third_party for fake_quant_with_min_max_vars_per_channel_gradient.

两条通路（kernel/geir + tf E2E），无 aclnn（CMakeLists aclnn_exclude）。
输出顺序：[backprops_wrt_x, backprop_wrt_min, backprop_wrt_max]。

修改记录：
- 2026-10-13（一）：torch 实现与 TF CPU 参考实现逐位对齐（见 issue30 B 类问题对标结论）：
  1) nudged 计算改为 TF NudgeQuantizationRange 的 raw float32 公式，去掉 "退化区间 → ±inf" 特判；
  2) 三个输出按 TF 的独立分支条件计算（非互斥）；
  3) 补充 min==max==0 特例（bpx=gradients 全量传播、bpmin=bpmax=0）。
- 2026-10-13（二）：golden 主函数改为【直接调用 TF 原生接口】
  （tf.quantization.fake_quant_with_min_max_vars_per_channel_gradient），
  标杆即 TF 本体，从构造上保证与 TF 语义一致；torch 实现（_forward/_nudge_per_channel）
  保留为语义参考与离线对照，不再被 golden 调用。
- 2026-10-27：修复 ttk e2e 调用约定不兼容（issue #14）——`golden()` 原签名中
  `num_bits`/`narrow_range` 为 keyword-only（`*` 之后），而 ttk e2e 的
  `_call_plugin_with_plan` 按 6 个位置参调用，触发
  `TypeError: golden() takes 4 positional arguments but 6 were given`。
  现改为位置/关键字双兼容：`golden(gradients, x, min, max, num_bits=8, narrow_range=False, **kwargs)`；
  同时 `_TfCompetitor.__init__` 去掉 keyword-only 约束（远端按位置或关键字实例化均可）。
  GEIR/kernel 路径的按关键字调用方式不受影响（向后兼容）。
- 2026-10-27（补）：`_tf_native_golden` / `_TfCompetitor` 对 `num_bits=None`、`narrow_range=None`
  做默认值归一化（8 / False）——ttk 未在 CSV attributes 显式给出属性时按 TF python 签名
  默认值传 None（算子真实默认值在 op 注册侧），否则 `int(None)` 抛 TypeError（issue #14 第二层）。
- 2026-10-30：同步 ops-nn fix/changwei 侧 golden 语义修复——退化通道/round half-away/mask
  语义对齐 TF，配套 cann/ops-nn 修复（同步基准：quant/fake_quant_with_min_max_vars_per_channel_gradient/
  tests/assets/golden.py 计算核全文）：
  1) golden 主函数回归 torch 张量算子拼接实现（fake_quant_with_min_max_vars_per_channel_gradient_golden，
     nudge 用 TF Nudge() 的 raw float32 公式、无退化区间特判），TF 降为 third_party 竞品
     （_TfCompetitor）做交叉核验——golden 与 kernel fp32 舍入链逐行对齐，不再以 TF 直调为 golden；
  2) zp 舍入改 round half away from zero（TF std::round，非 torch.round 的 half-to-even），
     zp_raw == n + 0.5 的通道不再偏移一个 scale；
  3) 退化通道：仅 min==0 且 max==0 保留 TF 直通特例（bpx=gradients 全量传播、bpmin/bpmax 恒 0，
     ±inf 梯度不产生 inf*0=NaN 污染归约）；其余 max<=min 通道走 raw 公式——min==max!=0 塌缩为
     [0, 0]（mask 仅保留 x==0）、max<min 自然反转（mask 空），出界梯度仍落入 bpmin/bpmax；
  4) mask NaN 语义：x 为 NaN 时 between mask 为 0；
  5) bpmin/bpmax 沿 leading axes 以 float64 累加后回投 fp32（贴近设备侧 Kahan 补偿累加）；
  6) e2e 位置参兼容与 num_bits/narrow_range=None 归一化保留（issue #14 两层修复不变）。
  登记面：`__spec__` 取并集（CamelCase/snake_case/tf python 三键，只增不删），新增 `__golden__`
  TTK 外部插件注册；third_party/tolerance 维持本仓 cross_check L1 配置。


环境要求：golden 主实现为 torch 张量算子拼接，需要 torch（保持延迟导入——xpu-server 的
tf 端点无 torch，模块级 import 会使整个 spec 模块加载失败）；third_party tf 竞品需要
tensorflow（worker 环境已具备，tensorflow-cpu 2.18.0），同样延迟导入。
"""

import numpy as np

__spec__ = {
    # geir / kernel 通路：ttk kernel | GEIR，CSV op_name 查找，golden 收 numpy
    "fake_quant_with_min_max_vars_per_channel_gradient": "FakeQuantWithMinMaxVarsPerChannelGradientKernelSpec",
    # GE 类型名变体（CSV op_type / GE OpType，双注册，兼容两种 TTK 查找路径；ops-nn 同款键，并集只增不删）
    "FakeQuantWithMinMaxVarsPerChannelGradient": "FakeQuantWithMinMaxVarsPerChannelGradientKernelSpec",
    # E2E 通路：ttk e2e，CSV api_name = tf 竞品 API 全路径，golden 收 torch.Tensor
    "tf.quantization.fake_quant_with_min_max_vars_per_channel_gradient": "TfFakeQuantWithMinMaxVarsPerChannelGradientSpec",
}

# TTK 外部插件注册：级别 -> {op_name -> 入口函数名}（ops-nn tests/assets 同款 legacy 约定，绝对 import only）
__golden__ = {
    "kernel": {
        "FakeQuantWithMinMaxVarsPerChannelGradient": (
            "fake_quant_with_min_max_vars_per_channel_gradient_golden"
        ),
        # Compatibility alias: some prepared TTK case CSVs bind op_name to the installed
        # opInterface value (snake_case) instead of the GE op_type (CamelCase).
        "fake_quant_with_min_max_vars_per_channel_gradient": (
            "fake_quant_with_min_max_vars_per_channel_gradient_golden"
        ),
    }
}


def _as_tensor(value):
    import torch

    return torch.as_tensor(np.asarray(value, dtype=np.float32))


def fake_quant_with_min_max_vars_per_channel_gradient_golden(
    gradients, x, min, max, num_bits=8, narrow_range=False, **kwargs
):
    # ttk e2e calls golden with 6 positional args; attributes absent from the case
    # CSV arrive as the TF python-signature default None (the real op defaults live
    # in the op registration: num_bits=8, narrow_range=False). Accept positional or
    # keyword attrs and normalize None to the op defaults (issue #14).
    if num_bits is None:
        num_bits = 8
    if narrow_range is None:
        narrow_range = False
    import torch

    g = _as_tensor(gradients)
    x = _as_tensor(x)
    mn = _as_tensor(min).reshape(-1)
    mx = _as_tensor(max).reshape(-1)
    if x.dim() == 0:
        x = x.reshape(1)

    q_min = 1 if narrow_range else 0
    q_max = 2 ** int(num_bits) - 1
    channel = mn.shape[-1]
    q_range = float(q_max - q_min)

    # Nudge precision: float32, scale = (max - min) / qRange via a single Sub then a single
    # Div, matching the forward FakeQuantWithMinMaxVarsPerChannel and the TF reference
    # (README「约束说明」). Extreme/special min/max (+/-FLT_MAX, +/-inf) are outside the
    # documented domain; this reference keeps the plain fp32 evaluation for them.
    # No degeneracy short-circuit: TF's Nudge() applies the raw formula even when
    # max <= min (scale <= 0 reverses/collapses the nudged interval and the masks follow);
    # only min == 0 and max == 0 keeps the TF pass-through special case below.
    scale = (mx - mn) / q_range
    zp = q_min - mn / scale
    # Round half away from zero (TF std::round), not torch.round (round-half-to-even):
    # a zp_raw == n + 0.5 channel would otherwise shift the nudged interval by one scale.
    rounded = torch.sign(zp) * torch.floor(torch.abs(zp) + 0.5)
    nudged_zp = torch.clamp(rounded, float(q_min), float(q_max))
    nudged_min = (q_min - nudged_zp) * scale
    nudged_max = (q_max - nudged_zp) * scale

    shape = [1] * x.dim()
    shape[-1] = channel
    n_min = nudged_min.reshape(shape)
    n_max = nudged_max.reshape(shape)
    zero_both = ((mn == 0) & (mx == 0)).reshape(shape)

    between = ((x >= n_min) & (x <= n_max)).to(x.dtype)
    # Known benign divergence from the kernel's sentinel implementation for
    # zero_both channels: TF (and this reference) propagate bpx = g even when x
    # is NaN, while the kernel's [-inf, +inf] nudged-interval sentinel yields 0
    # for NaN comparisons (documented in the regbase kernel comment). Test data
    # does not cover NaN in this channel.
    bpx = torch.where(zero_both, g, g * between)

    min_mask = ((x < n_min) & ~zero_both).to(x.dtype)
    max_mask = ((x > n_max) & ~zero_both).to(x.dtype)
    # Both-zero channels contribute exactly zero (TF short-circuit): a plain g*mask would
    # give inf*0=NaN for +/-inf gradients and pollute the reductions.
    zero_g = torch.zeros_like(g)
    min_contrib = torch.where(zero_both, zero_g, g * min_mask)
    max_contrib = torch.where(zero_both, zero_g, g * max_mask)
    if x.dim() > 1:
        dims = tuple(range(x.dim() - 1))
        bpm = min_contrib.to(torch.float64).sum(dim=dims).to(x.dtype)
        bpmx = max_contrib.to(torch.float64).sum(dim=dims).to(x.dtype)
    else:
        bpm = min_contrib
        bpmx = max_contrib

    return [
        (bpx * 1.0).numpy(),
        bpm.numpy(),
        bpmx.numpy(),
    ]


class _TfCompetitor:
    def __init__(self, num_bits=None, narrow_range=None, **kwargs):
        self.num_bits = 8 if num_bits is None else int(num_bits)
        self.narrow_range = False if narrow_range is None else bool(narrow_range)

    def __call__(self, gradients, x, min, max, **kwargs):
        import tensorflow as tf

        try:
            import torch
        except ImportError:
            torch = None

        def arr(value):
            if torch is not None and isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            return np.asarray(value)

        return tf.quantization.fake_quant_with_min_max_vars_per_channel_gradient(
            arr(gradients),
            arr(x),
            arr(min),
            arr(max),
            num_bits=self.num_bits,
            narrow_range=self.narrow_range,
        )


class FakeQuantWithMinMaxVarsPerChannelGradientKernelSpec:
    def golden(gradients, x, min, max, num_bits=8, narrow_range=False, **kwargs):
        # golden 主实现：torch 张量算子拼接（ops-nn 同步，与 kernel fp32 舍入链逐行对齐）；
        # num_bits/narrow_range 位置/关键字双兼容 + None 归一化（issue #14）。
        return fake_quant_with_min_max_vars_per_channel_gradient_golden(
            gradients, x, min, max, num_bits=num_bits, narrow_range=narrow_range
        )

    third_party = {"tf": _TfCompetitor}
    # 对齐算子仓修复定版口径（cann/ops-nn tests/assets/golden.py：mix_tolerance rtol=atol=1e-5）。
    # cross_check L1 比率判定在本 golden 形态下不可用：golden(torch 实现)与 third_party(TF) 为
    # 独立实现，部分元素 b-g 恰为 0，NPU 归约顺序的正常舍入差(4 ULP/rel≈4e-7)在该处无解
    # （L0_037 Output 1 实测）。golden 为真值，按 spec.yaml 容差判定。
    tolerance = {"float32": {"standard": "mix_tolerance", "rtol": 1.0e-5, "atol": 1.0e-5}}


class TfFakeQuantWithMinMaxVarsPerChannelGradientSpec:
    def golden(gradients, x, min, max, num_bits=8, narrow_range=False, **kwargs):
        return fake_quant_with_min_max_vars_per_channel_gradient_golden(
            gradients, x, min, max, num_bits=num_bits, narrow_range=narrow_range
        )

    third_party = {"tf": _TfCompetitor}
    # 同上：对齐算子仓修复定版口径（mix_tolerance rtol=atol=1e-5）
    tolerance = {"float32": {"standard": "mix_tolerance", "rtol": 1.0e-5, "atol": 1.0e-5}}
