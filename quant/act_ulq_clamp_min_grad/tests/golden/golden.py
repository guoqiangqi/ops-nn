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
"""
TestSpec for act_ulq_clamp_min_grad operator (Kernel path).

采用 TestSpec（__spec__ 标记）形式注册，与测试框架完全解耦。
TTK kernel 模式消费：
    python3 -m ttk kernel -i xxx.csv --plugin golden.py

注册名 act_ulq_clamp_min_grad 与 CSV 的 op_name 一致；
golden 入参为 numpy.ndarray（kernel 流程），返回 list（每个输出一个元素）。
"""

# Third-Party Packages
import numpy as np
import torch

# TestSpec 注册：op_name -> 类名（loader AST 静态扫描，不 exec 文件）
__spec__ = {"act_ulq_clamp_min_grad": "ActUlqClampMinGradTestSpec"}


class ActUlqClampMinGradTestSpec:
    """act_ulq_clamp_min_grad 算子测试规范（kernel 流程，numpy 入参）。

    用于 ULQ 量化感知训练中，计算 clamp 下界截断的反向梯度。

    公式（动态 kernel 实际生效路径）：
        mask' = cast(clamp_min_mask, dtype(y_grad))
        signal = 1 - mask'           # 被截断位置为 1，未截断为 0
        x_min_grad = signal - x_clamped_loss   # loss 负号（与 Max 的 vadd 相反）
        clamp_min_grad = sum(y_grad * x_min_grad)   # 全轴求和，标量输出

    torch 小算子映射（对应 TBE DSL 指令）：
        tbe.cast_to    → x.to(torch_dtype)
        tbe.vsub       → torch.sub（常量1 - mask；signal - loss）
        tbe.vmul       → torch.mul
        tbe.reduce_sum → torch.sum（全轴）

    输入顺序（与 def.cpp / proto.h 一致，无属性）：
        y_grad          (float16/float32)
        clamp_min_mask  (bool/float16/float32)
        x_clamped_loss  (float16/float32)
    返回：[clamp_min_grad]，形状 (1,)（与 CSV output_shapes 一致），dtype 跟随 y_grad
    """

    def golden(y_grad, clamp_min_mask, x_clamped_loss, **kwargs):
        """
        Parameters follow act_ulq_clamp_min_grad_def.cpp without outputs.

        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name
        """
        # 异常拦截测试要求：golden 对非法 probe（不支持 dtype / shape 不一致等）不能
        # 先报 GOLDEN_FAILURE，否则 TTK 不会继续送到 CANN/GE 路径，无法证明算子拦截。
        # 合法输入走完整计算；非法输入（torch 运算异常）返回确定性默认 [0]，放行到 CANN/GE。
        try:
            # 转换为 torch tensor，记录输出 dtype
            out_dtype = torch.from_numpy(y_grad).dtype

            # fp16 输入升 fp32 计算（对齐 kernel 的 fp32 累加器，消除 subnormal 量化误差）；
            # fp32 保持 fp32（与 kernel 溢出行为一致，避免 golden 升 fp64 后结果不一致）。
            # bool 等非浮点 dtype 统一升 fp32，避免 torch.sub(bool,bool) 报错。
            calc_dtype = torch.float32 if out_dtype != torch.float32 else out_dtype

            # 先全部 cast 好再计算：y_grad / x_clamped_loss / mask 统一到 calc_dtype
            y_grad_c = torch.from_numpy(y_grad).to(calc_dtype)
            x_clamped_loss_c = torch.from_numpy(x_clamped_loss).to(calc_dtype)
            mask_c = torch.from_numpy(clamp_min_mask).to(calc_dtype)

            # Step 1: signal = 1 - mask'（对应 tbe.vsub，常量1在前、mask在后）
            ones = torch.ones_like(mask_c)
            signal = torch.sub(ones, mask_c)

            # Step 2: x_min_grad = signal - x_clamped_loss（对应 tbe.vsub，loss负号）
            x_min_grad = torch.sub(signal, x_clamped_loss_c)

            # Step 3: y_grad * x_min_grad（对应 tbe.vmul）
            prod = torch.mul(y_grad_c, x_min_grad)

            # Step 4: 全轴求和，标量输出（对应 tbe.reduce_sum）
            clamp_min_grad = torch.sum(prod)

            # Step 5: cast 回输出 dtype，reshape (1,) 对齐 CSV output_shapes
            result = (
                clamp_min_grad.to(out_dtype).numpy().reshape(1).astype(y_grad.dtype)
            )
            return [result]
        except Exception:
            # 非法输入（shape 不一致导致广播失败 / 不支持 dtype 运算等）：
            # 返回确定性默认输出，让 TTK 继续送到 CANN/GE 路径由算子侧拦截。
            return [np.zeros(1, dtype=y_grad.dtype)]

    # -- third_party — 类形式（小算子拼接，用于 cross_check 交叉比对）--
    # 本算子无单一 torch API 对应，用 torch 原生小算子链式拼接作独立参考实现。
    # Kernel 流程收到 torch.Tensor（框架将 numpy 转 torch 后调用），返回 torch.Tensor list。
    # 与 golden 采用独立代码路径（链式 vs 分步变量），交叉验证拼接逻辑正确性。
    class ThirdPartyImpl:
        def __init__(self, **kwargs):
            # 本算子无属性（spec.yaml attributes: []），仅吸收 kwargs
            pass

        def __call__(self, y_grad, clamp_min_mask, x_clamped_loss, **kwargs):
            out_dtype = y_grad.dtype
            # 精度跟随入参 dtype（三方不升精度）；mask cast 到 out_dtype（bool 不支持 sub）
            mask_c = clamp_min_mask.to(out_dtype)
            signal = torch.sub(torch.ones_like(mask_c), mask_c)
            result = torch.sum(y_grad * torch.sub(signal, x_clamped_loss))
            # cast 回输出 dtype，reshape (1,) 对齐 CSV output_shapes
            return [result.reshape(1)]

    third_party = {"torch": ThirdPartyImpl}

    # -- tolerance — per-dtype 精度标准（2.1 规范名）--
    # cross_check L0 级别：mare_ratio<=10.0, mere_ratio<=2.0, rmse_ratio<=2.0
    # CLI 传 --compare cross_check 时，从 tolerance 的 level 字段读取级别。
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L0"},
        "float32": {"standard": "cross_check", "level": "L0"},
    }
