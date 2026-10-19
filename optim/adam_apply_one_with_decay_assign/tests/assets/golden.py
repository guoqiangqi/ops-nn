#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

from typing import ClassVar

import numpy as np

__golden__ = {
    "kernel": {
        "adam_apply_one_with_decay_assign": "adam_apply_one_with_decay_assign_golden"
    }
}


def adam_apply_one_with_decay_assign_golden(
    input0,
    input1,
    input2,
    input3,
    input4,
    mul0_x,
    mul1_x,
    mul2_x,
    mul3_x,
    mul4_x,
    add2_y,
    **kwargs,
):
    """
    Golden function for adam_apply_one_with_decay_assign.
    All the parameters (names and order) follow @adam_apply_one_with_decay_assign_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    input0_dtype = input0.dtype
    if input0_dtype.name in ("bfloat16", "float16"):
        input0 = input0.astype("float32")
        input1 = input1.astype("float32")
        input2 = input2.astype("float32")
        input3 = input3.astype("float32")
        input4 = input4.astype("float32")
        mul0_x = mul0_x.astype("float32")
        mul1_x = mul1_x.astype("float32")
        mul2_x = mul2_x.astype("float32")
        mul3_x = mul3_x.astype("float32")
        mul4_x = mul4_x.astype("float32")
        add2_y = add2_y.astype("float32")

    output0 = np.square(input0) * mul3_x + input1 * mul2_x
    output1 = input2 * mul0_x + input0 * mul1_x

    tmp = np.divide(output1, np.sqrt(output0) + add2_y)
    output2 = input3 - (tmp + input3 * mul4_x) * input4

    if input0_dtype.name in ("bfloat16", "float16"):
        return [
            output0.astype(input0_dtype, copy=False),
            output1.astype(input0_dtype, copy=False),
            output2.astype(input0_dtype, copy=False),
        ]
    else:
        return [output0, output1, output2]


# ----------------------------------------------------------------------------
# TestSpec 注册（纯新增，上方存量 __golden__ 注册与 golden 函数保持原样）。
#
# 补齐 third_party 独立第二参考：golden 走 numpy 路径，third_party 走 torch
# 原生算子组合路径，两侧实现来源独立，可用于交叉比对（cross_check）。
#
# tolerance 不另行声明：本算子 ST 用例 CSV 已通过 precision_tolerances 与
# absolute_precision 字段约定比对口径，此处不覆盖，避免改变既有精度判据。
# ----------------------------------------------------------------------------
__spec__ = {"adam_apply_one_with_decay_assign": "AdamApplyOneWithDecayAssignTestSpec"}


class _AdamApplyOneWithDecayAssignTorchCompose:
    """torch 原生算子组合实现的三方参考。

    与 numpy golden 来源独立：逐步调用 torch.square / torch.mul / torch.add /
    torch.sqrt / torch.div / torch.sub，对应 op_kernel/arch35 DAG 的算子序列。
    FLOAT16/BFLOAT16 输入提升到 FLOAT32 计算后回写，与 Kernel 内部行为一致。
    """

    def __call__(
        _instance,
        input0,
        input1,
        input2,
        input3,
        input4,
        mul0_x,
        mul1_x,
        mul2_x,
        mul3_x,
        mul4_x,
        add2_y,
        **kwargs,
    ):
        import torch

        del kwargs
        source_dtype = input0.dtype
        compute_dtype = (
            torch.float32
            if source_dtype in (torch.float16, torch.bfloat16)
            else source_dtype
        )

        x0 = input0.to(compute_dtype)
        x1 = input1.to(compute_dtype)
        x2 = input2.to(compute_dtype)
        x3 = input3.to(compute_dtype)
        lr = input4.to(compute_dtype)
        beta1 = mul0_x.to(compute_dtype)
        one_minus_beta1 = mul1_x.to(compute_dtype)
        beta2 = mul2_x.to(compute_dtype)
        one_minus_beta2 = mul3_x.to(compute_dtype)
        decay = mul4_x.to(compute_dtype)
        eps = add2_y.to(compute_dtype)

        # output0 = input0^2 * mul3_x + input1 * mul2_x
        out0 = torch.add(
            torch.mul(torch.square(x0), one_minus_beta2), torch.mul(x1, beta2)
        )
        # output1 = input2 * mul0_x + input0 * mul1_x
        out1 = torch.add(torch.mul(x2, beta1), torch.mul(x0, one_minus_beta1))
        # output2 = input3 - (output1 / (sqrt(output0) + add2_y) + input3 * mul4_x) * input4
        denom = torch.add(torch.sqrt(out0), eps)
        out2 = torch.sub(
            x3, torch.mul(torch.add(torch.div(out1, denom), torch.mul(x3, decay)), lr)
        )

        return [out0.to(source_dtype), out1.to(source_dtype), out2.to(source_dtype)]


class AdamApplyOneWithDecayAssignTestSpec:
    """AdamApplyOneWithDecayAssign 算子测试规范（kernel / GEIR 流程）。"""

    golden = staticmethod(adam_apply_one_with_decay_assign_golden)

    third_party: ClassVar[dict] = {"torch": _AdamApplyOneWithDecayAssignTorchCompose}
