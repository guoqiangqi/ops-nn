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

import numpy as np

__golden__ = {"kernel": {"l2_loss": "l2_loss_golden"}}

# 低精度输入在片上提升到 float32 后计算，golden 对齐该行为。
# 依据 op_kernel/l2_loss.cpp 的 PromoteType = GetPromoteType<DTYPE_X>::T，
# 以及 op_kernel/arch35/l2_loss_dag.h：Muls/Mul/ReduceSum 均在 PromoteType 域内完成后再 Cast 回原 dtype。
PROMOTE_DTYPES = ("float16", "bfloat16")


def l2_loss_golden(x, *, output_dtypes=None, **kwargs):
    """
    Golden function for l2_loss.
    All the parameters (names and order) follow @l2_loss_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        list: 单元素列表，元素为 0 维标量输出 y
    """
    out_dtype = np.dtype(kwargs.get("output_dtypes", output_dtypes)[0])

    # float16/bfloat16 提升到 float32 做乘法与累加，最后回写为输出 dtype
    compute_dtype = (
        np.dtype(np.float32) if out_dtype.name in PROMOTE_DTYPES else out_dtype
    )
    in_data = x.astype(compute_dtype)

    # 先乘 1/sqrt(2) 再平方求和，数学上等价于 0.5 * sum(x^2)，与 kernel 实现一致（规避平方中间溢出）
    in_data = in_data * compute_dtype.type(1 / (2**0.5))
    in_data = in_data * in_data
    reduce_axis = tuple(range(x.ndim))
    res = np.sum(in_data, reduce_axis)

    # np.sum 在全轴归约时返回 numpy 标量，显式转为 0 维 ndarray，
    # 与算子 0 维标量输出契约一致（否则 TTK 会按 numpy 标量包装为 shape (1,)）
    res = np.asarray(res, dtype=out_dtype)

    # TTK 插件规范要求 golden 返回列表，每个输出一个元素（单输出亦如此）
    return [res]
