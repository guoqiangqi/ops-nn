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

"""TTK kernel 模式自定义 golden：foreach_addcmul_list。

编写依据：docs/aclnnForeachAddcmulList.md「功能说明 / 计算公式」节：
    y_i = x1_i + scalars * x2_i * x3_i   (i = 0 .. n-1)

输入顺序（与 CSV input_shapes 一致）：x1, x2, x3, scalars
输出顺序（与 CSV output_dtypes 一致）：y

说明：shape_mapping 将每个张量列表映射为单张量（列表长度 1），scalars 为
shape [1] 的单元素张量，对应 totalTensorCount_ == 1。golden 直接对单张量计算。

计算实现改用竞品 torch._foreach_*（红线 R3：golden 只能是竞品接口实现或竞品算子
拼接实现，禁 numpy 纯公式），numpy 仅保留 I/O 与 dtype 转换；浮点在 fp32 中间量、
整型在 int64 中间量按原结合次序计算，与算子的计算精度一致。
"""

import numpy as np
import torch

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:
    _bf16 = None


def _per_tensor_dtypes(od):
    """把 output_dtypes 拍平成 per-tensor 列表。

    TTK 归一化后，TensorList 输出的 output_dtypes 是"按输出分组"的嵌套形式
    (( 'float32', ... ) ,)；单 tensor 输出则是扁平的。老用例集写成扁平 N 项，
    当前 TTK 会以 CASE_FIELD_AMBIGUOUS 拒收。两种形式都要能收，否则
    output_dtypes[i] 取到的是元组，np.dtype(tuple) 直接抛 GOLDEN_FAILURE。
    """
    if od is None:
        return None
    flat = []
    for e in od:
        if isinstance(e, (tuple, list)):
            flat.extend(e)
        else:
            flat.append(e)
    return flat


def _to_fp32(a):
    """bf16 按 |V2 原始字节传入时先 view 回 bf16(torch 不收 bf16), 再升 fp32 计算。

    用 fp32 而不是 fp64：算子在 fp32 上算(arch35 DAG 的计算类型 U = float)，golden 抬到
    fp64 会得出算子不会产出的中间量。"""
    a = np.asarray(a)
    if a.dtype.kind == "V" and _bf16 is not None:
        a = a.view(_bf16)
    return a.astype(np.float32)


def __golden_foreach_addcmul_list(x1_list, x2_list, x3_list, scalars, **kwargs):
    output_dtypes = _per_tensor_dtypes(kwargs.get("output_dtypes"))
    # 保留 scalars 原始 dtype：整数分支要用精确的整数标量，先过一道 float32 会把
    # 超过 2^24 的 int32 抹掉低位（1564714939 -> 1564714880），使整个整数结果偏掉。
    scalars_raw = np.asarray(scalars).reshape(-1)
    scalars_arr = scalars_raw.astype(np.float32)
    results = []
    for i, (a, b, c) in enumerate(zip(x1_list, x2_list, x3_list)):
        if output_dtypes is not None and i < len(output_dtypes):
            od = output_dtypes[i]
            target = od[0] if isinstance(od, (tuple, list)) else str(od)
        else:
            target = str(np.asarray(a).dtype)
        s = scalars_arr[i] if i < scalars_arr.size else scalars_arr[-1]
        if target != "bfloat16" and np.issubdtype(np.dtype(target), np.integer):
            dt = np.dtype(target)
            narrow = torch.from_numpy(np.empty(0, dtype=dt)).dtype
            a_i = torch.from_numpy(np.asarray(a).astype(dt)).to(torch.int64)
            b_i = torch.from_numpy(np.asarray(b).astype(dt)).to(torch.int64)
            c_i = torch.from_numpy(np.asarray(c).astype(dt)).to(torch.int64)
            s_raw = scalars_raw[i] if i < scalars_raw.size else scalars_raw[-1]
            s_i = int(np.asarray(s_raw).astype(dt))
            prod = torch._foreach_mul(torch._foreach_mul([b_i], s_i), [c_i])
            y = torch._foreach_add([a_i], prod)[0].to(narrow).numpy()
        else:
            # 浮点路径在 fp32 中间量算,对齐算子的计算精度,再 cast 回目标 dtype。
            ta = torch.from_numpy(_to_fp32(a))
            tb = torch.from_numpy(_to_fp32(b))
            tc = torch.from_numpy(_to_fp32(c))
            ts = torch.from_numpy(np.asarray([s], dtype=np.float32))[0]
            prod = torch._foreach_mul(torch._foreach_mul([tb], ts), [tc])
            out = torch._foreach_add([ta], prod)[0].numpy()
            if target == "bfloat16":
                y = out.astype(_bf16) if _bf16 is not None else out.astype(np.float32)
            else:
                y = out.astype(target)
        results.append(y)
    return results


__golden__ = {"kernel": {"foreach_addcmul_list": "__golden_foreach_addcmul_list"}}
