#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Golden for aclnnBatchNormElemt (arch35 TTK cases).

公式（与 docs/aclnnBatchNormElemt.md 一致）：y = (x - mean) * invstd * weight + bias，
invstd 直接作为乘子参与计算（含负值符号）；eps 为兼容保留参数，不参与计算。

不声明 third_party 三方标杆：主流框架同名算子无 CPU 实现（dispatcher 报
NotImplementedError）、拒绝 fp16/bf16 统计量（本算子为超集兼容）且在部分版本被移除，
无法覆盖本用例集，采用 stat_rel_err 两方对比（golden vs NPU）。
"""

import numpy as np

__spec__ = {
    "aclnnBatchNormElemt": "BatchNormElemtAclnnSpec",
}

_TOLERANCE = {
    "float32": {"standard": "stat_rel_err"},
    "float16": {"standard": "stat_rel_err"},
    "bfloat16": {"standard": "stat_rel_err"},
}


def _channel_view(x, fmt):
    """按存储格式返回统计量广播形状：NDHWC/NHWC 通道在末维（一维广播），其余在 dim1。"""
    if fmt in ("NDHWC", "NHWC"):
        return [-1]
    return [1, -1] + [1] * (x.ndim - 2)


class BatchNormElemtAclnnSpec:
    """按 CSV api_name "aclnnBatchNormElemt" 注册，参数名与
    aclnnBatchNormElemtGetWorkspaceSize 一致（weight/bias 可选）。"""

    @staticmethod
    def golden(input, weight=None, bias=None, mean=None, invstd=None, eps=1e-5, **kwargs):
        x = np.asarray(input)
        fmts = kwargs.get("input_formats") or ()
        view = _channel_view(x, fmts[0] if fmts else None)

        m = np.asarray(mean, dtype=np.float64).reshape(view)
        s = np.asarray(invstd, dtype=np.float64).reshape(view)
        w = np.asarray(weight, dtype=np.float64).reshape(view) if weight is not None else 1.0
        b = np.asarray(bias, dtype=np.float64).reshape(view) if bias is not None else 0.0
        y = (x.astype(np.float64) - m) * s * w + b
        return [y.astype(x.dtype)]

    tolerance = _TOLERANCE
