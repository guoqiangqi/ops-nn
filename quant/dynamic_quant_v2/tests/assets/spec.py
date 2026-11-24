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

"""dynamic_quant_v2 TestSpec：对称量化时 offset 输出无语义。

算子固定 3 个输出（y/scale/offset），对称量化（is_symmetrical=True）时 kernel
不写 offset（GM 里是 aclnn 层分配的未初始化内存），golden 只产出 y 与 scale。
custom compare 里对称时只比较 y 与 scale、跳过 offset；非对称时按 CSV 声明的
precision_tolerances/absolute_precision 对三个输出做 close 比较。
"""

import numpy as np


def _close(a, b, rtol, atol):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.allclose(a, b, rtol=rtol, atol=atol)


def _entry(ok, name):
    return {
        "pass": bool(ok),
        "precision": 100.0 if ok else 0.0,
        "error_info": None if ok else f"{name} mismatch",
    }


class DynamicQuantV2Spec:
    @staticmethod
    def compare(
        y,
        scale,
        offset,
        y_golden,
        scale_golden,
        offset_golden,
        compare_context=None,
        **kwargs,
    ):
        attrs = getattr(compare_context, "attributes", None) or {}
        is_sym = bool(attrs.get("is_symmetrical", False))

        rtol = 1e-3
        atol = 1e-3
        fields = getattr(compare_context, "csv_fields", None) or {}
        tol = fields.get("precision_tolerances")
        if isinstance(tol, str) and tol:
            try:
                rtol = float(tol.strip("()").split(",")[0])
            except (ValueError, IndexError):
                rtol = 1e-3

        results = [
            _entry(_close(y, y_golden, rtol, atol), "y"),
            _entry(_close(scale, scale_golden, rtol, atol), "scale"),
        ]
        if is_sym:
            results.append(
                {"pass": True, "precision": 100.0, "error_info": None}
            )  # offset 无语义，跳过
        else:
            results.append(_entry(_close(offset, offset_golden, rtol, atol), "offset"))
        return results


__spec__ = {"dynamic_quant_v2": "DynamicQuantV2Spec"}
