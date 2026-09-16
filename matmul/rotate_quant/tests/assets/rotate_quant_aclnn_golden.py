#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
rotate_quant aclnn golden 实现。

aclnn 接口参数名使用 camelCase（与 C API 一致），golden 委托 kernel golden 的 compute 函数。
"""

import os
import sys


sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)
sys.path.insert(0, os.path.dirname(__file__))

import numeric_ulp  # noqa: E402
import rotate_quant_golden as _kernel  # noqa: E402

compute_rotate_mx = _kernel.compute_rotate_mx
numeric_ulp_compare = numeric_ulp.numeric_ulp_compare

_DTYPE_TO_MX = {
    "float4_e2m1": "float4_e2m1",
    "float4": "float4_e2m1",
    "float8_e4m3fn": "float8_e4m3fn",
    "float8_e5m2": "float8_e5m2",
}


class AclnnRotateQuantTestSpec:
    """aclnnRotateQuant golden。参数名与 C API 一致。"""

    @staticmethod
    def compare(*outputs, **kwargs):
        n = len(outputs) // 2
        results = []
        for i in range(n):
            r = numeric_ulp_compare(outputs[i], outputs[n + i])
            results.append(r)
        return results

    @staticmethod
    def golden(
        x,
        rotation,
        alpha=None,
        axis=-1,
        roundMode="rint",
        scaleAlg=0,
        dstTypeMax=0.0,
        trans=False,
        yOut=None,
        scaleOut=None,
        **kwargs,
    ):
        out_dtype_str = None
        for dt in kwargs.get("tensor_dtypes", ()) or ():
            dt_low = str(dt).split(".")[-1].lower()
            if dt_low in ("float4_e2m1", "float4", "float8_e4m3fn", "float8_e5m2"):
                out_dtype_str = dt_low
                break
        mx_ele_dtype = _DTYPE_TO_MX.get(out_dtype_str, "float4_e2m1")
        return compute_rotate_mx(
            x,
            rotation,
            alpha=alpha,
            mx_ele_dtype=mx_ele_dtype,
            round_mode=str(roundMode) if roundMode is not None else "rint",
            scale_alg=int(scaleAlg) if scaleAlg is not None else 0,
            dst_type_max=float(dstTypeMax) if dstTypeMax is not None else 0.0,
        )


__spec__ = {
    "aclnnRotateQuant": "AclnnRotateQuantTestSpec",
}
