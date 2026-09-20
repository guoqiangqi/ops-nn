#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy


__spec__ = {"softplus_v2": "SoftplusV2TestSpec"}


class SoftplusV2TestSpec:
    @staticmethod
    def customize_inputs(x, **kwargs):
        if "special" in kwargs.get("testcase_name", ""):
            values = numpy.array(
                [numpy.inf, -numpy.inf, numpy.nan, 0.0, 1.0, -1.0], dtype=x.dtype
            )
            return (values.reshape(x.shape),)
        return (x,)

    @staticmethod
    def golden(x, beta=1.0, threshold=20.0, **kwargs):
        if beta == 0.0:
            signed_inf = numpy.copysign(numpy.float32(numpy.inf), numpy.float32(beta))
            return [numpy.full(x.shape, signed_inf, dtype=x.dtype)]

        x_fp32 = x.astype(numpy.float32)
        beta_fp32 = numpy.float32(beta)
        bx = beta_fp32 * x_fp32
        linear_mask = bx > numpy.float32(threshold)
        safe_bx = numpy.where(linear_mask, numpy.float32(0.0), bx)
        with numpy.errstate(over="ignore", invalid="ignore"):
            formula = numpy.float32(1.0) / beta_fp32 * numpy.log1p(numpy.exp(safe_bx))
        return [numpy.where(linear_mask, x_fp32, formula).astype(x.dtype)]

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
