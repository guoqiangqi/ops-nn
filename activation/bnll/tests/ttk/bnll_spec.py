#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it under CANN Open Software
# License Agreement Version 2.0 (the "License"). You may not use this file except
# in compliance with the License. You may obtain a copy of the License at:
#
#     https://www.huaweicloud.com/declare/detail/1015.html
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# ----------------------------------------------------------------------------
"""BNLL TTK TestSpec: independent oracle strictly following spec.yaml.

Oracle: numpy float64 stable formula y = max(x, 0) + log1p(exp(-|x|)),
narrowed back to the input dtype at the end (round-to-nearest-even, aligned
with the kernel CAST_ROUND output). Exceptional-value semantics: NaN -> NaN,
+Inf -> +Inf, -Inf -> +0, +/-0 -> log(2). Tolerances follow spec.yaml
finite_value_tolerance: float16 rtol/atol 0.003, float32 rtol/atol 0.001
(injected via CSV precision_tolerances/absolute_precision with --compare close).
"""

import numpy as np

__spec__ = {"bnll": "BnllTestSpec"}


class BnllTestSpec:
    @staticmethod
    def customize_inputs(x, **kwargs):
        name = kwargs.get("testcase_name", "")
        if "special" in name:
            values = np.array(
                [
                    np.nan, np.inf, -np.inf, 0.0, -0.0,
                    1.0, -1.0, 1.0e-3, -1.0e-3,
                    10.0, -10.0, 100.0, -100.0,
                ],
                dtype=np.float32,
            )
            filled = np.resize(values, x.shape).astype(x.dtype)
            return (filled,)
        return (x,)

    @staticmethod
    def golden(x, **kwargs):
        x64 = x.astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            y = np.maximum(x64, np.float64(0.0)) + np.log1p(np.exp(-np.abs(x64)))
        return [y.astype(x.dtype)]

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
