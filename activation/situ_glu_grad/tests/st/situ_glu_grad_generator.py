#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import random
from functools import reduce
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.configs.case_config import CaseConfig

MAX_ELEMENTS = 100_000_000
DIM_MIN = 1
DIM_MAX = 16384


@GENERATOR_REGISTRY.register("situ_glu_grad_gen")
class SituGluGradGen(CaseGenerator):
    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        grady_input = case_config.inputs[0]
        x_input = case_config.inputs[1]
        dim_input = case_config.inputs[2]

        ndim = len(x_input.shape)

        shape = [random.randint(DIM_MIN, DIM_MAX) for _ in range(ndim)]

        total = reduce(lambda a, b: a * b, shape, 1)
        while total > MAX_ELEMENTS and ndim > 1:
            max_idx = shape.index(max(shape))
            shape[max_idx] = max(DIM_MIN, shape[max_idx] // 2)
            total = reduce(lambda a, b: a * b, shape, 1)

        dim_val = random.randint(-ndim, ndim - 1)
        dim_pos = dim_val % ndim

        if shape[dim_pos] % 2 != 0:
            shape[dim_pos] = min(shape[dim_pos] + 1, DIM_MAX)

        x_input.shape = shape

        grady_shape = list(shape)
        grady_shape[dim_pos] = grady_shape[dim_pos] // 2
        grady_input.shape = grady_shape
        grady_input.dtype = x_input.dtype

        dim_input.range_values = [dim_val, dim_val]

        return case_config
