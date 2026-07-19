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

import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


@register("torch_nonzero_with_value")
class NonZeroWithValue(BaseApi):
    """竞品算子拼接 golden(见 02_design.md §9):

    - coords: torch.nonzero(x) -> [N, 2] 点主序,转置成坐标主序 [2, N](行平面在前/列平面在后)。
    - value: x[x != 0](与 torch.nonzero 同序,行主序)。
    - count: torch.nonzero(x).shape[0]。

    输出静态 max-size,有效长度由 count 给出;此处返回有效段供逐位比对。
    """

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["x"]
        coords = torch.nonzero(x)                     # [N, 2] 点主序
        index = coords.t().contiguous().flatten()     # [2*N] 坐标主序展平
        value = x[x != 0]                             # [N] 非零值(行主序)
        count = torch.tensor([coords.shape[0]], dtype=torch.int32)
        return value.contiguous(), index.to(torch.int32), count
