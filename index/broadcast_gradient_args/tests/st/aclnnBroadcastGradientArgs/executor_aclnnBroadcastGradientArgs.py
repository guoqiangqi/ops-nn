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


@register("ascend_method_broadcast_gradient_args")
class MethodBroadcastGradientArgs(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        import numpy as np

        x1 = input_data.kwargs["x1"].numpy()
        x2 = input_data.kwargs["x2"].numpy()

        n1, n2 = len(x1), len(x2)
        n = max(n1, n2)
        if n1 < n:
            x1 = np.concatenate([np.ones(n - n1, dtype=x1.dtype), x1])
        if n2 < n:
            x2 = np.concatenate([np.ones(n - n2, dtype=x2.dtype), x2])
        y1 = np.where((x1 == 1) & (x2 != 1))[0].astype(x1.dtype)
        y2 = np.where((x2 == 1) & (x1 != 1))[0].astype(x2.dtype)

        return torch.from_numpy(y1), torch.from_numpy(y2)
