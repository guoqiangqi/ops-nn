#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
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


@register("aclnn_fast_gelu_backward_fp16")
class FastGeluBackwardApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        grad_output = input_data.kwargs["gradOutput"]
        x = input_data.kwargs["self"]
        output_dtype = x.dtype
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
            grad_output = grad_output.float()
        sigmoid = 1.0 / (torch.exp(-1.702 * x) + 1.0)
        derivative = (sigmoid - 1.0) * sigmoid
        derivative = derivative * x
        derivative = derivative * -1.702
        derivative = derivative + sigmoid
        return (grad_output * derivative).to(output_dtype)
