#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.configs.results_config import TaskResult


@register("ascend_modulate_backward")
class ModulateBackward(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(ModulateBackward, self).__init__(task_result)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        grad_output = input_data.kwargs["grad_Output"]
        inp = input_data.kwargs["Input"]
        scale_optional = input_data.kwargs.get("scaleOptional", None)
        shift_optional = input_data.kwargs.get("shiftOptional", None)

        go = grad_output.float()
        inp_f = inp.float()

        has_scale = scale_optional is not None
        has_shift = shift_optional is not None

        if has_scale:
            sc = scale_optional.float()
            sc_b = sc.unsqueeze(1)
            grad_input = torch.mul(go, sc_b)
        else:
            grad_input = torch.clone(go)

        grad_scale = None
        if has_scale:
            elementwise = torch.mul(inp_f, go)
            grad_scale = torch.sum(elementwise.to(torch.float64), dim=1).to(
                torch.float32
            )

        grad_shift = None
        if has_shift:
            grad_shift = torch.sum(go.to(torch.float64), dim=1).to(torch.float32)

        orig_dtype = grad_output.dtype
        grad_input = grad_input.to(orig_dtype)
        if grad_scale is not None:
            grad_scale = grad_scale.to(orig_dtype)
        if grad_shift is not None:
            grad_shift = grad_shift.to(orig_dtype)

        outputs = [grad_input]
        if grad_scale is not None:
            outputs.append(grad_scale)
        if grad_shift is not None:
            outputs.append(grad_shift)
        return tuple(outputs)
