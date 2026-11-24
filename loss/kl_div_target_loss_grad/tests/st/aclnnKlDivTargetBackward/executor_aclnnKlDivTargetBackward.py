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
from torch.nn import functional as F

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


@register("aclnn_kl_div_target_backward")
class AclnnKlDivTargetBackwardApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device == "gpu":
            device = f"cuda:{self.device_id}"
        elif self.device == "npu":
            device = f"{self.device}:{self.device_id}"
        else:
            device = "cpu"

        reduction_map = {0: "none", 1: "mean", 2: "sum", 3: "batchmean"}

        grad_output = input_data.kwargs["grad_output"]
        input = input_data.kwargs["self"]
        target = input_data.kwargs["target"]
        log_target = input_data.kwargs["log_target"]
        reduction = reduction_map[input_data.kwargs["reduction"]]

        grad_output = grad_output.to(device)
        input = input.to(device)
        target = target.to(device)

        ori_grad_dtype = grad_output.dtype
        # cpu 侧是高精度标杆，统一用 float64 计算：fp32 下 F.kl_div 的反向在
        # exp(target)*(target-self+1) 的抵消点会与双精度融合基准相差 ~2^-12，
        # 超过小值域 2^-14 的绝对误差判据
        calc_dtype = torch.float64 if self.device == "cpu" else None
        if calc_dtype is not None:
            grad_output = grad_output.to(calc_dtype)
            input = input.to(calc_dtype)
            target = target.to(calc_dtype)

        target = target.detach().requires_grad_()

        loss = F.kl_div(input, target, reduction=reduction, log_target=log_target)

        # 适配 grad_output shape
        if reduction == "none":
            grad = grad_output.expand_as(loss)
        else:
            grad = grad_output.reshape(loss.shape)

        loss.backward(grad)
        output = target.grad

        if calc_dtype is not None:
            output = output.to(ori_grad_dtype)

        return output
