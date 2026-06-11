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
#

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi


def logsigmoid_backward_reference(input_data: InputDataset):
    grad_output = input_data.kwargs["gradOutput"]
    self_tensor = input_data.kwargs["self"]
    t = torch.exp(-torch.abs(self_tensor))
    s = torch.where(self_tensor < 0, torch.ones_like(self_tensor), t)
    return grad_output * s / (1 + t)


@register("ascend_aclnn_log_sigmoid_backward")
class TorchLogSigmoidBackward(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        return logsigmoid_backward_reference(input_data)


@register("aclnn_log_sigmoid_backward")
class TorchLogSigmoidBackwardAclnn(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        if "buffer" not in input_data.kwargs:
            input_data.kwargs["buffer"] = torch.zeros_like(input_data.kwargs["self"])
        return super().init_by_input_data(input_data)
