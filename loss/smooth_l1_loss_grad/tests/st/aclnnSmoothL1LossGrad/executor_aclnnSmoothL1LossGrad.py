#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


def cal_smooth_l1_loss_grad(predict, label, dout, sigma):
    diff = predict - label
    c = torch.clamp(diff, -sigma, sigma)
    s = c * (1.0 / sigma)
    gradient = s * dout
    return gradient


@register("ascend_aclnn_smooth_l1_loss_grad")
class MethodAclnnSmoothL1LossGradApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(MethodAclnnSmoothL1LossGradApi, self).__init__(task_result)
        OpsDataset.seed_everything()

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        self.predict_ = input_data.kwargs["predict"]
        self.label_ = input_data.kwargs["label"]
        self.dout_ = input_data.kwargs["gradOutput"]
        self.sigma_ = input_data.kwargs["sigma"]

        output_data = cal_smooth_l1_loss_grad(
            self.predict_, self.label_, self.dout_, self.sigma_
        )
        return output_data
