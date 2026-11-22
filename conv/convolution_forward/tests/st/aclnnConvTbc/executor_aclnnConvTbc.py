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
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat, TensorPtr
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


def HNC_2_NCH(tensor):
    tensor = tensor.transpose(0, 1)
    tensor = tensor.transpose(1, 2)
    return tensor


def KCiCo_2_CoCiK(tensor):
    tensor = tensor.transpose(0, 2)
    return tensor


def NCH_2_HNC(tensor):
    tensor = tensor.transpose(0, 2)
    tensor = tensor.transpose(1, 2)
    return tensor


def _resolve_api(api_name: str):
    if not isinstance(api_name, str) or not api_name:
        raise ValueError(f"Invalid api_name: {api_name!r}")
    parts = api_name.split(".")
    if any(not part.isidentifier() for part in parts):
        raise ValueError(f"Unsafe api_name: {api_name!r}")
    if parts[0] != "torch":
        raise ValueError(f"Unsupported api_name root: {parts[0]!r}")
    obj = torch
    for attr in parts[1:]:
        if attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute in api_name: {api_name!r}")
        obj = getattr(obj, attr)
    if not callable(obj):
        raise ValueError(f"Resolved api_name is not callable: {api_name!r}")
    return obj


@register("golden_convtbc")
class ConvTbcGolden(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(ConvTbcGolden, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        output = None
        input_data.kwargs["self"] = HNC_2_NCH(input_data.kwargs["self"])
        input_data.kwargs["weight"] = KCiCo_2_CoCiK(input_data.kwargs["weight"])

        if self.device == "cpu":
            output = _resolve_api(self.api_name)(
                input_data.kwargs["self"].to(torch.float32),
                input_data.kwargs["weight"].to(torch.float32),
                input_data.kwargs["bias"].to(torch.float32),
                padding=input_data.kwargs["pad"],
            )

        return NCH_2_HNC(output.cpu()).to(input_data.kwargs["self"].dtype)


@register("aclnn_convTbc")
class exec_convTbc(AclnnBaseApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        return AclFormat.ACL_FORMAT_NCL

    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)
        if sum(input_args[2].pytensor.shape) == 0:
            input_args[2] = TensorPtr()
        input_args[4], input_args[5] = input_args[5], input_args[4]
        output_packages[:] = [input_args[4]]
        return input_args, output_packages
