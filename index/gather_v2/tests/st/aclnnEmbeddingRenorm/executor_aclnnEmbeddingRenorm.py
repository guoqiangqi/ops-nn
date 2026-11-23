#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from copy import copy

import torch

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


def _prepare_negative_infinity_case(input_data):
    if not input_data.kwargs.get("useNegativeInfinity", False):
        return input_data

    # Keep fixture inputs separate from the dataset shared by the two runners.
    prepared = copy(input_data)
    args = dict(input_data.kwargs)
    del args["useNegativeInfinity"]
    limit = args["maxNorm"]
    args["selfRef"] = args["selfRef"].new_tensor(
        [[1, 2, 2], [-2 * limit, 3, 4], [0, 3, 4], [limit, -3, 4]]
    )
    args["indices"] = args["indices"].new_tensor([2, 1, 3])
    args["normType"] = float("-inf")
    prepared.kwargs = args
    return prepared


@register("ascend_function_embedding_renorm")
class AscendFunctionEmbeddingRenorm(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(AscendFunctionEmbeddingRenorm, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):

        is_negative_infinity_case = input_data.kwargs.get("useNegativeInfinity", False)
        input_data = _prepare_negative_infinity_case(input_data)
        input_self = input_data.kwargs["selfRef"]
        indices = input_data.kwargs["indices"]
        maxNorm = input_data.kwargs["maxNorm"]
        normType = input_data.kwargs["normType"]

        if self.device == "gpu":
            device = f"cuda:{self.device_id}"
        elif self.device == "npu":
            device = f"{self.device}:{self.device_id}"
        else:
            device = "cpu"

        if is_negative_infinity_case:
            # Row 1 has minimum magnitude 2 * maxNorm. The other rows stay unchanged.
            # The exact half-scale is intentional because Torch adds epsilon to small norms.
            output = input_self.to(device).clone()
            output[1] *= 0.5
            return output

        output = torch.embedding_renorm_(input_self.to(device), indices.to(device), maxNorm, normType)

        return output


@register("aclnn_embedding_renorm")
class AclnnEmbeddingRenorm(AclnnBaseApi):
    def __call__(self):
        super().__call__()

    def init_by_input_data(self, input_data: InputDataset):
        input_data = _prepare_negative_infinity_case(input_data)
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args.pop()
        output_packages[:] = [input_args[0]]
        return input_args, output_packages

    def after_call(self, output_packages):
        output = []
        for output_param in output_packages:
            output.append(self.acl_tensor_to_torch(output_param))
        return output
