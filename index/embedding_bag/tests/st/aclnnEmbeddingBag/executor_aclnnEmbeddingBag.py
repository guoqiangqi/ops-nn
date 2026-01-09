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


@register("ascend_function_embedding_bag")
class AsceneEmbeddingBagApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(AsceneEmbeddingBagApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None
        self.mode = None
        self.offsets = []
        self.indices_shape = []
        self.per_sample_weights = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):

        output = torch.ops.aten._embedding_bag(weight=input_data.kwargs["weight"],
                                            indices=input_data.kwargs["indices"],
                                            offsets=input_data.kwargs["offsets"],
                                            scale_grad_by_freq=input_data.kwargs["scaleGradByFreq"],
                                            mode=input_data.kwargs["mode"],
                                            sparse=input_data.kwargs["sparse"],
                                            per_sample_weights=input_data.kwargs["perSampleWeights"],
                                            include_last_offset=input_data.kwargs["includeLastOffset"],
                                            padding_idx=input_data.kwargs["paddingIdx"])
        y = output[0]
        offset2bag = output[1]
        bagsize = output[2]
        maxindices = output[3]
        return y, offset2bag, bagsize, maxindices

    def init_by_input_data(self, input_data: InputDataset):

        cat_tensor = torch.tensor([0])
        if self.device == "pyaclnn":
            cat_tensor = cat_tensor.npu()

        mode = input_data.kwargs["mode"]
        if mode != 0:
            input_data.kwargs["perSampleWeights"] = None

        input_data.kwargs["includeLastOffset"] = False
        padding_idx = input_data.kwargs["paddingIdx"]
        if padding_idx < 0:
            input_data.kwargs["paddingIdx"] = 20000

        self.indices_shape = input_data.kwargs["indices"].shape
        if input_data.kwargs["indices"].dtype in [torch.uint8, torch.int8, torch.int16]:
            input_data.kwargs["indices"] = input_data.kwargs["indices"].to(torch.int32)
        input_data.kwargs["offsets"] = torch.unique(torch.cat((input_data.kwargs["offsets"].cpu(), cat_tensor.cpu())),
                                                    sorted=True).to(input_data.kwargs["offsets"].dtype)
        if self.device == "pyaclnn":
            input_data.kwargs["offsets"] = input_data.kwargs["offsets"].npu()
