#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult

from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


@register("ascend_function_repeat_interleave_with_dim_non_contiguous")
class AscendFunctionRepeatInterleaveWithDimNonContiguousApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super().__init__(task_result)
        OpsDataset.change_flag = None

    @staticmethod
    def make_view(x: torch.Tensor, view_type: int) -> torch.Tensor:
        """json 中的 self 形状为基础(base)张量形状, 这里按 viewType 构造非连续视图"""
        if view_type == 0:
            # 2D 转置: view strides = (1, M), dim0 连续 dim1 非连续
            return x.t()
        if view_type == 1:
            # 2D 列切片: view strides = (N, 2), dim1 非连续(跳取)
            return x[:, ::2]
        if view_type == 2:
            # 3D permute(2,0,1): view strides = (1, QR, R), dim0 连续 dim1/dim2 非连续
            return x.permute(2, 0, 1)
        if view_type == 3:
            # 3D 行列跳取 base[::2, :, ::3]: dim1/dim2 同时非连续
            return x[::2, :, ::3]
        if view_type == 4:
            # 1D 跳取 base[::2]
            return x[::2]
        return x

    @staticmethod
    def make_repeats(repeats: torch.Tensor, repeat_type: int) -> torch.Tensor:
        """按 repeatType 构造里程计边界用例的 repeats 模式"""
        if repeat_type == 1:
            # 全 1: 每个输出元素都换行(最大换行频率)
            return torch.ones_like(repeats)
        if repeat_type == 2 and repeats.numel() >= 3:
            # 首/中/尾零: rep=0 空行 + prefix 二分跳过
            r = repeats.clone()
            r[0] = 0
            r[r.numel() // 2] = 0
            r[-1] = 0
            return r
        if repeat_type == 3 and repeats.numel() >= 1:
            # 首行巨量 + 其余全零: wrap 复位/firstRow 关键路径
            r = torch.zeros_like(repeats)
            r[0] = 57
            return r
        return repeats

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = self.make_view(input_data.kwargs["self"], input_data.kwargs["viewType"])
        repeats = self.make_repeats(
            input_data.kwargs["repeats"], input_data.kwargs.get("repeatType", 0)
        )
        output = torch.repeat_interleave(x, repeats, input_data.kwargs["dim"])
        return output

    def init_by_input_data(self, input_data: InputDataset):
        x = self.make_view(
            input_data.kwargs["self"].cpu(), input_data.kwargs["viewType"]
        )
        repeats = self.make_repeats(
            input_data.kwargs["repeats"].cpu(), input_data.kwargs.get("repeatType", 0)
        )
        output = torch.repeat_interleave(x, repeats, input_data.kwargs["dim"])
        input_data.kwargs["outputSize"] = output.shape[input_data.kwargs["dim"]]

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnRepeatInterleaveWithDimGetWorkspaceSize(const aclTensor* self, const aclTensor* repeats, int64_t dim, int64_t outputSize, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)"
