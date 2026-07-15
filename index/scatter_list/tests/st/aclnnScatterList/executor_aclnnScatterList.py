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
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


@register("function_scatter_for_aclnn_scatter_list")
class FunctionScatterListApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        var = input_data.kwargs["var"]
        indice = input_data.kwargs["indice"]
        updates = input_data.kwargs["updates"]
        mask = input_data.kwargs["mask"]
        axis = input_data.kwargs["axis"]
        result = []
        for i in range(len(var)):
            result.append(var[i].clone())
        var_dim = result[0].dim()
        axis = axis if axis >= 0 else axis + var_dim
        if indice.dim() == 0:
            for i in range(len(var)):
                if mask is not None and i < len(mask) and mask[i].item() == 0:
                    continue
                src = updates[i]
                length = min(src.size(axis), result[i].size(axis))
                slices_src = [slice(None)] * src.dim()
                slices_src[axis] = slice(0, length)
                slices_dst = [slice(None)] * result[i].dim()
                slices_dst[axis] = slice(0, length)
                result[i][tuple(slices_dst)] = src[tuple(slices_src)]
        elif indice.dim() == 1:
            for i in range(indice.size(0)):
                if mask is not None and i < len(mask) and mask[i].item() == 0:
                    continue
                idx = indice[i].item()
                src = updates[i]
                slices = [slice(None)] * src.dim()
                slices[axis] = slice(0, min(src.size(axis), result[i].size(axis) - idx))
                result[i][tuple(slices)] = src[tuple(slices)]
        elif indice.dim() == 2:
            for i in range(indice.size(0)):
                if mask is not None and i < len(mask) and mask[i].item() == 0:
                    continue
                start = indice[i, 0].item()
                length = indice[i, 1].item()
                src = updates[i]
                length = min(length, result[i].size(axis) - start, src.size(axis))
                slices_src = [slice(None)] * src.dim()
                slices_src[axis] = slice(0, length)
                slices_dst = [slice(None)] * result[i].dim()
                slices_dst[axis] = slice(start, start + length)
                result[i][tuple(slices_dst)] = src[tuple(slices_src)]
        return result


@register("aclnn_scatter_list")
class ScatterListAclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        self.task_result.output_info_list = [self.task_result.output_info_list]
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args.pop()
        output_packages[:] = [input_args[0]]
        return input_args, output_packages

    def __call__(self):
        super().__call__()

    def after_call(self, output_packages):
        output = []
        for output_package in output_packages:
            output.append(self.acl_tensorlist_to_torch(output_package))
        return output
        
