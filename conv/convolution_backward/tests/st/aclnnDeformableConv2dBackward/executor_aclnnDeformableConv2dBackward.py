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
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat

@register("golden_deformable_conv2d_backward")
class AscendDeformableConv2dBackwardInputApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(AscendDeformableConv2dBackwardInputApi, self).__init__(task_result)
        self.format = None

    def init_by_input_data(self, input_data: InputDataset):
        self.format = input_data.kwargs["format"]

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        grad_input, grad_weight, grad_bias, grad_offset = torch.ops.aten.deformable_conv2d_backward(
            input_data.kwargs["gradOutput"].to(torch.float32),
            input_data.kwargs["input"].to(torch.float32),
            input_data.kwargs["offset_out"].to(torch.float32),
            input_data.kwargs["weight"].to(torch.float32),
            input_data.kwargs["offset"].to(torch.float32),
            groups=input_data.kwargs["groups"],
            deformable_groups=input_data.kwargs["deformable_groups"],
            modulated=input_data.kwargs["modulated"],
            kernel_size=input_data.kwargs["kernel_size"],
            stride=input_data.kwargs["stride"],
            padding=input_data.kwargs["padding"],
            dilation=input_data.kwargs["dilation"],
            mask=None
        )
        
        if grad_input != None:
            grad_input = grad_input.to(input_data.kwargs["gradOutput"].dtype)
        if grad_weight != None:
            grad_weight = grad_weight.to(input_data.kwargs["gradOutput"].dtype)
        if grad_bias != None:
            grad_bias = grad_bias.to(input_data.kwargs["gradOutput"].dtype)
        if grad_offset != None:
            grad_offset = grad_offset.to(input_data.kwargs["gradOutput"].dtype)
        
        return grad_input, grad_weight, grad_bias, grad_offset

    def get_format(self, input_data: InputDataset, index=None, name=None):
        """
        :param input_data: 参数列表
        :param index: 参数位置
        :param name: 参数名字
        :return:
        format at this index or name
        """
        if input_data.kwargs["format"] == "NCHW":
            return AclFormat.ACL_FORMAT_NCHW
        elif input_data.kwargs["format"] == "ND":
            return AclFormat.ACL_FORMAT_ND

@register("aclnn_deformable_conv2d_backward")
class aclnnAscendDeformableConv2dBackwardInputApi(AclnnBaseApi):
    def __init__(self, task_result: TaskResult, backend):
        super(aclnnAscendDeformableConv2dBackwardInputApi, self).__init__(task_result, backend)
        self.input = None

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        import ctypes
        input_args[5] = ctypes.c_int(input_data.kwargs["groups"])
        input_args[6] = ctypes.c_int(input_data.kwargs["deformable_groups"])
        self.input = input_data
        return input_args, output_packages
    
    def after_call(self, output_packages):
        grad_input, grad_weight, grad_bias, grad_offset = super().after_call(output_packages)
        return grad_input, grad_weight, grad_bias, grad_offset

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnDeformableConv2dBackwardGetWorkspaceSize(const aclTensor *input_ori, \
            const aclTensor *grad_output_ori, const aclTensor *offset_out_ori, \
            const aclTensor *weight_ori, const aclTensor *offset_ori, \
            int64_t groups, int64_t deformable_groups, bool modulated, \
            const aclIntArray *kernel_size, const aclIntArray *stride, \
            const aclIntArray *padding, const aclIntArray *dilation, \
            aclTensor *gradInput, aclTensor *gradWeight, aclTensor *gradBias, \
            aclTensor *gradOffset, uint64_t* workspaceSize, aclOpExecutor** executor)"