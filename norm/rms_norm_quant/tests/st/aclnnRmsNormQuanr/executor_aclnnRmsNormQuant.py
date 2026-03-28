# Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.

import torch
import numpy as np
import os
import torch_npu
import sys

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi

@register("function_rms_norm_quant")
class RmsNormQuant(BaseApi):
    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnRmsNormQuantGetWorkspaceSize( \
            const aclTensor *x, \
            const aclTensor *gamma, \
            const aclTensor *beta, \
            const aclTensor *scale, \
            const aclTensor *offset, \
            double epsilon, \
            aclTensor* y, \
            uint64_t* workspaceSize, \
            aclOpExecutor** executor)"

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["x"]
        beta = input_data.kwargs["beta"]
        gamma = input_data.kwargs["gamma"]
        scale = input_data.kwargs["scale"]
        offset = input_data.kwargs["offset"]

        output_data = npu_add_rms_norm_quant_golden(self, x, beta, gamma, scale, offset)

        return output_data

def npu_add_rms_norm_quant_golden(self, x, beta, gamma, scale,
                                offset, epsilon=1e-06):
    x_fp32 = x.float()
    input_gamma_fp32 = gamma.float()
    input_beta_fp32 = beta.float()
    tensor_scales = scale.float()
    offset = offset.float()
    ori_shape = x.shape

    len_shape_x = len(x_fp32.shape)
    len_shape_gamma = len(gamma.shape)
    axis = len_shape_x - len_shape_gamma
    variance = torch.mean(torch.pow(x_fp32, 2), axis=-1, keepdims=True)
    std = torch.sqrt(variance + epsilon)
    rstd = 1 / std
    result_mid = x_fp32 * rstd
    y_array = result_mid * input_gamma_fp32 + input_beta_fp32
    y = y_array.type(torch.float32)
    y1 = torch.quantize_per_tensor(y, tensor_scales, offset, torch.qint8)
    y1_np = y1.int_repr().detach().clone().cpu().numpy()
    return torch.tensor(y1_np).type(torch.float16).type(torch.int8).reshape(ori_shape)


@register("aclnn_function_rmsnormquant")
class AclnnRmsNormQuant(AclnnBaseApi):
    def after_call(self, output_packages):
        output = []
        y1 = self.acl_tensor_to_torch(output_packages[0])
        output.append(y1)
        return output
