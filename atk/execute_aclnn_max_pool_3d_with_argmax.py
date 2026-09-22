# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr
import numpy as np


@register("pyaclnn_aclnn_max_pool_3d_with_arg_max")
class PyaclnnMaxPool3DWithArgmaxApi(AclnnBaseApi):

    def init_by_input_data(self, input_data: InputDataset):
        input_args = []  # 算子的入参列表
        output_packages = []  # 算子的出参数据包列表
        self.input_dtype = None
        for i, arg in enumerate(input_data.args):
            data = self.backend.convert_input_data(arg, index=i)
            input_args.extend(data)
        for name, kwarg in input_data.kwargs.items():
            data = self.backend.convert_input_data(kwarg, name=name)
            input_args.extend(data)
        for index, output_data in enumerate(self.task_result.output_info_list):
            output = self.backend.convert_output_data(output_data, index)
            output_packages.extend(output)  # 保存完整AclTensorStruct结构
        # 将算子输出tensor追加到输入参数
        input_args.extend(output_packages)
        return input_args, output_packages

    def after_call(self, output_packages):
        output = []
        for output_package in output_packages:
            output.append(self.acl_tensor_to_torch(output_package))
        return output


@register("pyaclnn_aclnn_max_pool_3d_with_arg_max_Abnormal")
class PyaclnnMaxPool3DWithArgmaxApi(AclnnBaseApi):

    def init_by_input_data(self, input_data: InputDataset):
        input_args = []  # 算子的入参列表
        output_packages = []  # 算子的出参数据包列表
        self.input_dtype = None
        if input_data.kwargs['kernelSize'] == [5, 2, 10]:
            input_data.kwargs['kernelSize'] = [0, 2, 10]
        if 20 in input_data.kwargs['self'].shape:
            input_data.kwargs['self'] = input_data.kwargs['self'].unsqueeze(-1)
        if input_data.kwargs['padding'] == [3, 2, 1]:
            input_data.kwargs['padding'] = [2, 1]
        for i, arg in enumerate(input_data.args):
            data = self.backend.convert_input_data(arg, index=i)
            input_args.extend(data)
        for name, kwarg in input_data.kwargs.items():
            data = self.backend.convert_input_data(kwarg, name=name)
            input_args.extend(data)
        for index, output_data in enumerate(self.task_result.output_info_list):
            output = self.backend.convert_output_data(output_data, index)
            output_packages.extend(output)  # 保存完整AclTensorStruct结构
        # 将算子输出tensor追加到输入参数
        input_args.extend(output_packages)
        return input_args, output_packages

    def after_call(self, output_packages):
        output = []
        for output_package in output_packages:
            output.append(self.acl_tensor_to_torch(output_package))
        return output



@register("ascend_method_torch_nn_MaxPool3D")
class MethodTorchNnMaxPool3DWithArgmaxApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(MethodTorchNnMaxPool3DWithArgmaxApi, self).__init__(task_result)
        OpsDataset.seed_everything()

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device == 'cpu':
            x = input_data.kwargs["self"]
            kernelSize = input_data.kwargs["kernelSize"]
            stride = input_data.kwargs["stride"]
            if not input_data.kwargs.get("padding"):
                padding = input_data.kwargs["kernelSize"]
            else:
                padding = input_data.kwargs["padding"]
            dilation = input_data.kwargs["dilation"]
            ceilMode = input_data.kwargs["ceilMode"]
            m = torch.nn.MaxPool3d(kernel_size=kernelSize, stride=stride, padding=padding, dilation=dilation,
                                   return_indices=True, ceil_mode=ceilMode)
            ori_dtype = x.dtype
            if x.dtype != torch.float:
                x_float = x.to(torch.float)
            else:
                x_float = x
            output, indices = m(x_float)
            if ori_dtype != torch.float:
                output = output.to(ori_dtype)
            indices = indices.to(torch.int32)
        return output, indices