# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import torch
import torch.nn.functional as F
import copy
import numpy as np
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr

@register("function_aclnn_dynamic_block_quant")
class aclnnDynamicblockquant(BaseApi):

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input = input_data.kwargs["x"]
        min_scale = input_data.kwargs["min_scale"]
        input_shape = input.shape

        if self.device == "cpu":
            x = input.reshape(-1, input_shape[-1])

            m, n = x.shape
            pad_size = (128 - (n % 128)) % 128
            x = input.view((m,n))
            x = torch.nn.functional.pad(x, (0, pad_size), value=0) if pad_size > 0 else x
            x_view = x.view(m, -1, 128)
            x_amax = x_view.abs().float().amax(dim=2).view(m, -1, 1)

            scale = x_amax / 127.0
            x_amax = 127 / x_amax
            if min_scale > 0:
                scale = torch.minimum(scale, torch.tensor(1/min_scale))
                x_amax = torch.maximum(x_amax, torch.tensor(min_scale))
            y_data = x_view * x_amax

            y_data = y_data.round()
            y_data = torch.clamp(y_data, -128, 127).to(torch.int8)
            y_data = y_data.view(m, n + pad_size)[:, :n].reshape(input_shape)
            scale = scale.reshape(*input_shape[:-1], -1)
            y_data = y_data.contiguous()
            scale = scale.contiguous()

            return y_data, scale

@register("function_aclnn_dynamic_block_quant_discontinous")
class aclnnDynamicblockquant(BaseApi):
    def init_by_input_data(self,input_data:InputDataset):
        self.Input_Data = copy.deepcopy(input_data)  # 备份一个做切分之前的原始参数
        input_data.kwargs["x"] = input_data.kwargs["x"][..., ::2]
        

    def get_storage_shape(self,input_data:InputDataset,index=None,name=None):
        if name is not None:
            return self.Input_Data.kwargs[name].shape
        else:
            return None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input = input_data.kwargs["x"]

        if self.device in ["cpu", "gpu","npu"]:
            if len(input.shape) == 3:
                b0,m0,n0 = input.shape
                m = b0*m0
                n = n0
            elif len(input.shape) == 2:
                m, n = input.shape
            pad_size = (128 - (n % 128)) % 128
            x = input.view((m,n))
            x = torch.nn.functional.pad(x, (0, pad_size), value=0) if pad_size > 0 else x
            x_view = x.view(m, -1, 128)
            x_amax = x_view.abs().float().amax(dim=2).view(m, -1)
            y_data = x_view * (127.0 / x_amax.unsqueeze(2))
            y_data = y_data.round()
            y_data = torch.clamp(y_data, -127, 127).to(torch.int8)
            y_data = y_data.view(m, n + pad_size)[:, :n].view(input.shape)
            scale = x_amax / 127.0
            if len(input.shape) == 3:
                scale = scale.view((b0,m0,-1))
            else:
                scale = scale.view((m,-1))
            return y_data, scale