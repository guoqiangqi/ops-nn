import random
import sys

import torch

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor

from common.log import Logger
from case_generator.generator.data_types import DATATYPE_REGISTRY
from case_generator.generator.data_types.data_base import BaseDataType

logging = Logger().get_logger()


@DATATYPE_REGISTRY.register("sorted_value_type")
class SortedValueDataType(BaseDataType):
    def __init__(self, input_config):
        super().__init__(input_config)

    def gen_data(self):
        range_values = self.config.range_values
        dtype = self.get_base_dtype(self.config.dtype)
        shape = self.config.shape

        min_value, max_value = 0.0, 1.0
        if isinstance(range_values, list) and len(range_values) == 2:
            min_value, max_value = range_values
            if min_value == "-inf":
                min_value = -sys.maxsize - 1
            if max_value == "inf":
                max_value = sys.maxsize

        data = torch.rand(*shape, dtype=torch.float32) * (max_value - min_value) + min_value
        sorted_data, _ = torch.sort(data, dim=-1)
        input_data = sorted_data.to(dtype)
        return input_data


@DATATYPE_REGISTRY.register("sorted_indices_type")
class SortedIndicesDataType(BaseDataType):
    def __init__(self, input_config):
        super().__init__(input_config)

    def gen_data(self):
        shape = self.config.shape
        dtype = self.get_base_dtype(self.config.dtype)

        rows = 1
        for s in shape[:-1]:
            rows *= s
        cols = shape[-1]

        rand = torch.rand(rows, cols)
        perm = torch.argsort(rand, dim=1)
        input_data = perm.reshape(shape).to(dtype)
        return input_data


@register("ascend_apply_top_k_top_p")
class AclnnIndexPut(BaseApi):
    def call(self, input_data: InputDataset, with_output: bool = False):
        print("======================")
        print("backend:", self.device)
        print("sorted_value:", input_data.kwargs['sorted_value'].shape,
              input_data.kwargs['sorted_value'].device)
        print("p:", input_data.kwargs['p'])
        print("k:", input_data.kwargs['k'])
        ori_dtype = input_data.kwargs['sorted_value'].dtype

        sorted_value = input_data.kwargs['sorted_value']
        sorted_indices = input_data.kwargs['sorted_indices']
        p = input_data.kwargs['p'].to(torch.float32)
        k = input_data.kwargs['k']

        logits_sort = sorted_value.clone()
        logits_idx = sorted_indices.to(torch.long)

        kth_idx = logits_sort.size(1) - k.to(torch.long)
        kth_value = logits_sort.gather(1, kth_idx.unsqueeze(dim=1))
        top_k_mask = logits_sort < kth_value
        logits_sort.masked_fill_(top_k_mask, -float("inf"))

        softmax_res = logits_sort.to(torch.float32).softmax(dim=-1)
        cumsum_res = softmax_res.cumsum(dim=-1)
        top_p_mask = cumsum_res <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))

        logits = torch.empty_like(logits_sort).scatter_(dim=-1, index=logits_idx, src=logits_sort)
        logits.masked_fill_(logits == -float('inf'), -6.5504e+04)
        print("logits:", logits)
        print("======================")
        return logits.to(ori_dtype)


@register("function_aclnn_apply_top_pyaclnn")
class FunctionTopKaclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        import ctypes
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args[1] = ctypes.c_void_p(0)
        from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr
        input_args[1] = TensorPtr()
        return input_args, output_packages


@register("ascend_apply_top_k")
class AclnnIndexPut(BaseApi):
    def call(self, input_data: InputDataset, with_output: bool = False):
        # print("here!!!!!!!!!!!!!!!")
        ori_dtype = input_data.kwargs['logits'].dtype
        logits = input_data.kwargs['logits']
        k = input_data.kwargs['k']
        logits_sort, logits_idx = logits.sort(dim=-1, descending=False, stable=True)
        kth_idx = logits_sort.size(1) - k.to(torch.long)
        kth_value = logits_sort.gather(1, kth_idx.unsqueeze(dim=1))
        top_k_mask = logits_sort < kth_value
        logits_sort.masked_fill_(top_k_mask, -float("inf"))
        logits = torch.empty_like(logits_sort).scatter_(dim=-1, index=logits_idx, src=logits_sort)
        return logits.to(ori_dtype)


@register("function_aclnn_apply_top_p_pyaclnn")
class FunctionTopKaclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        import ctypes
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args[2] = ctypes.c_void_p(0)
        from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr
        input_args[2] = TensorPtr()
        return input_args, output_packages


@register("ascend_apply_top_p")
class AclnnIndexPut(BaseApi):
    def call(self, input_data: InputDataset, with_output: bool = False):
        ori_dtype = input_data.kwargs['logits'].dtype
        logits = input_data.kwargs['logits']
        p = input_data.kwargs['p'].to(torch.float32)
        k = input_data.kwargs['k']
        # logits, _ = logits.sort(dim=-1, descending=False, stable=True)
        logits_sort, logits_idx = logits.sort(dim=-1, descending=False, stable=True)
        softmax_res = logits_sort.to(torch.float32).softmax(dim=-1)
        cumsum_res = softmax_res.cumsum(dim=-1)
        # print("cumsum_res", cumsum_res)
        top_p_mask = cumsum_res <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))
        logits = torch.empty_like(logits_sort).scatter_(dim=-1, index=logits_idx, src=logits_sort)
        return logits.to(ori_dtype)


@register("aclnn_function")
class AvgPool2dAclnnApi(AclnnBaseApi):
    def call(self):
        super().call()

    def init_by_input_data(self, input_data):
        """参数处理"""
        self.input_data = input_data
        return super().init_by_input_data(input_data)

    def after_call(self, output_packages):
        output = []
        for output_pack in output_packages:
            output.append(self.acl_tensor_to_torch(output_pack))
        result_tensor = output[0]
        result_tensor.masked_fill_(result_tensor == -float('inf'), -2000.0)
        return result_tensor
