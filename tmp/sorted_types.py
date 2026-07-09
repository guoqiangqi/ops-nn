import sys

import torch

from common.log import Logger
from case_generator.generator.data_types import DATATYPE_REGISTRY
from case_generator.generator.data_types.data_base import BaseDataType

logging = Logger().get_logger()


@DATATYPE_REGISTRY.register("sorted_value_type")
class SortedValueDataType(BaseDataType):
    def __init__(self, input_config):
        super().__init__(input_config)

    def gen_data(self):
        """
        生成二维张量，每一行（沿最后一维）升序排序。
        :return input_data: 每行升序排列的二维张量，dtype 由 config.dtype 决定
        """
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
        """
        生成二维张量，每一行为随机顺序的索引（0 ~ cols-1 的随机排列）。
        :return input_data: 每行为随机排列索引的二维张量，dtype 由 config.dtype 决定
        """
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
