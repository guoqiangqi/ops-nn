"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""
import numpy as np
from op_impl_compile import OpInferShape


class InferShape4FusedAdamW(OpInferShape):
    @staticmethod
    def infer_shape(input_list, attrs):
        """
        input_list: list of input tensors info
        attrs: dict of attributes
        returns: list of output shapes
        """
        params_shape = input_list[0]
        num_params = len(params_shape)
        output_shapes = []
        for i in range(num_params):
            output_shapes.append(params_shape[i])
        for i in range(num_params):
            output_shapes.append(params_shape[i])
        for i in range(num_params):
            output_shapes.append(params_shape[i])
        for i in range(num_params):
            output_shapes.append(params_shape[i])
        if len(input_list) > 4 and len(input_list[4]) > 0:
            for i in range(num_params):
                output_shapes.append(params_shape[i])
        return output_shapes