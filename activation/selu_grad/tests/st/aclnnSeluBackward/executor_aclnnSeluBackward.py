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
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
import numpy as np
import tensorflow as tf
import torch


def selu_backward(dy, y):
    def to_numpy(value):
        value = value.detach().cpu().contiguous()
        if value.dtype == torch.bfloat16:
            return value.view(torch.int16).numpy().view(tf.bfloat16.as_numpy_dtype)
        return value.numpy()

    with tf.device("/CPU:0"):
        result = tf.raw_ops.SeluGrad(
            gradients=tf.convert_to_tensor(to_numpy(dy)),
            outputs=tf.convert_to_tensor(to_numpy(y)),
        ).numpy()
    if dy.dtype == torch.bfloat16:
        output = torch.from_numpy(result.view(np.int16).copy()).view(torch.bfloat16)
    else:
        output = torch.from_numpy(result.copy())
    return output.to(device=dy.device, dtype=dy.dtype)


@register("function_selu_backward")
class FunctionApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_gradOutput = input_data.kwargs["gradOutput"]
        input_outputs = input_data.kwargs["result"]

        res = selu_backward(input_gradOutput, input_outputs)
        return res
