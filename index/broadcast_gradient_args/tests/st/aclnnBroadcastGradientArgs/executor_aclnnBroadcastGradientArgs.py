#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
import tensorflow as tf
from tensorflow.python.ops import array_ops

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

tf.compat.v1.disable_eager_execution()


@register("ascend_method_broadcast_gradient_args")
class MethodBroadcastGradientArgs(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x1 = input_data.kwargs["x1"].numpy()
        x2 = input_data.kwargs["x2"].numpy()

        x1_tensor = tf.compat.v1.placeholder(shape=x1.shape, dtype=x1.dtype)
        x2_tensor = tf.compat.v1.placeholder(shape=x2.shape, dtype=x2.dtype)
        out = array_ops.broadcast_gradient_args(x1_tensor, x2_tensor)

        with tf.compat.v1.Session() as sess:
            res = sess.run(out, feed_dict={x1_tensor: x1, x2_tensor: x2})
        return torch.from_numpy(res[0].astype(x1.dtype)), torch.from_numpy(res[1].astype(x2.dtype))
