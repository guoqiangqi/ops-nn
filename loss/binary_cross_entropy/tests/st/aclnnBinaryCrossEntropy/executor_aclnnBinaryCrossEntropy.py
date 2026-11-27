#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np
import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset

# Kernel DAG clamps the log RESULTS to -100 (Reg::Maxs(regClipLogX, regLogX,
# (U)-100.0)): at the 0/1 boundary the per-element loss is a finite 100, not
# inf. The expected values below model the device semantics.
_LOG_CLAMP_MIN = -100.0


@register("ascend_aclnn_binary_cross_entropy")
class MethodBinaryCrossEntropyApi(BaseApi):
    """ATK executor for aclnnBinaryCrossEntropy.

    Contract notes:
    - reduction is the aclnn API enumeration: 1 = mean, 2 = sum;
    - mean pre-scales every element by 1/N before the sum (kernel
      multiply-by-cof-then-reduce order);
    - mean/sum outputs a rank-0 scalar (infershape SetDimNum(0)), never a
      shape-[1] wrapper;
    - empty tensor + mean is NaN (aclnn IsEmpty Fill(NAN)), sum is 0.
    """

    def __init__(self, task_result: TaskResult):
        super(MethodBinaryCrossEntropyApi, self).__init__(task_result)
        OpsDataset.seed_everything()

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        ori_dtype = input_data.kwargs['self'].dtype

        x = np.array(input_data.kwargs['self'].to(torch.float32)).astype(np.float32)
        target = np.array(input_data.kwargs['target'].to(torch.float32)).astype(np.float32)
        weight = np.array(input_data.kwargs['weight'].to(torch.float32)).astype(np.float32)
        reduction = np.array(input_data.kwargs['reduction'])

        x_log_tmp = np.maximum(np.log(x), _LOG_CLAMP_MIN)
        data_mul1 = np.multiply(x_log_tmp, target)
        x1_log_tmp = np.maximum(np.log(np.subtract(1.0, x)), _LOG_CLAMP_MIN)
        y1_tmp = np.subtract(1.0, target)
        data_mul2 = np.multiply(x1_log_tmp, y1_tmp)
        result = np.multiply(np.add(data_mul1, data_mul2), -1.0)
        result = np.multiply(result, weight)

        axis_d = tuple(range(x.ndim))

        if reduction == 1:  # mean: pre-scale by 1/N, then reduce to a rank-0 scalar
            reduce_elts = 1.0
            for i in x.shape:
                reduce_elts *= i
            if reduce_elts == 0:
                result = np.asarray(np.nan, dtype=np.float32)
            else:
                result = np.sum(np.multiply(result, reduce_elts ** -1.0), axis=axis_d, keepdims=False)
        elif reduction == 2:  # sum: rank-0 scalar, no [1] wrapping
            result = np.sum(result, axis=axis_d, keepdims=False)

        return torch.from_numpy(np.asarray(result)).to(ori_dtype)
