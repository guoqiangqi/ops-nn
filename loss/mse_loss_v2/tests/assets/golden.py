#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {"kernel": {"mse_loss_v2": "mse_loss_v2_golden"}}


def mse_loss_v2_golden(self, target, *, reduction="mean", **kwargs):
    '''
    Golden function for mse_loss_v2.
    All the parameters (names and order) follow @mse_loss_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        self: Input tensor (x)
        target: Target tensor (y), same shape as self
        reduction: "none" / "mean" / "sum", default "mean"
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    import torch

    input_type = self.dtype
    self_t = torch.from_numpy(self)
    target_t = torch.from_numpy(target)

    loss_fn = torch.nn.MSELoss(reduction=reduction)
    output = loss_fn(self_t, target_t)

    return output.numpy().astype(input_type)
