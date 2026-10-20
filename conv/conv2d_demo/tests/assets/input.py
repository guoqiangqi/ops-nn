#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should have received a copy of the License.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__input__ = {
    "kernel": {
        "conv2ddemo": "conv2ddemo_input"
    }
}


def conv2ddemo_input(x, filter, bias=None,
                     *,
                     strides: list = None,
                     pads: list = None,
                     dilations: list = None,
                     **kwargs):
    """
    Input function for Conv2DDemo.
    All the parameters (names and order) follow conv2d_demo_def.cpp without outputs.
    All the input Tensors are numpy.ndarray. x/filter are NCHW fp16, bias is optional.
    The demo kernel performs no input preprocessing, so pass them through as-is.
    """
    return [x, filter, bias]
