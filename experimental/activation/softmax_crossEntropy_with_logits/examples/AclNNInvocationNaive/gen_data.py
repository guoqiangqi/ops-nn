#!/usr/bin/python3
# -*- coding:utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

import os
import torch
import numpy as np


def softmax_cross_entropy_with_logits_forward(features, labels):
    """TF SoftmaxCrossEntropyWithLogits semantics, fp32 reference.
    loss     = -sum(labels * log_softmax(features), axis=-1)   # [N]
    backprop = softmax(features) - labels                       # [N, C]
    """
    f = features.to(torch.float32)
    l = labels.to(torch.float32)
    m = torch.max(f, dim=-1, keepdim=True)[0]
    sub = f - m
    exp = torch.exp(sub)
    s = torch.sum(exp, dim=-1, keepdim=True)
    log_softmax = sub - torch.log(s)
    softmax = exp / s
    loss = -torch.sum(l * log_softmax, dim=-1)
    backprop = softmax - l
    return loss.to(features.dtype), backprop.to(features.dtype)


def gen_golden_data_simple():
    dtype = torch.float32
    N, C = 4096, 1024

    features = torch.randn([N, C]).to(dtype)
    # labels as a valid probability distribution over the class axis.
    labels = torch.softmax(torch.randn([N, C]), dim=-1).to(dtype)

    loss, backprop = softmax_cross_entropy_with_logits_forward(features, labels)

    os.system("mkdir -p input")
    os.system("mkdir -p output")
    features.numpy().tofile("./input/features.bin")
    labels.numpy().tofile("./input/labels.bin")
    loss.numpy().tofile("./output/golden_loss.bin")
    backprop.numpy().tofile("./output/golden_backprop.bin")


if __name__ == "__main__":
    gen_golden_data_simple()
