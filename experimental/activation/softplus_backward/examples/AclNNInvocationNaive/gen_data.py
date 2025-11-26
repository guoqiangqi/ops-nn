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


def gen_golden_data_simple():

    input_dtype = torch.float32

    gradOutput = (torch.rand(34, 32) * 100 - 50).to(input_dtype)
    input_x = (torch.rand(34, 32) * 100 - 50).to(input_dtype)
    os.system("mkdir -p input")
    os.system("mkdir -p output")
    gradOutput.numpy().tofile("./input/gradOutput.bin")
    input_x.numpy().tofile("./input/input_x.bin")
    beta =  1
    threshold = 20

    input_x.requires_grad = True
        
    # 使用指定beta的Softplus
    softplus = torch.nn.Softplus(beta=beta, threshold=threshold)
    y_softplus = softplus(input_x)
    
    # 计算梯度
    y_softplus.backward(gradOutput, retain_graph=True)
    x_grad = input_x.grad.numpy()

    
    

    x_grad.tofile("./output/golden.bin")

if __name__ == "__main__":
    gen_golden_data_simple()

