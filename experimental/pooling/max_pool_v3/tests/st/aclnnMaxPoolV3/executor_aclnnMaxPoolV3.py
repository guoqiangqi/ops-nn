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
import torch_npu
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.configs.results_config import TaskResult
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("aclnn_max_pool_v3")
class AclnnMaxPoolV3Api(BaseApi):
    """aclnnMaxPoolV3 算子的 PyTorch 参考实现（支持 NPU/CPU 双后端）"""

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # 提取输入参数
        x = input_data.kwargs["x"]
        ksize = input_data.kwargs["ksize"]       # [N, C, H, W]
        strides = input_data.kwargs["strides"]    # [N, C, H, W]
        pads = input_data.kwargs["pads"]          # [padT, padB, padL, padR]
        ceil_mode = input_data.kwargs["ceilMode"]
        ceil_mode = False if ceil_mode == 0 else True

        # 从 NCHW 四元组提取空间维度参数，适配 PyTorch max_pool2d
        kernel_size = (ksize[2], ksize[3]) if isinstance(ksize, (list, tuple)) else (ksize, ksize)
        stride = (strides[2], strides[3]) if isinstance(strides, (list, tuple)) else (strides, strides)
        if isinstance(pads, (list, tuple)):
            padding = (pads[0], pads[2])  # [padT, padL]
        else:
            padding = pads

        ori_dtype = x.dtype

        if self.device == "npu":
            # NPU 标杆：在 NPU 上运行 torch.nn.functional.max_pool2d
            torch.npu.set_compile_mode(jit_compile=False)
            device = f"npu:{self.device_id}"
            x_npu = x.to(device)
            output = torch.nn.functional.max_pool2d(
                x_npu,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=1,
                ceil_mode=ceil_mode
            )
            return output.cpu().to(ori_dtype)

        if self.device == 'cpu':
            # CPU 标杆：使用 float32 计算保证精度，结果转回原始类型
            x_fp32 = x.to(torch.float32)
            output = torch.nn.functional.max_pool2d(
                x_fp32,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=1,
                ceil_mode=ceil_mode
            )
            return output.to(ori_dtype)

    def get_format(self, input_data: InputDataset, index=None, name=None):
        """返回 NCHW 格式"""
        return AclFormat.ACL_FORMAT_NCHW
