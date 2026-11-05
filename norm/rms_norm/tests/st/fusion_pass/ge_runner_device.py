# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pass TTK's selected logical NPU device to the standalone GE process."""

import os

import torch


def input_device(x, gamma):
    if x.device != gamma.device:
        raise ValueError("x and gamma must use the same device")
    if x.device.type == "cpu":
        # TTK runs golden_api with CPU tensors after selecting the worker NPU.
        # Follow that context so baseline and fused graphs stay on the same card.
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_initialized():
            value = str(npu.current_device())
        else:
            value = os.environ.get("RMSNORM_TEST_DEVICE", "0")
    elif x.device.type in {"npu", "privateuseone"} and x.device.index is not None:
        value = str(x.device.index)
    else:
        raise ValueError("GE runner inputs must be CPU or NPU tensors")
    if not value.isascii() or not value.isdecimal() or int(value) > 2147483647:
        raise ValueError("RMSNORM_TEST_DEVICE must be a nonnegative device index")
    return str(int(value))
