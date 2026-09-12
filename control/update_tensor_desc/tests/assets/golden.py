#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2020-2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""update_tensor_desc — kernel 模式 TestSpec（golden + ThirdPartyImpl）。

语义：输出 y 是 Device 侧 128×int64 描述缓冲的 RMW 视图：y[3] = N = len(shape)、
y[4+i] = shape[i]，其余元素保留执行前原值；numel > 128 时仅前 128 元素被 RMW，
可观察效果等价于「只覆盖 [3, 3+N)」。x 为占位输入，kernel 不读取其数据；
输出 shape = attr(shape)，dtype 恒为 int64。

期望构造口径：TTK 将纯输出缓冲初始化为全 1，golden / ThirdPartyImpl 均按同一初始
缓冲以 RMW 语义独立构造期望（全 1、仅覆盖 [3, 3+N)）；写入区必有值 ≠ 1
（rank ≥ 2 时 y[3] = N ≥ 2，rank = 1 时 y[4] ≥ 128），漏写 / 清零 / 错位必被检出。

无对标竞品（PyTorch / TF 均无同名算子），ThirdPartyImpl 用 torch 小算子拼。
纯 int64 元数据搬运，无浮点 / 累加 → binary_equal。
"""

__spec__ = {"update_tensor_desc": "UpdateTensorDescSpec"}

import math

import numpy
import torch


class UpdateTensorDescSpec:
    def golden(x, *, shape=None, **kwargs):
        """golden：numpy 进 numpy 出，纯 numpy 独立实现。"""
        attr_shape = [int(d) for d in shape]
        flat = numpy.ones(math.prod(attr_shape), dtype=numpy.int64)
        n = len(attr_shape)
        flat[3] = n
        flat[4 : 4 + n] = attr_shape
        try:
            return [flat.reshape(attr_shape)]
        except ValueError:
            return [flat]

    class ThirdPartyImpl:
        """third_party：torch 进 torch 出，无竞品 API，用 torch 小算子拼。"""

        def __init__(self, *, shape=None, **kwargs):
            self.shape = [int(d) for d in shape]

        def __call__(self, x, *, device=None, **kwargs):
            n = len(self.shape)
            flat = torch.ones(math.prod(self.shape), dtype=torch.int64, device=device)
            flat[3] = n
            flat[4 : 4 + n] = torch.tensor(self.shape, dtype=torch.int64, device=device)
            try:
                return [flat.reshape(self.shape)]
            except RuntimeError:
                return [flat]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {"int64": {"standard": "binary_equal"}}
