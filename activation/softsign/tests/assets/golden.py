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
"""Softsign golden：Kernel、GEIR 与 TensorFlow 通路测试规范。

softsign(x) = x / (1 + |x|)，逐元素计算，输出值域 (-1, 1)。

Kernel/GEIR 通路 golden 采用 PyTorch 参考实现 ``torch.nn.functional.softsign``，以字符串
API 形式声明，由测试框架完成 numpy↔torch 转换（含 bfloat16 位级桥接），
golden 按收到的精度计算并返回真值。三方参考为 ``tf.nn.softsign``。

TensorFlow 通路（``tf.nn.softsign``）的输入为 TF 张量，golden 采用 TF 原生参考实现
``tf.nn.softsign``（字符串 API），按位置传参调用。
"""

__spec__ = {
    "softsign": "SoftsignKernelSpec",
    "Softsign": "SoftsignKernelSpec",
    "aclnnSoftsign": "SoftsignKernelSpec",
    "tf.nn.softsign": "SoftsignTensorFlowSpec",
}

_TOLERANCE = {
    "float16": {"rtol": 1e-3, "atol": 1e-3, "standard": "cross_check", "level": "L1"},
    "bfloat16": {"rtol": 4e-3, "atol": 4e-3, "standard": "cross_check", "level": "L1"},
    "float32": {"rtol": 1e-5, "atol": 1e-5, "standard": "cross_check", "level": "L1"},
}


class SoftsignKernelSpec:
    """Kernel/GEIR 通路：golden 为 PyTorch 参考实现，三方参考为 TF。"""

    golden = "torch.nn.functional.softsign"
    third_party = {"tf": "tf.nn.softsign"}
    tolerance = _TOLERANCE


class SoftsignTensorFlowSpec:
    """TF 通路（tf.nn.softsign）：输入为 TF 张量，golden 为 TF 原生参考实现。"""

    golden = "tf.nn.softsign"
    third_party = {"tf": "tf.nn.softsign"}
    tolerance = _TOLERANCE
