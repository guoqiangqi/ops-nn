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

__golden__ = {"kernel": {"threshold_v2": "threshold_v2_golden"}}


def threshold_v2_golden(x, threshold, value=None, **kwargs):
    """
    Golden function for threshold_v2.
    All the parameters (names and order) follow @threshold_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    dtype = x.dtype
    if "bfloat16" in str(dtype):
        x = (
            torch.from_numpy(x.view(np.float16))
            .view(torch.bfloat16)
            .type(torch.float32)
        )
        threshold = float(threshold.flatten()[0].astype(np.float32))
        value = float(value.flatten()[0].astype(np.float32)) if value is not None else 0
        return (
            torch.threshold(x, threshold=threshold, value=value)
            .type(torch.bfloat16)
            .view(torch.float16)
            .numpy()
            .view(dtype)
        )
    else:
        x = torch.from_numpy(x)
        threshold = threshold.flatten()[0].item()
        value = value.flatten()[0].item() if value is not None else 0
        return torch.threshold(x, threshold=threshold, value=value).numpy()



class AclnnThresholdTestSpec:
    """aclnnThreshold / aclnnInplaceThreshold 路径 — ThresholdV2 语义（按通路分 spec）。

    golden 收到 torch.Tensor（aclnn 进程）；参数按 C header 原型位置绑定：
    aclnnThreshold(self, threshold, value, out) —— 首参 self 重命名 selfT（ttk-how-write-plugin
    aclnn 规则：函数形式按位置绑定，保留名可改名）；
    aclnnInplaceThreshold(selfRef, threshold, value) —— 无 out，结果由 TTK 覆写回输入内存，
    golden 直接返回计算结果。

    语义: out = (x > threshold) ? x : value（docs/aclnnThreshold&aclnnInplaceThreshold.md 计算公式）。
    计算核用 torch.where 拼接，独立于 third_party 声明式引用的 torch.threshold（GOLDEN.05 禁同源自证）。
    实现取 LE 形 out = (x <= t) ? value : x（T5 交叉检验修正）：非 NaN 数值与文档公式恒等；
    NaN 语义对齐设备实现——ThresholdV2 kernel CMPMODE_LE（threshold_v2/op_kernel/arch35/
    threshold_dag.h Vec::Compare+Select，NaN 比较恒 False → Select 取 x 分支保留 NaN）与
    aten threshold CPU 一致；GT 形会把 NaN 输入替换为 value、NaN 阈值塌缩为全 value，
    均与设备/竞品分歧（T5 实证，见 checks/GOLDEN_CROSSCHECK.md）。
    """

    def golden(selfT, threshold, value, out=None, **kwargs):
        import torch

        cond = selfT <= threshold
        result = torch.where(cond, torch.full_like(selfT, value), selfT)
        if out is not None:
            out.copy_(result)
            return [out]
        return [result]

    third_party = {
        "torch": "torch.threshold",
    }

    tolerance = {
        "float32": {"standard": "binary_equal"},
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
        "int8": {"standard": "binary_equal"},
        "uint8": {"standard": "binary_equal"},
        "int16": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }


__spec__ = {
    "aclnnThreshold": "AclnnThresholdTestSpec",
    "aclnnInplaceThreshold": "AclnnThresholdTestSpec",
}
