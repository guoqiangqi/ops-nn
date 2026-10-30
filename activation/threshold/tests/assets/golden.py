#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""threshold 在 kernel/geir 测试路径下的 golden 编写。

Kernel/GEIR 的 golden 收到 numpy.ndarray，统一升 float32 后转 torch tensor 调 torch.where 计算，结果转回 numpy；
third_party 的 torch vendor 收到 torch.Tensor，直接调同一接口，无需手动转换。
torch 侧 threshold 语义（x > threshold ? x : value）与本算子（x > threshold ? 1 : 0）不同，
无现成竞品接口，以 torch.where 小算子拼接作为三方标杆。

Registered names（S3 并集注册，来源对账见 checks/golden_sourcing.md）:
  - "threshold"                     <- CSV op_name（Kernel/GEIR/Network 路径；基线原键，不删）
  - "Threshold"                     <- GE 类型名变体（I-0028：st-design 按 GE op type 生成 CamelCase op_name）

aclnn 通路归位说明: aclnnThreshold/aclnnInplaceThreshold 系 ThresholdV2 算子提供的能力，
本算子不发布 aclnn 接口——AclnnThresholdTestSpec 已迁至
threshold_v2/tests/assets/golden.py（注册键 aclnnThreshold/aclnnInplaceThreshold）。

Import discipline: torch 仅在函数体内 lazy import —— TTK 在 aclnn 进程内加载本文件时 aclrt
已初始化，模块级竞品框架 import 有 SIGSEGV 风险（Selu-I-016 / ledger I-0008）。
"""

__spec__ = {"threshold": "ThresholdKernelSpec", "Threshold": "ThresholdKernelSpec"}

import numpy as np


class ThresholdKernelSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray，third_party 收到 torch.Tensor"""

    # -- golden — function form --
    def golden(x, *, threshold=0.0, **kwargs):
        """
        Golden function for threshold.
        All the parameters (names and order) follow SE doc prototype definition without outputs.
        All the input Tensors are numpy.ndarray.

        Args:
            x: Input tensor, supports float16 / float32 / bfloat16
            threshold: Threshold value, default 0.0
            **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                      full_soc_version, short_soc_version, testcase_name

        Returns:
            y: Output tensor, same dtype as x, values 0.0 or 1.0
        """
        import torch

        orig_dtype = x.dtype

        # fp16/bf16 统一升 float32 比较，避免精度边界问题（bf16 经 ml_dtypes 支持 astype）
        x_f32 = x.astype(np.float32)
        # ascontiguousarray 会把 0-dim 升为 (1,)（spec rank=0 边界用例），reshape 回原 shape
        x_t = torch.from_numpy(np.ascontiguousarray(x_f32)).reshape(x_f32.shape)

        # Element-wise comparison: x > threshold -> 1.0, else -> 0.0
        y_t = torch.where(x_t > float(threshold), torch.tensor(1.0), torch.tensor(0.0))
        y_f32 = y_t.numpy()

        # 还原为原始数据类型
        if orig_dtype.name in ("bfloat16", "float16"):
            y_f32 = y_f32.astype(orig_dtype, copy=False)

        return [y_f32]

    # -- third_party — dict multi-vendor --
    # GPU golden
    class ThirdPartyImpl:
        # __init__ 接收输入 x：dtype/device 相关常量前置；__call__ 只剩纯 torch.where 调用
        def __init__(self, x, *, threshold=0.0, **kwargs):
            import torch

            self.threshold = threshold
            self.one = torch.tensor(1.0, device=x.device, dtype=x.dtype)
            self.zero = torch.tensor(0.0, device=x.device, dtype=x.dtype)

        def __call__(self, x, **kwargs):
            import torch

            # Custom threshold: x > threshold -> 1.0, else -> 0.0
            output = torch.where(x > self.threshold, self.one, self.zero)
            return [output]

    third_party = {
        "torch": ThirdPartyImpl,
    }

    tolerance = {
        "float32": {"standard": "binary_equal"},
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
    }
