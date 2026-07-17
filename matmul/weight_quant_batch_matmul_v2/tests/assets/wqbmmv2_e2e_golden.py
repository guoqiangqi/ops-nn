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
"""
weight_quant_batch_matmul_v2 E2E golden implementation.

This module contains V2 E2E TestSpec class.
"""

import os
import sys
from importlib import import_module

_assets = os.path.dirname(os.path.abspath(__file__))
_common = os.path.join(_assets, "../../../common/tests/st")

for _d in (_common, _assets):
    if _d not in sys.path:
        sys.path.insert(0, _d)

_aclnn = import_module("wqbmmv2_aclnn_golden")

_FP4_E2M1_TABLE = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _pack_int4_weight(weight, need_nz):
    """int4 打包：生成 unpacked int4 数据 → 打包 → NZ 转换（如需要）→ in-place 替换。"""
    import torch
    import torch_npu

    k, n_packed = weight.shape
    n = n_packed * 8

    unpacked = torch.randint(-8, 8, (k, n), dtype=torch.int32)
    unpacked_npu = unpacked.npu()

    if need_nz:
        unpacked_npu = torch_npu.npu_format_cast(unpacked_npu, 29)

    packed_npu = torch_npu.npu_convert_weight_to_int4pack(unpacked_npu)
    packed = packed_npu.cpu()

    weight.copy_(packed)


def _pack_fp4_weight(weight, need_nz):
    """fp4 打包：生成 unpacked fp4 数据 → 手动打包 → NZ 转换（如需要）→ in-place 替换。"""
    import torch
    import torch_npu

    k, n_packed = weight.shape
    n = n_packed * 8

    fp4_indices = torch.randint(0, 16, (k, n), dtype=torch.int32)
    packed_int = torch.zeros((k, n_packed), dtype=torch.int32)
    for i in range(8):
        packed_int |= (fp4_indices[:, i::8] & 0xF) << (i * 4)

    packed = packed_int.view(torch.float32)

    if need_nz:
        packed_npu = packed.npu()
        packed_npu = torch_npu.npu_format_cast(packed_npu, 29)
        packed = packed_npu.cpu()

    weight.copy_(packed)


class WeightQuantBatchMatmulV2TorchApiTestSpec:
    @staticmethod
    def golden(
        x,
        weight,
        antiquant_scale,
        antiquant_offset=None,
        quant_scale=None,
        quant_offset=None,
        bias=None,
        antiquant_group_size=0,
        inner_precise=0,
        weight_dtype=None,
        **kwargs,
    ):
        """E2E golden: 委托 ACLNN golden 完成预处理 + 计算。"""
        kwargs.pop("transpose_x", None)
        kwargs.pop("transpose_weight", None)
        kwargs.pop("transposeX", None)
        kwargs.pop("transposeWeight", None)
        return _aclnn.AclnnWeightQuantBatchMatmulV2TestSpec.golden(
            x,
            weight,
            antiquant_scale,
            antiquant_offset,
            quant_scale,
            quant_offset,
            bias,
            antiquantGroupSize=antiquant_group_size,
            y=x,
            inner_precise=inner_precise,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x,
        weight,
        antiquant_scale,
        antiquant_offset=None,
        quant_scale=None,
        quant_offset=None,
        bias=None,
        antiquant_group_size=0,
        inner_precise=0,
        weight_dtype=None,
        **kwargs,
    ):
        """E2E 输入定制：处理 int4/fp4 打包。"""
        if weight is None:
            return (
                x,
                weight,
                antiquant_scale,
                antiquant_offset,
                quant_scale,
                quant_offset,
                bias,
            )

        tensor_formats = kwargs.get("tensor_formats", None)
        weight_format = (
            tensor_formats[1] if tensor_formats and len(tensor_formats) > 1 else "ND"
        )
        need_nz = weight_format == "FRACTAL_NZ"

        import torch

        if weight.dtype == torch.int32:
            _pack_int4_weight(weight, need_nz)
        elif weight.dtype == torch.float32:
            _pack_fp4_weight(weight, need_nz)

        return (
            x,
            weight,
            antiquant_scale,
            antiquant_offset,
            quant_scale,
            quant_offset,
            bias,
        )


__spec__ = {
    "torch_npu.npu_weight_quant_batchmatmul": "WeightQuantBatchMatmulV2TorchApiTestSpec",
}
