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
"""ACLNN-level golden for TransposeQuantBatchMatMul.

Delegates core computation to ``tqbmm_kernel_golden._kernel_compute``.
Handles torch->numpy conversion, NZ format conversion, aclnn parameter name mapping,
and uint64 scale generation for HIFP8 mode.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)

import matmul_golden_util as _util
import matmul_quant_util as _quant
from dtype_util import AclDTypeMapping
import tqbmm_kernel_golden as _kernel


def _to_np(*tensors):
    result = []
    for t in tensors:
        if t is None:
            result.append(None)
        elif isinstance(t, np.ndarray):
            result.append(t)
        else:
            result.append(_util.torch_to_numpy(t))
    return tuple(result)


def _nz_to_nd_if_needed(tensor_np, kwargs, idx=1, perm_x2=None):
    tensor_formats = kwargs.get("tensor_formats", ())
    if len(tensor_formats) <= idx or tensor_formats[idx] != "FRACTAL_NZ":
        return tensor_np

    storages = kwargs.get("tensor_storages", ())
    if len(storages) <= idx or storages[idx] is None:
        return tensor_np

    storage_np = storages[idx]
    B = storage_np.shape[0]
    M, N = tensor_np.shape[-2:]
    nz_5d = np.ascontiguousarray(storage_np.transpose(0, 2, 1, 4, 3))
    return _util.nz_to_nd(nz_5d, (B, M, N))


class AclnnTransposeQuantBatchMatMulTestSpec:
    @staticmethod
    def customize_inputs(
        x1,
        x2,
        bias=None,
        x1Scale=None,
        x2Scale=None,
        dtype=1,
        groupSize=0,
        permX1=None,
        permX2=None,
        permY=None,
        batchSplitFactor=1,
        out=None,
        **kwargs,
    ):
        import torch

        for idx, scale in enumerate((x1Scale, x2Scale)):
            if scale is None or not hasattr(scale, "dtype"):
                continue

            # e8m0 NaN 清洗
            if "e8m0" in str(scale.dtype).lower():
                scale_np = _util.torch_to_numpy(scale)
                scale_np = _quant.sanitize_e8m0_scale(
                    scale_np,
                    idx,
                    kwargs.get("input_ranges"),
                    kwargs.get("testcase_name", ""),
                )
                _util.write_back(scale, scale_np)

            # HIFP8 uint64 scale 生成
            elif scale.dtype == torch.int64:
                fp32_scale = (
                    np.random.RandomState(42)
                    .uniform(-5, 5, scale.shape)
                    .astype(np.float32)
                )
                new_scale = _quant.pack_u64_scale(fp32_scale).view(np.int64)
                _util.write_back(scale, new_scale)

    @staticmethod
    def golden(
        x1,
        x2,
        bias=None,
        x1Scale=None,
        x2Scale=None,
        dtype=1,
        groupSize=0,
        permX1=None,
        permX2=None,
        permY=None,
        batchSplitFactor=1,
        out=None,
        **kwargs,
    ):
        x1_np, x2_np, bias_np, x1_scale_np, x2_scale_np = _to_np(
            x1, x2, bias, x1Scale, x2Scale
        )

        perm_x1 = tuple(permX1) if permX1 is not None else (1, 0, 2)
        perm_x2 = tuple(permX2) if permX2 is not None else (0, 1, 2)
        perm_y = tuple(permY) if permY is not None else (1, 0, 2)
        x2_np = _nz_to_nd_if_needed(x2_np, kwargs, idx=1, perm_x2=perm_x2)

        out_dtype = None
        if out is not None:
            (out_np,) = _to_np(out)
            if out_np is not None:
                candidate = _util.dtype_to_str(out_np.dtype)
                if isinstance(candidate, str) and candidate in (
                    "float16",
                    "bfloat16",
                    "hifloat8",
                ):
                    out_dtype = candidate
        if out_dtype is None:
            np_dtype = AclDTypeMapping.int_to_np(dtype)
            if np_dtype is not None:
                out_dtype = _util.dtype_to_str(np_dtype)
            if out_dtype not in ("float16", "bfloat16", "hifloat8"):
                out_dtype = "float16"

        temp_kwargs = dict(kwargs)
        temp_kwargs["output_dtypes"] = [out_dtype]

        result = _kernel.TransposeQuantBatchMatMulTestSpec.golden(
            x1_np,
            x2_np,
            bias_np,
            x1_scale_np,
            x2_scale_np,
            dtype=dtype,
            group_size=groupSize,
            perm_x1=perm_x1,
            perm_x2=perm_x2,
            perm_y=perm_y,
            batch_split_factor=batchSplitFactor,
            **temp_kwargs,
        )

        if "tensor_formats" in kwargs and kwargs["tensor_formats"][1] == "FRACTAL_NZ":
            try:
                g = np.asarray(result[0]).astype(np.float32).ravel()
                print(
                    f"[TQBMM-DEBUG] {kwargs.get('testcase_name', '')[-20:]} x2 shape={x2_np.shape} "
                    f"golden=[{g.min():.3f},{g.max():.3f}]",
                    flush=True,
                )
            except Exception as _e:
                print(
                    f"[TQBMM-DEBUG] {kwargs.get('testcase_name', '')[-20:]} err={_e}",
                    flush=True,
                )

        return result


__spec__ = {
    "aclnnTransposeQuantBatchMatMul": "AclnnTransposeQuantBatchMatMulTestSpec",
    "aclnnTransposeQuantBatchMatMulWeightNz": "AclnnTransposeQuantBatchMatMulTestSpec",
}
