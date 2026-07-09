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
quant_batch_matmul_v4 ACLNN golden implementation.

This module contains V4 ACLNN TestSpec class with V3/V4 routing logic.
"""

import os
import sys
import importlib.util

# Import common utilities
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../common/tests/st"
    ),
)
from matmul_golden_util import (
    torch_to_numpy,
    numpy_to_torch,
    torch_dtype_to_str,
    _get_torch_dtype_map,
    dtype_to_str,
)

# Import V4 kernel compute
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kernel_golden import (
    determine_quant_mode,
    compute_mx,
    compute_t_cg,
    compute_tc_fp8fp4,
    compute_k_c,
    compute_kg_nonsym,
)

# Import V3 kernel compute (using importlib to avoid path conflicts)
_v3_assets_path = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../../quant_batch_matmul_v3/tests/assets",
    )
)
_v3_kernel_golden_path = os.path.join(_v3_assets_path, "kernel_golden.py")

# Save current sys.path and sys.modules
_saved_sys_path = sys.path.copy()
_saved_sys_modules = {
    k: v for k, v in sys.modules.items() if k in ("matmul_golden_util", "kernel_golden")
}

# Remove potentially conflicting modules
for mod_name in ("matmul_golden_util", "kernel_golden"):
    if mod_name in sys.modules:
        del sys.modules[mod_name]

# Clear sys.path, only keep V3 path
sys.path = [_v3_assets_path] + [
    p for p in _saved_sys_path if "quant_batch_matmul_v4" not in p
]

spec = importlib.util.spec_from_file_location(
    "v3_kernel_golden", _v3_kernel_golden_path
)
v3_kernel_golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3_kernel_golden)
_qbmmv3_kernel_compute = v3_kernel_golden.qbmmv3_kernel_compute

# Restore sys.path and sys.modules
sys.path = _saved_sys_path
sys.modules.update(_saved_sys_modules)

# Clear V3 cached modules
for mod_name in ("matmul_golden_util", "kernel_golden"):
    if mod_name in sys.modules:
        del sys.modules[mod_name]


def _is_v4_branch(x1, x2, x1_scale, x2_scale, x2_offset):
    """判断输入参数是否走 V4 算子分支。

    对应 C++ 代码:
    if (isA8W4 || isA8W8Perblock || isA4W4PergroupNonSymmetric)
        → V4
    else
        → V3
    """
    x1_dt = dtype_to_str(x1.dtype)
    x2_dt = dtype_to_str(x2.dtype)

    # isA8W4: FP8×FP4 or INT8×INT4
    is_a8w4_float = x1_dt in ("float8_e4m3fn", "float8_e5m2") and x2_dt == "float4_e2m1"
    is_a8w4_int = x1_dt == "int8" and x2_dt in ("int4", "int32")
    if is_a8w4_float or is_a8w4_int:
        return True

    # isA8W8Perblock: INT8×INT8 + FLOAT x1Scale + FLOAT x2Scale + same ndim
    if (
        x1_dt == "int8"
        and x2_dt == "int8"
        and x1_scale is not None
        and x2_scale is not None
    ):
        x1s_dt = dtype_to_str(x1_scale.dtype)
        x2s_dt = dtype_to_str(x2_scale.dtype)
        if (
            x1s_dt == "float32"
            and x2s_dt == "float32"
            and x1_scale.ndim == x1.ndim
            and x2_scale.ndim == x2.ndim
        ):
            return True

    # isA4W4PergroupNonSymmetric: INT4×INT4 + FLOAT x1Scale 2D + FLOAT x2Scale 2D + FLOAT16 x2Offset 2D
    if (
        x1_dt == "int4"
        and x2_dt == "int4"
        and x1_scale is not None
        and x2_scale is not None
        and x2_offset is not None
    ):
        x1s_dt = dtype_to_str(x1_scale.dtype)
        x2s_dt = dtype_to_str(x2_scale.dtype)
        x2o_dt = dtype_to_str(x2_offset.dtype)
        if (
            x1s_dt == "float32"
            and x1_scale.ndim >= 2
            and x2s_dt == "float32"
            and x2_scale.ndim >= 2
            and x2o_dt == "float16"
            and x2_offset.ndim >= 2
        ):
            return True

    return False


def _aclnn_qbmm_compute(
    x1,
    x2,
    x1_scale,
    x2_scale,
    y_scale,
    x1_offset,
    x2_offset,
    y_offset,
    bias,
    transpose_x1,
    transpose_x2,
    group_size,
    out_dtype_str,
    **kwargs,
):
    """ACLNN/E2E 全模式分发：路由到 V3 或 V4 kernel compute。"""

    if _is_v4_branch(x1, x2, x1_scale, x2_scale, x2_offset):
        # ── V4 算子路径 ──
        quant_mode = determine_quant_mode(
            x1, x2, x1_scale, x2_scale, y_scale, x2_offset, group_size
        )

        if quant_mode == "MX":
            return compute_mx(
                x1,
                x2,
                x1_scale,
                x2_scale,
                bias,
                transpose_x1,
                transpose_x2,
                group_size,
                out_dtype_str,
            )
        elif quant_mode in ("T_CG", "PER_GROUP"):
            return compute_t_cg(
                x1,
                x2,
                x2_scale,
                y_scale,
                bias,
                transpose_x1,
                transpose_x2,
                group_size,
                out_dtype_str,
            )
        elif quant_mode == "TC_FP8FP4":
            return compute_tc_fp8fp4(
                x1,
                x2,
                x2_scale,
                y_scale,
                bias,
                transpose_x1,
                transpose_x2,
                out_dtype_str,
            )
        elif quant_mode == "K_C":
            return compute_k_c(
                x1,
                x2,
                x1_scale,
                x2_scale,
                bias,
                transpose_x1,
                transpose_x2,
                out_dtype_str,
            )
        elif quant_mode == "K_G_NONSYM":
            return compute_kg_nonsym(
                x1,
                x2,
                x1_scale,
                x2_scale,
                x2_offset,
                transpose_x1,
                transpose_x2,
                out_dtype_str,
            )
        else:
            raise ValueError(f"Unsupported V4 quant mode: {quant_mode}")
    else:
        # ── V3 算子路径 ──
        # 参数映射: V5 → V3
        # x2Scale → scale, x2Offset → offset, x1Scale → pertoken_scale
        scale = x2_scale
        offset = x2_offset
        pertoken_scale = x1_scale

        # UINT64 scale 解码（V3 customize_inputs 逻辑）
        if scale is not None:
            scale_dt = dtype_to_str(scale.dtype)
            if scale_dt in ("uint64", "int64"):
                # 先保存原始 uint64 scale（用于提取 offset）
                original_u64_scale = scale.copy()

                # 解码 deq_scale
                import numpy as np

                deq_u32 = scale.astype(np.uint32).copy()
                deq_u32 &= np.uint32(0xFFFFE000)
                scale = deq_u32.view(np.float32).reshape(scale.shape)

                # 如果 offset 为 None，从原始 UINT64 中提取
                if offset is None:
                    raw = (
                        original_u64_scale.astype(np.uint64) >> np.uint64(37)
                    ) & np.uint64(0x1FF)
                    raw = raw.astype(np.int64)
                    sign_mask = np.int64(0x100)
                    raw = np.where(raw & sign_mask, raw - np.int64(0x200), raw)
                    offset = raw.astype(np.float32).reshape(original_u64_scale.shape)

        return _qbmmv3_kernel_compute(
            x1,
            x2,
            scale,
            offset,
            bias,
            pertoken_scale,
            dtype=-1,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            group_size=group_size,
            output_dtypes=[out_dtype_str],
            **kwargs,
        )[0]


class AclnnQuantBatchMatmulV4TestSpec:
    @staticmethod
    def golden(
        x1,
        x2,
        x1Scale=None,
        x2Scale=None,
        yScale=None,
        x1Offset=None,
        x2Offset=None,
        yOffset=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        groupSize=0,
        out=None,
        **kwargs,
    ):
        """ACLNN golden for aclnnQuantMatmulV5: torch输入转换 → 全模式计算 → torch输出转换。

        覆盖 V3 + V4 全部路径，根据输入参数自动判断量化模式。
        """
        np_args = [
            torch_to_numpy(t)
            for t in (
                x1,
                x2,
                x1Scale,
                x2Scale,
                yScale,
                x1Offset,
                x2Offset,
                yOffset,
                bias,
            )
        ]
        np_x1, np_x2, np_x1s, np_x2s, np_ys = np_args[:5]
        np_x1off, np_x2off, np_yoff, np_bias = np_args[5:]

        out_dtype_str = (
            torch_dtype_to_str(out.dtype)
            if out is not None
            else torch_dtype_to_str(x1.dtype)
        )

        result = _aclnn_qbmm_compute(
            np_x1,
            np_x2,
            np_x1s,
            np_x2s,
            np_ys,
            np_x1off,
            np_x2off,
            np_yoff,
            np_bias,
            transposeX1,
            transposeX2,
            groupSize,
            out_dtype_str,
            **kwargs,
        )

        return numpy_to_torch(result, _get_torch_dtype_map().get(out_dtype_str))


__spec__ = {
    "aclnnQuantMatmulV5": AclnnQuantBatchMatmulV4TestSpec,
}
