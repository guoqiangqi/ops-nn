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
"""ACLNN golden specs backed by MatMulV3.

Addmm golden follows the promote-then-round reference-value scheme (same idea
as the cann-asc-devkit smoke framework): low-precision inputs are computed in
a wider domain (fp16/bf16 -> fp32, fp32 -> fp64; done by TTK Promote under
the mixed standard) and the result is rounded once to the declared output
dtype. cubeMathType input precision contracts (HF32 truncation for 1/3, fp16
downgrade for 2) are part of the reference value. Only host-graph semantic
branches (alpha==0 / beta==0 term elision) are kept; implementation-level
rounding differences of the NPU side are absorbed by the mix_tolerance
per-dtype ecosystem tolerances.

Naming rules: variables reuse the API parameter names (self/mat1/mat2/out/
cubeMathType) wherever applicable; numpy arrays carry the _np suffix; dtype
variables use the full _dtype suffix; booleans use is_/enable_ prefixes;
host-side semantic names are used for intermediate results (matmul_result,
bias_term, add_result).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)

import matmul_golden_util as _util
import mmv3_kernel_golden as _kernel

_FP32_EPS = np.finfo(np.float32).eps
_OP_IMPL_HF32 = 0x40
_CUBE_MATH_FP32_DOWN = 1
_CUBE_MATH_USE_FP16 = 2
_CUBE_MATH_USE_HF32 = 3


def _apply_cube_type(x1, x2, cubeMathType):
    """USE_FP16: fp32 inputs are truncated to fp16 before the mm.

    TTK Promote（升精度真值比对）会把 fp32 输入提升为 fp64 再喂 golden，
    fp64→fp32 语义还原见 _restore_semantic_fp32；这里只处理未提升的 fp32。
    """
    if cubeMathType is None or int(cubeMathType) != _CUBE_MATH_USE_FP16:
        return x1, x2
    if x1 is not None and x1.dtype == np.float32:
        x1 = x1.astype(np.float16)
    if x2 is not None and x2.dtype == np.float32:
        x2 = x2.astype(np.float16)
    return x1, x2


def _restore_semantic_fp32(x1, x2):
    """TTK Promote 反推：fp64 输入的语义 dtype 必为 fp32（映射无歧义，
    float32→float64 是唯一升到 fp64 的路径），无损还原。"""
    if x1 is not None and x1.dtype == np.float64:
        x1 = x1.astype(np.float32)
        if x2 is not None and x2.dtype == np.float64:
            x2 = x2.astype(np.float32)
        return x1, x2, True
    return x1, x2, False


def _kernel_bmm(x1, x2, *, cubeMathType, out_dtype, **kwargs):
    """Run the kernel-level mm golden; HF32 impl mode for cmt in {1, 3}.

    HF32(1/3)/USE_FP16(2) 的输入截断/降级是 cubeMathType 的算子精度语义，
    属于真值的一部分（"HF32 输入 + 高精度累加"），必须保留。TTK Promote 把
    fp32 输入升成 fp64 后 kernel golden 的 fp32 判定失效，故在语义还原后
    显式执行截断/降级。
    """
    kernel_kwargs = dict(kwargs)
    if out_dtype:
        kernel_kwargs["output_dtypes"] = [out_dtype]
    cube_math_type = 0 if cubeMathType is None else int(cubeMathType)
    x1, x2, is_semantic_fp32 = _restore_semantic_fp32(x1, x2)
    if is_semantic_fp32 and cube_math_type in (
        _CUBE_MATH_FP32_DOWN,
        _CUBE_MATH_USE_HF32,
    ):
        x1 = _util.hf32_truncate_np(x1)
        x2 = _util.hf32_truncate_np(x2)
    elif is_semantic_fp32 and cube_math_type == _CUBE_MATH_USE_FP16:
        x1 = x1.astype(np.float16)
        x2 = x2.astype(np.float16)
    # 截断已显式完成；kernel golden 的 opImplMode 截断对已截断输入幂等无害，
    # 对 fp16/bf16（升精度后 fp32）输入则为空操作（低精度值在 HF32 域可精确
    # 表示），保持原映射不变。
    op_impl_mode = (
        _OP_IMPL_HF32
        if cube_math_type in (_CUBE_MATH_FP32_DOWN, _CUBE_MATH_USE_HF32)
        else 0
    )
    return _kernel.MatMulV3TestSpec.golden(
        x1,
        x2,
        bias=None,
        transpose_x1=False,
        transpose_x2=False,
        opImplMode=op_impl_mode,
        **kernel_kwargs,
    )[0]


class AclnnMatmulTestSpec:
    compare = _util.isclose_compare

    @staticmethod
    def golden(self, mat2, out=None, cubeMathType=0, **kwargs):
        self_np, mat2_np = _util.to_numpy(self, mat2)
        self_np, mat2_np = _apply_cube_type(self_np, mat2_np, cubeMathType)
        return _kernel_bmm(
            self_np,
            mat2_np,
            cubeMathType=cubeMathType,
            out_dtype=_util.dtype_to_str(out if out is not None else self.dtype),
            **kwargs,
        )


class AclnnMatmulWeightNzTestSpec(AclnnMatmulTestSpec):
    """aclnnMatmulWeightNz: mat2 为 NZ（tensor index 1），先解码为 ND 再计算。"""

    @staticmethod
    def customize_inputs(self, mat2, out=None, cubeMathType=0, **kwargs):
        """aclnn 输入定制：NZ mat2 规范化（in-place 覆写 storage）。"""
        _util.prepare_nz_input(mat2, kwargs.get("tensor_formats", ()), 1)

    @staticmethod
    def golden(self, mat2, out=None, cubeMathType=0, **kwargs):
        mat2 = _util.nz_input_to_nd(mat2, kwargs.get("tensor_formats", ()), 1)
        return AclnnMatmulTestSpec.golden(
            self, mat2, out=out, cubeMathType=cubeMathType, **kwargs
        )


class AclnnMmTestSpec(AclnnMatmulTestSpec):
    """aclnnMm shares the plain mm semantics."""


class AclnnAddmmTestSpec:
    """升精度真值 golden（对齐 cann-asc-devkit 冒烟框架 aclnnAddmm 的标杆思路）：
    低精度输入升精度（fp16/bf16->fp32、fp32->fp64，由 TTK mixed 判据的 Promote
    机制完成）在高精度域计算 alpha*(mat1@mat2)+beta*self，结果一次性截回 CSV
    声明的输出 dtype；HF32(cmt 1/3)/USE_FP16(cmt 2) 的输入截断/降级是
    cubeMathType 的算子精度契约，作为真值一部分在 _kernel_bmm 内保留。
    NPU 侧实现级舍入行为（fmm 高性能 acc 舍回 C 域融合、向量拼接链路等）
    与真值的 ULP 级合法差异由 mix_tolerance 生态容差分档覆盖
    （bf16 rtol=2^-7 / fp16 rtol=2^-10 / fp32 rtol=2^-13 + 32*ULP 动态上限）。
    alpha==0 / beta==0 是 host 图语义（mm 项 / self 项被整体忽略，不传播
    NaN），不属于实现行为，保留为显式分支。"""

    @staticmethod
    def golden(
        self, mat1, mat2, beta=1.0, alpha=1.0, out=None, cubeMathType=0, **kwargs
    ):
        self_np, mat1_np, mat2_np = _util.to_numpy(self, mat1, mat2)
        mat1_np, mat2_np = _apply_cube_type(mat1_np, mat2_np, cubeMathType)
        out_dtype = _util.dtype_to_str(out if out is not None else self.dtype)
        alpha = float(alpha)
        beta = float(beta)
        matmul_shape = (mat1_np.shape[-2], mat2_np.shape[-1])

        if abs(alpha) <= _FP32_EPS:
            # alpha == 0: mm term ignored (host AddmmAlpha0Graph), out = beta * self
            result = np.broadcast_to(self_np, matmul_shape).astype(
                np.float64
            ) * np.float64(beta)
        else:
            matmul_result = _kernel_bmm(
                mat1_np, mat2_np, cubeMathType=cubeMathType, out_dtype=None, **kwargs
            )
            mm_term = np.float64(alpha) * matmul_result.astype(np.float64)
            if abs(beta) <= _FP32_EPS:
                # beta == 0: self term ignored (host AddmmBeta0Graph), out = alpha * mm
                result = mm_term
            else:
                result = mm_term + np.float64(beta) * self_np.astype(np.float64)
        return _util.cast_output_dtype(result, out_dtype) if out_dtype else result


class AclnnAddmmWeightNzTestSpec(AclnnAddmmTestSpec):
    """aclnnAddmmWeightNz: mat2 为 NZ（tensor index 2），先解码为 ND 再计算。"""

    @staticmethod
    def customize_inputs(
        self, mat1, mat2, beta=1.0, alpha=1.0, out=None, cubeMathType=0, **kwargs
    ):
        """aclnn 输入定制：NZ mat2 规范化（in-place 覆写 storage）。"""
        _util.prepare_nz_input(mat2, kwargs.get("tensor_formats", ()), 2)

    @staticmethod
    def golden(
        self, mat1, mat2, beta=1.0, alpha=1.0, out=None, cubeMathType=0, **kwargs
    ):
        mat2 = _util.nz_input_to_nd(mat2, kwargs.get("tensor_formats", ()), 2)
        return AclnnAddmmTestSpec.golden(
            self,
            mat1,
            mat2,
            beta=beta,
            alpha=alpha,
            out=out,
            cubeMathType=cubeMathType,
            **kwargs,
        )


class AclnnInplaceAddmmTestSpec(AclnnAddmmTestSpec):
    @staticmethod
    def golden(selfRef, mat1, mat2, beta=1.0, alpha=1.0, cubeMathType=0, **kwargs):
        # selfRef is both the bias and the output; no separate out tensor
        return AclnnAddmmTestSpec.golden(
            selfRef,
            mat1,
            mat2,
            beta=beta,
            alpha=alpha,
            out=None,
            cubeMathType=cubeMathType,
            **kwargs,
        )


__spec__ = {
    "aclnnAddmm": "AclnnAddmmTestSpec",
    "aclnnAddmmWeightNz": "AclnnAddmmWeightNzTestSpec",
    "aclnnInplaceAddmm": "AclnnInplaceAddmmTestSpec",
    "aclnnMatmul": "AclnnMatmulTestSpec",
    "aclnnMatmulWeightNz": "AclnnMatmulWeightNzTestSpec",
    "aclnnMm": "AclnnMmTestSpec",
}
