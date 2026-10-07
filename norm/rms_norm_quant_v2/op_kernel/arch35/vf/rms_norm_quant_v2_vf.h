/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_quant_v2_vf.h
 * \brief RmsNormQuantV2 的 SIMD VF 计算段（__simd_vf__）。
 *
 */

#ifndef RMS_NORM_QUANT_V2_VF_H_
#define RMS_NORM_QUANT_V2_VF_H_

#include "kernel_operator.h"
#include "../rms_norm_quant_v2_regbase_common.h"

namespace RmsNormQuantV2 {

// ---------------------------------------------------------------------------
// ==== Ascend960/950 架构融合指令辅助（__simd_callee__ 960Callee）====
// 以下 callee 函数体 = master 原 960 分支内容逐字搬入；
// 调用点保留 #if/#else 结构，950（A5）路径逐字不变
// ---------------------------------------------------------------------------

// 960 ComputeY（NEED_BRC 路径）：HAS_BETA 用 MulDstAdd<ZEROING> 融合 gamma 乘 + beta 加，
// y1/y2 量化级联（Div/Mul + zp Add / MulDstAdd 直存）
template <typename T_YCOPY, bool HAS_BETA, bool DIV_MODE, bool HAS_ZEROPOINTS1, bool HAS_ZEROPOINTS2, bool HAS_SCALES2>
__simd_callee__ inline void RmsNormQuantV2ComputeYBrc960Callee(
    __ubuf__ T_YCOPY* y1Addr, __ubuf__ T_YCOPY* y2Addr, RegTensor<float>& xRegFp32, RegTensor<float>& gammaRegFp32,
    RegTensor<float>& betaRegFp32, RegTensor<float>& y1Reg, RegTensor<float>& y2Reg, RegTensor<float>& scales1RegFp32,
    RegTensor<float>& scales2RegFp32, RegTensor<float>& zeroPoints1RegFp32, RegTensor<float>& zeroPoints2RegFp32,
    MaskReg& maskReg, MaskReg& mask4Int4, uint32_t i)
{
    if constexpr (HAS_BETA) {
        MulDstAdd<float, MaskMergeMode::ZEROING>(xRegFp32, gammaRegFp32, betaRegFp32, maskReg);
    } else {
        Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
    }
    if constexpr (DIV_MODE) {
        Div(y1Reg, xRegFp32, scales1RegFp32, maskReg);
    } else {
        Mul(y1Reg, xRegFp32, scales1RegFp32, maskReg);
    }
    if constexpr (HAS_ZEROPOINTS1) {
        Add(y1Reg, y1Reg, zeroPoints1RegFp32, maskReg);
    }
    StoreTensorForDtypeTOut<T_YCOPY>(y1Addr, y1Reg, maskReg, mask4Int4, i * VL_FP32);
    if constexpr (HAS_SCALES2) {
        if constexpr (DIV_MODE) {
            Div(y2Reg, xRegFp32, scales2RegFp32, maskReg);
            if constexpr (HAS_ZEROPOINTS2) {
                Add(y2Reg, y2Reg, zeroPoints2RegFp32, maskReg);
            }
            StoreTensorForDtypeTOut<T_YCOPY>(y2Addr, y2Reg, maskReg, mask4Int4, i * VL_FP32);
        } else {
            if constexpr (HAS_ZEROPOINTS2) {
                MulDstAdd(xRegFp32, scales2RegFp32, zeroPoints2RegFp32, maskReg);
                StoreTensorForDtypeTOut<T_YCOPY>(y2Addr, xRegFp32, maskReg, mask4Int4, i * VL_FP32);
            } else {
                Mul(y2Reg, xRegFp32, scales2RegFp32, maskReg);
                StoreTensorForDtypeTOut<T_YCOPY>(y2Addr, y2Reg, maskReg, mask4Int4, i * VL_FP32);
            }
        }
    }
}

// 960 ComputeY（逐元素路径）：HAS_BETA 用 MulDstAdd<ZEROING> 融合；y1 级联在 !DIV_MODE 且
// HAS_ZEROPOINTS1 时用 MulDstAdd(scales1Reg,...) 直存
template <typename T_YCOPY, bool HAS_BETA, bool DIV_MODE, bool HAS_ZEROPOINTS1, bool HAS_ZEROPOINTS2, bool HAS_SCALES2>
__simd_callee__ inline void RmsNormQuantV2ComputeYRow960Callee(
    __ubuf__ T_YCOPY* y1Addr, __ubuf__ T_YCOPY* y2Addr, RegTensor<float>& xRegFp32, RegTensor<float>& gammaRegFp32,
    RegTensor<float>& betaRegFp32, RegTensor<float>& y1Reg, RegTensor<float>& y2Reg, RegTensor<float>& scales1RegFp32,
    RegTensor<float>& scales2RegFp32, RegTensor<float>& zeroPoints1RegFp32, RegTensor<float>& zeroPoints2RegFp32,
    MaskReg& maskReg, MaskReg& mask4Int4, uint32_t i)
{
    if constexpr (HAS_BETA) {
        MulDstAdd<float, MaskMergeMode::ZEROING>(xRegFp32, gammaRegFp32, betaRegFp32, maskReg);
    } else {
        Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
    }
    if constexpr (DIV_MODE) {
        Div(y1Reg, xRegFp32, scales1RegFp32, maskReg);
        if constexpr (HAS_ZEROPOINTS1) {
            Add(y1Reg, y1Reg, zeroPoints1RegFp32, maskReg);
        }
        StoreTensorForDtypeTOut<T_YCOPY>(y1Addr, y1Reg, maskReg, mask4Int4, i * VL_FP32);
    } else {
        if constexpr (HAS_ZEROPOINTS1) {
            MulDstAdd(scales1RegFp32, xRegFp32, zeroPoints1RegFp32, maskReg);
            StoreTensorForDtypeTOut<T_YCOPY>(y1Addr, scales1RegFp32, maskReg, mask4Int4, i * VL_FP32);
        } else {
            Mul(y1Reg, xRegFp32, scales1RegFp32, maskReg);
            StoreTensorForDtypeTOut<T_YCOPY>(y1Addr, y1Reg, maskReg, mask4Int4, i * VL_FP32);
        }
    }
    if constexpr (HAS_SCALES2) {
        if constexpr (DIV_MODE) {
            Div(y2Reg, xRegFp32, scales2RegFp32, maskReg);
            if constexpr (HAS_ZEROPOINTS2) {
                Add(y2Reg, y2Reg, zeroPoints2RegFp32, maskReg);
            }
            StoreTensorForDtypeTOut<T_YCOPY>(y2Addr, y2Reg, maskReg, mask4Int4, i * VL_FP32);
        } else {
            if constexpr (HAS_ZEROPOINTS2) {
                MulDstAdd(xRegFp32, scales2RegFp32, zeroPoints2RegFp32, maskReg);
                StoreTensorForDtypeTOut<T_YCOPY>(y2Addr, xRegFp32, maskReg, mask4Int4, i * VL_FP32);
            } else {
                Mul(y2Reg, xRegFp32, scales2RegFp32, maskReg);
                StoreTensorForDtypeTOut<T_YCOPY>(y2Addr, y2Reg, maskReg, mask4Int4, i * VL_FP32);
            }
        }
    }
}

// 960 QuantScalar（scales/zp 标量路径）：mul1 乘 gamma(±beta) 后 y1/y2 级联
template <typename T_X, typename T_YDTYPE, bool HAS_BETA, bool HAS_ZEROPINTS1, bool HAS_ZEROPINTS2, bool HAS_SCALES2,
          bool IS_SCALES_DIV>
__simd_callee__ inline void RmsNormQuantV2QuantScalar960Callee(
    __ubuf__ T_X* betaAddr, __ubuf__ T_YDTYPE* y1Addr, __ubuf__ T_YDTYPE* y2Addr, RegTensor<float>& mul1Reg,
    RegTensor<float>& gammaReg, RegTensor<float>& betaReg, RegTensor<float>& scales1Reg, RegTensor<float>& scales2Reg,
    RegTensor<float>& zeroPoints1Reg, RegTensor<float>& zeroPoints2Reg, RegTensor<float>& scales1ResultReg,
    RegTensor<float>& scales2ResultReg, MaskReg& pregCurLoop, MaskReg& mask4Int4, uint32_t i, uint32_t j,
    uint32_t sregyAlign, uint32_t vectorLenB32)
{
    if constexpr (HAS_BETA) {
        LoadTensorForDtypeTIn(betaAddr, betaReg, pregCurLoop, (j * vectorLenB32));
        MulDstAdd<float, MaskMergeMode::ZEROING>(mul1Reg, gammaReg, betaReg, pregCurLoop);
    } else {
        Mul(mul1Reg, mul1Reg, gammaReg, pregCurLoop);
    }
    if constexpr (IS_SCALES_DIV) {
        Div(scales1ResultReg, mul1Reg, scales1Reg, pregCurLoop);
    } else {
        Mul(scales1ResultReg, mul1Reg, scales1Reg, pregCurLoop);
    }

    if constexpr (HAS_ZEROPINTS1) {
        Add(scales1ResultReg, scales1ResultReg, zeroPoints1Reg, pregCurLoop);
    }

    StoreTensorForDtypeTOut(y1Addr, scales1ResultReg, pregCurLoop, mask4Int4, (i * sregyAlign + j * vectorLenB32));

    if constexpr (HAS_SCALES2) {
        if constexpr (IS_SCALES_DIV) {
            Div(scales2ResultReg, mul1Reg, scales2Reg, pregCurLoop);
            if constexpr (HAS_ZEROPINTS2) {
                Add(scales2ResultReg, scales2ResultReg, zeroPoints2Reg, pregCurLoop);
            }
            StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop, mask4Int4,
                                    (i * sregyAlign + j * vectorLenB32));
        } else {
            if constexpr (HAS_ZEROPINTS2) {
                MulDstAdd(mul1Reg, scales2Reg, zeroPoints2Reg, pregCurLoop);
                StoreTensorForDtypeTOut(y2Addr, mul1Reg, pregCurLoop, mask4Int4, (i * sregyAlign + j * vectorLenB32));
            } else {
                Mul(scales2ResultReg, mul1Reg, scales2Reg, pregCurLoop);
                StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop, mask4Int4,
                                        (i * sregyAlign + j * vectorLenB32));
            }
        }
    }
}

// 960 QuantTensor（scales/zp 逐元素路径）：mul1 乘 gamma(±beta) 后 y1/y2 级联（zp/scales 逐元素 Load）
template <typename T_X, typename T_SCALES, typename T_ZEROPOINTS, typename T_YDTYPE, bool HAS_BETA, bool HAS_ZEROPINTS1,
          bool HAS_ZEROPINTS2, bool HAS_SCALES2, bool IS_SCALES_DIV>
__simd_callee__ inline void RmsNormQuantV2QuantTensor960Callee(
    __ubuf__ T_X* betaAddr, __ubuf__ T_SCALES* scales1Addr, __ubuf__ T_SCALES* scales2Addr,
    __ubuf__ T_ZEROPOINTS* zeroPoints1Addr, __ubuf__ T_ZEROPOINTS* zeroPoints2Addr, __ubuf__ T_YDTYPE* y1Addr,
    __ubuf__ T_YDTYPE* y2Addr, RegTensor<float>& mul1Reg, RegTensor<float>& gammaReg, RegTensor<float>& betaReg,
    RegTensor<float>& scales1Reg, RegTensor<float>& scales2Reg, RegTensor<float>& zeroPoints1Reg,
    RegTensor<float>& zeroPoints2Reg, RegTensor<float>& scales1ResultReg, RegTensor<float>& scales2ResultReg,
    MaskReg& pregCurLoop, MaskReg& mask4Int4, uint32_t i, uint32_t j, uint32_t sregyAlign, uint32_t vectorLenB32)
{
    if constexpr (HAS_BETA) {
        LoadTensorForDtypeTIn(betaAddr, betaReg, pregCurLoop, j * vectorLenB32);
        MulDstAdd<float, MaskMergeMode::ZEROING>(mul1Reg, gammaReg, betaReg, pregCurLoop);
    } else {
        Mul(mul1Reg, mul1Reg, gammaReg, pregCurLoop);
    }
    LoadTensorForDtypeTIn(scales1Addr, scales1Reg, pregCurLoop, j * vectorLenB32);
    if constexpr (IS_SCALES_DIV) {
        Div(scales1ResultReg, mul1Reg, scales1Reg, pregCurLoop);
        if constexpr (HAS_ZEROPINTS1) {
            LoadTensorForDtypeTIn(zeroPoints1Addr, zeroPoints1Reg, pregCurLoop, j * vectorLenB32);
            Add(scales1ResultReg, scales1ResultReg, zeroPoints1Reg, pregCurLoop);
        }
        StoreTensorForDtypeTOut(y1Addr, scales1ResultReg, pregCurLoop, mask4Int4, (i * sregyAlign + j * vectorLenB32));
    } else {
        if constexpr (HAS_ZEROPINTS1) {
            LoadTensorForDtypeTIn(zeroPoints1Addr, zeroPoints1Reg, pregCurLoop, j * vectorLenB32);
            MulDstAdd(scales1Reg, mul1Reg, zeroPoints1Reg, pregCurLoop);
            StoreTensorForDtypeTOut(y1Addr, scales1Reg, pregCurLoop, mask4Int4, (i * sregyAlign + j * vectorLenB32));
        } else {
            Mul(scales1ResultReg, mul1Reg, scales1Reg, pregCurLoop);
            StoreTensorForDtypeTOut(y1Addr, scales1ResultReg, pregCurLoop, mask4Int4,
                                    (i * sregyAlign + j * vectorLenB32));
        }
    }

    if constexpr (HAS_SCALES2) {
        LoadTensorForDtypeTIn(scales2Addr, scales2Reg, pregCurLoop, j * vectorLenB32);
        if constexpr (IS_SCALES_DIV) {
            Div(scales2ResultReg, mul1Reg, scales2Reg, pregCurLoop);
            if constexpr (HAS_ZEROPINTS2) {
                LoadTensorForDtypeTIn(zeroPoints2Addr, zeroPoints2Reg, pregCurLoop, j * vectorLenB32);
                Add(scales2ResultReg, scales2ResultReg, zeroPoints2Reg, pregCurLoop);
            }
            StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop, mask4Int4,
                                    (i * sregyAlign + j * vectorLenB32));
        } else {
            if constexpr (HAS_ZEROPINTS2) {
                LoadTensorForDtypeTIn(zeroPoints2Addr, zeroPoints2Reg, pregCurLoop, j * vectorLenB32);
                MulDstAdd(mul1Reg, scales2Reg, zeroPoints2Reg, pregCurLoop);
                StoreTensorForDtypeTOut(y2Addr, mul1Reg, pregCurLoop, mask4Int4, (i * sregyAlign + j * vectorLenB32));
            } else {
                Mul(scales2ResultReg, mul1Reg, scales2Reg, pregCurLoop);
                StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop, mask4Int4,
                                        (i * sregyAlign + j * vectorLenB32));
            }
        }
    }
}

__simd_vf__ inline void RmsNormQuantV2CacheStoreVF(__ubuf__ float* dstPtr, __ubuf__ float* cachePtr, uint32_t rowIndex)
{
    RegTensor<float> a;
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    LoadAlign<float, LoadDist::DIST_NORM>(a, cachePtr);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr + rowIndex, a, pregOne);
}

__simd_vf__ inline void RmsNormQuantV2UpdateCacheVF(__ubuf__ float* dst, __ubuf__ float* cache, __ubuf__ float* src,
                                                    uint16_t innerLoopTimes, uint32_t innerLoopStride)
{
    RegTensor<float> aReg, bReg;
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    LoadAlign(aReg, (__ubuf__ float*)src);
    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
        LoadAlign(bReg, dst + j * innerLoopStride);
        Add(aReg, aReg, bReg, pregOne);
    }
    StoreAlign((__ubuf__ float*)cache, aReg, pregOne);
}

// （if constexpr 分支结构原样保留）：y = cast((x * rstd * gamma + beta) */ scales + zeropoints)
template <typename T_X, typename T_SCALES, typename T_ZEROPOINTS, typename T_YCOPY, bool HAS_SCALES2,
          bool HAS_ZEROPOINTS1, bool HAS_ZEROPOINTS2, bool HAS_BETA, bool DIV_MODE, bool NEED_BRC>
__simd_vf__ inline void RmsNormQuantV2ComputeYVF(__ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr, __ubuf__ T_X* gammaAddr,
                                                 __ubuf__ T_SCALES* scales1Addr, __ubuf__ T_SCALES* scales2Addr,
                                                 __ubuf__ T_ZEROPOINTS* zeroPoints1Addr,
                                                 __ubuf__ T_ZEROPOINTS* zeroPoints2Addr, __ubuf__ T_X* betaAddr,
                                                 __ubuf__ T_YCOPY* y1Addr, __ubuf__ T_YCOPY* y2Addr,
                                                 uint32_t rstdOffset, uint32_t count, uint16_t repeatTimes)
{
    uint32_t sreg = (uint32_t)count;
    if constexpr (NEED_BRC) {
        RegTensor<float> xRegFp32, gammaRegFp32, rstdReg, betaRegFp32;
        RegTensor<float> scales1RegFp32, zeroPoints1RegFp32;
        RegTensor<float> scales2RegFp32, zeroPoints2RegFp32;
        RegTensor<float> y1Reg, y2Reg;
        MaskReg maskReg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg mask4Int4 = CreateMask<float, MaskPattern::H>();
        LoadScalarForDtypeTIn<T_SCALES>(scales1Addr, scales1RegFp32, pregFull, 0);
        if constexpr (HAS_SCALES2) {
            LoadScalarForDtypeTIn<T_SCALES>(scales2Addr, scales2RegFp32, pregFull, 0);
        }
        if constexpr (HAS_ZEROPOINTS1) {
            LoadScalarForDtypeTIn<T_ZEROPOINTS>(zeroPoints1Addr, zeroPoints1RegFp32, pregFull, 0);
        }
        if constexpr (HAS_ZEROPOINTS2) {
            LoadScalarForDtypeTIn<T_ZEROPOINTS>(zeroPoints2Addr, zeroPoints2RegFp32, pregFull, 0);
        }
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadTensorForDtypeTIn<T_X>(xAddr, xRegFp32, maskReg, i * VL_FP32);
            LoadTensorForDtypeTIn<T_X>(gammaAddr, gammaRegFp32, maskReg, i * VL_FP32);
            if constexpr (HAS_BETA) {
                LoadTensorForDtypeTIn<T_X>(betaAddr, betaRegFp32, maskReg, i * VL_FP32);
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            RmsNormQuantV2ComputeYBrc960Callee<T_YCOPY, HAS_BETA, DIV_MODE, HAS_ZEROPOINTS1, HAS_ZEROPOINTS2,
                                               HAS_SCALES2>(y1Addr, y2Addr, xRegFp32, gammaRegFp32, betaRegFp32, y1Reg,
                                                            y2Reg, scales1RegFp32, scales2RegFp32, zeroPoints1RegFp32,
                                                            zeroPoints2RegFp32, maskReg, mask4Int4, i);
#else
            Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
            if constexpr (HAS_BETA) {
                Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
            }
            if constexpr (DIV_MODE) {
                Div(y1Reg, xRegFp32, scales1RegFp32, maskReg);
            } else {
                Mul(y1Reg, xRegFp32, scales1RegFp32, maskReg);
            }
            if constexpr (HAS_SCALES2) {
                if constexpr (DIV_MODE) {
                    Div(y2Reg, xRegFp32, scales2RegFp32, maskReg);
                } else {
                    Mul(y2Reg, xRegFp32, scales2RegFp32, maskReg);
                }
            }
            if constexpr (HAS_ZEROPOINTS1) {
                Add(y1Reg, y1Reg, zeroPoints1RegFp32, maskReg);
            }
            if constexpr (HAS_ZEROPOINTS2) {
                Add(y2Reg, y2Reg, zeroPoints2RegFp32, maskReg);
            }
            StoreTensorForDtypeTOut<T_YCOPY>(y1Addr, y1Reg, maskReg, mask4Int4, i * VL_FP32);
            if constexpr (HAS_SCALES2) {
                StoreTensorForDtypeTOut<T_YCOPY>(y2Addr, y2Reg, maskReg, mask4Int4, i * VL_FP32);
            }
#endif
        }
    } else {
        RegTensor<float> xRegFp32, gammaRegFp32, rstdReg, betaRegFp32;
        RegTensor<float> scales1RegFp32, zeroPoints1RegFp32;
        RegTensor<float> scales2RegFp32, zeroPoints2RegFp32;
        RegTensor<float> y1Reg, y2Reg;
        MaskReg maskReg;
        MaskReg mask4Int4 = CreateMask<float, MaskPattern::H>();
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadTensorForDtypeTIn<T_X>(xAddr, xRegFp32, maskReg, i * VL_FP32);
            LoadTensorForDtypeTIn<T_X>(gammaAddr, gammaRegFp32, maskReg, i * VL_FP32);
            LoadTensorForDtypeTIn<T_SCALES>(scales1Addr, scales1RegFp32, maskReg, i * VL_FP32);
            if constexpr (HAS_SCALES2) {
                LoadTensorForDtypeTIn<T_SCALES>(scales2Addr, scales2RegFp32, maskReg, i * VL_FP32);
            }
            if constexpr (HAS_ZEROPOINTS1) {
                LoadTensorForDtypeTIn<T_ZEROPOINTS>(zeroPoints1Addr, zeroPoints1RegFp32, maskReg, i * VL_FP32);
            }
            if constexpr (HAS_ZEROPOINTS2) {
                LoadTensorForDtypeTIn<T_ZEROPOINTS>(zeroPoints2Addr, zeroPoints2RegFp32, maskReg, i * VL_FP32);
            }
            if constexpr (HAS_BETA) {
                LoadTensorForDtypeTIn<T_X>(betaAddr, betaRegFp32, maskReg, i * VL_FP32);
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            RmsNormQuantV2ComputeYRow960Callee<T_YCOPY, HAS_BETA, DIV_MODE, HAS_ZEROPOINTS1, HAS_ZEROPOINTS2,
                                               HAS_SCALES2>(y1Addr, y2Addr, xRegFp32, gammaRegFp32, betaRegFp32, y1Reg,
                                                            y2Reg, scales1RegFp32, scales2RegFp32, zeroPoints1RegFp32,
                                                            zeroPoints2RegFp32, maskReg, mask4Int4, i);
#else
            Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
            if constexpr (HAS_BETA) {
                Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
            }
            if constexpr (DIV_MODE) {
                Div(y1Reg, xRegFp32, scales1RegFp32, maskReg);
            } else {
                Mul(y1Reg, xRegFp32, scales1RegFp32, maskReg);
            }
            if constexpr (HAS_SCALES2) {
                if constexpr (DIV_MODE) {
                    Div(y2Reg, xRegFp32, scales2RegFp32, maskReg);
                } else {
                    Mul(y2Reg, xRegFp32, scales2RegFp32, maskReg);
                }
            }
            if constexpr (HAS_ZEROPOINTS1) {
                Add(y1Reg, y1Reg, zeroPoints1RegFp32, maskReg);
            }
            if constexpr (HAS_ZEROPOINTS2) {
                Add(y2Reg, y2Reg, zeroPoints2RegFp32, maskReg);
            }
            StoreTensorForDtypeTOut<T_YCOPY>(y1Addr, y1Reg, maskReg, mask4Int4, i * VL_FP32);
            if constexpr (HAS_SCALES2) {
                StoreTensorForDtypeTOut<T_YCOPY>(y2Addr, y2Reg, maskReg, mask4Int4, i * VL_FP32);
            }
#endif
        }
    }
}

template <typename T_X>
__simd_vf__ inline void RmsNormQuantV2FoldBlockVF(__ubuf__ T_X* xInUb, __ubuf__ T_X* xFoldInUb,
                                                  __ubuf__ float* xFp32TmpBuf, uint32_t tailCount, uint16_t tailLoops,
                                                  uint16_t loops)
{
    RegTensor<float> xReg, xFoldReg, sum;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregLoop;
    uint32_t sregTail = tailCount;
    for (uint16_t i = 0; i < tailLoops; ++i) {
        pregLoop = UpdateMask<float>(sregTail);
        uint32_t offset = i * VL_FP32;
        LoadTensorForDtypeTIn<T_X>(xInUb, xReg, pregFull, offset);
        LoadTensorForDtypeTIn<T_X>(xFoldInUb, xFoldReg, pregLoop, offset);
        Mul(xReg, xReg, xReg, pregFull);
        Mul(xFoldReg, xFoldReg, xFoldReg, pregLoop);
        Add(sum, xReg, xFoldReg, pregLoop);
        Select(sum, sum, xReg, pregLoop);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32TmpBuf + offset, sum, pregFull);
    }
    for (uint16_t i = 0; i < static_cast<uint16_t>(loops - tailLoops); ++i) {
        uint32_t offset = (i + tailLoops) * VL_FP32;
        LoadTensorForDtypeTIn<T_X>(xInUb, xReg, pregFull, offset);
        Mul(xReg, xReg, xReg, pregFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32TmpBuf + offset, xReg, pregFull);
    }
}

__simd_vf__ inline void RmsNormQuantV2UpdateCacheOuterVF(__ubuf__ float* dst, __ubuf__ float* cache,
                                                         __ubuf__ float* src, uint32_t count, uint16_t outerLoopTimes,
                                                         uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                                         uint32_t innerLoopStride)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        AscendC::Reg::LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AscendC::Reg::LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + j * innerLoopStride);
            AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        AscendC::Reg::StoreAlign((__ubuf__ float*)cache + i * outerLoopStride, aReg, pMask);
    }
}

// scales + zeropoints shape [1]、rstd shape [A, 1] 的标量量化路径
template <typename T_X, typename T_SCALES, typename T_ZEROPOINTS, typename T_YDTYPE, bool HAS_BETA, bool HAS_ZEROPINTS2,
          bool HAS_ZEROPINTS1, bool HAS_SCALES2, bool IS_SCALES_DIV>
__simd_vf__ inline void RmsNormQuantV2QuantScalarVF(
    __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr, __ubuf__ T_X* gammaAddr, __ubuf__ T_X* betaAddr,
    __ubuf__ T_SCALES* scales1Addr, __ubuf__ T_SCALES* scales2Addr, __ubuf__ T_ZEROPOINTS* zeroPoints1Addr,
    __ubuf__ T_ZEROPOINTS* zeroPoints2Addr, __ubuf__ T_YDTYPE* y1Addr, __ubuf__ T_YDTYPE* y2Addr, uint16_t loopsA,
    uint16_t loopsR, int64_t numR, uint32_t sregxGammaBetaAlign, uint32_t sregyAlign, uint32_t vectorLenB32)
{
    RegTensor<float> xReg, rstdReg, gammaReg, betaReg;
    RegTensor<float> scales1Reg, zeroPoints1Reg, scales2Reg, zeroPoints2Reg;
    RegTensor<float> mul1Reg, mul2Reg;
    RegTensor<float> scales1ResultReg, scales2ResultReg;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg mask4Int4 = CreateMask<float, MaskPattern::H>();

    // ld scales and zeropoints
    LoadScalarForDtypeTIn(scales1Addr, scales1Reg, pregFull, 0);
    if constexpr (HAS_ZEROPINTS1) {
        LoadScalarForDtypeTIn(zeroPoints1Addr, zeroPoints1Reg, pregFull, 0);
    }
    if constexpr (HAS_SCALES2) {
        LoadScalarForDtypeTIn(scales2Addr, scales2Reg, pregFull, 0);
    }
    if constexpr (HAS_ZEROPINTS2) {
        LoadScalarForDtypeTIn(zeroPoints2Addr, zeroPoints2Reg, pregFull, 0);
    }
    for (uint16_t i = 0; i < loopsA; i++) {
        // ld rstd
        uint32_t sregElewiseNum = numR;
        LoadScalarForDtypeTIn(rstdAddr, rstdReg, pregFull, i);
        for (uint16_t j = 0; j < loopsR; j++) {
            MaskReg pregCurLoop = UpdateMask<float>(sregElewiseNum);
            LoadTensorForDtypeTIn(xAddr, xReg, pregCurLoop, (i * sregxGammaBetaAlign + j * vectorLenB32));
            Mul(mul1Reg, xReg, rstdReg, pregCurLoop);
            LoadTensorForDtypeTIn(gammaAddr, gammaReg, pregCurLoop, (j * vectorLenB32));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            RmsNormQuantV2QuantScalar960Callee<T_X, T_YDTYPE, HAS_BETA, HAS_ZEROPINTS1, HAS_ZEROPINTS2, HAS_SCALES2,
                                               IS_SCALES_DIV>(betaAddr, y1Addr, y2Addr, mul1Reg, gammaReg, betaReg,
                                                              scales1Reg, scales2Reg, zeroPoints1Reg, zeroPoints2Reg,
                                                              scales1ResultReg, scales2ResultReg, pregCurLoop,
                                                              mask4Int4, i, j, sregyAlign, vectorLenB32);
#else
            Mul(mul2Reg, gammaReg, mul1Reg, pregCurLoop);
            if constexpr (HAS_BETA) {
                LoadTensorForDtypeTIn(betaAddr, betaReg, pregCurLoop, (j * vectorLenB32));
                Add(mul2Reg, mul2Reg, betaReg, pregCurLoop);
            }
            if constexpr (IS_SCALES_DIV) {
                Div(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
            } else {
                Mul(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
            }

            if constexpr (HAS_ZEROPINTS1) {
                Add(scales1ResultReg, scales1ResultReg, zeroPoints1Reg, pregCurLoop);
            }

            StoreTensorForDtypeTOut(y1Addr, scales1ResultReg, pregCurLoop, mask4Int4,
                                    (i * sregyAlign + j * vectorLenB32));

            if constexpr ((HAS_ZEROPINTS2 || HAS_SCALES2)) {
                if constexpr (HAS_SCALES2) {
                    if constexpr (IS_SCALES_DIV) {
                        Div(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
                    } else {
                        Mul(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
                    }
                }
                if constexpr (HAS_ZEROPINTS2) {
                    Add(scales2ResultReg, scales2ResultReg, zeroPoints2Reg, pregCurLoop);
                }
                StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop, mask4Int4,
                                        (i * sregyAlign + j * vectorLenB32));
            }
#endif
        }
    }
}

// scales + zeropoints 逐元素加载的量化路径
template <typename T_X, typename T_SCALES, typename T_ZEROPOINTS, typename T_YDTYPE, bool HAS_BETA, bool HAS_ZEROPINTS2,
          bool HAS_ZEROPINTS1, bool HAS_SCALES2, bool IS_SCALES_DIV>
__simd_vf__ inline void RmsNormQuantV2QuantTensorVF(
    __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr, __ubuf__ T_X* gammaAddr, __ubuf__ T_X* betaAddr,
    __ubuf__ T_SCALES* scales1Addr, __ubuf__ T_SCALES* scales2Addr, __ubuf__ T_ZEROPOINTS* zeroPoints1Addr,
    __ubuf__ T_ZEROPOINTS* zeroPoints2Addr, __ubuf__ T_YDTYPE* y1Addr, __ubuf__ T_YDTYPE* y2Addr, uint16_t loopsA,
    uint16_t loopsR, int64_t numR, uint32_t sregxGammaBetaAlign, uint32_t sregyAlign, uint32_t vectorLenB32)
{
    RegTensor<float> xReg, rstdReg, gammaReg, betaReg;
    RegTensor<float> scales1Reg, zeroPoints1Reg, scales2Reg, zeroPoints2Reg;
    RegTensor<float> mul1Reg, mul2Reg;
    RegTensor<float> scales1ResultReg, scales2ResultReg;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg mask4Int4 = CreateMask<float, MaskPattern::H>();
    // ld scales and zeropoints
    for (uint16_t i = 0; i < loopsA; i++) {
        // ld rstd
        uint32_t sregElewiseNum = numR;
        LoadScalarForDtypeTIn(rstdAddr, rstdReg, pregFull, i);
        for (uint16_t j = 0; j < loopsR; j++) {
            MaskReg pregCurLoop = UpdateMask<float>(sregElewiseNum);
            LoadTensorForDtypeTIn(xAddr, xReg, pregCurLoop, (i * sregxGammaBetaAlign + j * vectorLenB32));
            Mul(mul1Reg, xReg, rstdReg, pregCurLoop);
            LoadTensorForDtypeTIn(gammaAddr, gammaReg, pregCurLoop, j * vectorLenB32);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            RmsNormQuantV2QuantTensor960Callee<T_X, T_SCALES, T_ZEROPOINTS, T_YDTYPE, HAS_BETA, HAS_ZEROPINTS1,
                                               HAS_ZEROPINTS2, HAS_SCALES2, IS_SCALES_DIV>(
                betaAddr, scales1Addr, scales2Addr, zeroPoints1Addr, zeroPoints2Addr, y1Addr, y2Addr, mul1Reg, gammaReg,
                betaReg, scales1Reg, scales2Reg, zeroPoints1Reg, zeroPoints2Reg, scales1ResultReg, scales2ResultReg,
                pregCurLoop, mask4Int4, i, j, sregyAlign, vectorLenB32);
#else
            Mul(mul2Reg, gammaReg, mul1Reg, pregCurLoop);
            if constexpr (HAS_BETA) {
                LoadTensorForDtypeTIn(betaAddr, betaReg, pregCurLoop, j * vectorLenB32);
                Add(mul2Reg, mul2Reg, betaReg, pregCurLoop);
            }
            LoadTensorForDtypeTIn(scales1Addr, scales1Reg, pregCurLoop, j * vectorLenB32);
            if constexpr (IS_SCALES_DIV) {
                Div(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
            } else {
                Mul(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
            }

            if constexpr (HAS_ZEROPINTS1) {
                LoadTensorForDtypeTIn(zeroPoints1Addr, zeroPoints1Reg, pregCurLoop, j * vectorLenB32);
                Add(scales1ResultReg, scales1ResultReg, zeroPoints1Reg, pregCurLoop);
            }

            StoreTensorForDtypeTOut(y1Addr, scales1ResultReg, pregCurLoop, mask4Int4,
                                    (i * sregyAlign + j * vectorLenB32));

            if constexpr ((HAS_ZEROPINTS2 || HAS_SCALES2)) {
                if constexpr (HAS_SCALES2) {
                    LoadTensorForDtypeTIn(scales2Addr, scales2Reg, pregCurLoop, j * vectorLenB32);
                    if constexpr (IS_SCALES_DIV) {
                        Div(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
                    } else {
                        Mul(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
                    }
                }
                if constexpr (HAS_ZEROPINTS2) {
                    LoadTensorForDtypeTIn(zeroPoints2Addr, zeroPoints2Reg, pregCurLoop, j * vectorLenB32);
                    Add(scales2ResultReg, scales2ResultReg, zeroPoints2Reg, pregCurLoop);
                }
                StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop, mask4Int4,
                                        (i * sregyAlign + j * vectorLenB32));
            }
#endif
        }
    }
}

} // namespace RmsNormQuantV2

#endif // RMS_NORM_QUANT_V2_VF_H_
