/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */
// 本文件仅供宿主头（*_regbase_*.h / *_base.h）包含，不可直接 include：
// 文件内使用的类型/常量（如 V_LENGTH、MeanVarLocalAddr）定义在宿头及其包含链上。

/*!
 * \file add_rms_norm_quant_vf.h
 * \brief AddRmsNormQuant 的 SIMD VF 计算段（__simd_vf__）与 VF 体内专用的
 * __simd_callee__ 辅助函数。
 *
 */

#ifndef ADD_RMS_NORM_QUANT_VF_H_
#define ADD_RMS_NORM_QUANT_VF_H_

#include "../add_rms_norm_quant_regbase_common.h"
#include "kernel_operator.h"
namespace AddRmsNormQuant {
using AscendC::Reg::Cast;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::MulDstAdd;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::UpdateMask;

// __simd_callee__ 辅助函数（自 KernelAddRmsNormQuantRegbasePerf
// 的私有成员迁出为自由函数， 仅被下方 VF 体内调用）

template <typename T_IN>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg,
                                                  uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else if constexpr (IsSameType<T_IN, int32_t>::value) {
        RegTensor<T_IN> xIn;
        LoadAlign<int32_t, LoadDist::DIST_NORM>(xIn, src + offset);
        Cast<float, T_IN, castTraitInt322Fp32>(dst, xIn, preg);
    } else {
        RegTensor<T_IN> xIn;
        LoadAlign<T_IN, LoadDist::DIST_UNPACK_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitF162F32>(dst, xIn, preg);
    }
}

template <typename T_OUT>
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T_OUT* dst, RegTensor<float>& xRegFp32, MaskReg& preg,
                                                    uint32_t offset)
{
    if constexpr (IsSameType<T_OUT, float>::value) {
        StoreAlign<T_OUT, StoreDist::DIST_NORM>(dst + offset, xRegFp32, preg);
    } else if constexpr (IsSameType<T_OUT, int8_t>::value) {
        RegTensor<T_OUT> xOut;
        RegTensor<half> xRegFp16;
        RegTensor<int32_t> xRegInt32;
        Cast<int32_t, float, castTraitFp322Int32>(xRegInt32, xRegFp32, preg);
        Cast<float, int32_t, castTraitInt322Fp32>(xRegFp32, xRegInt32, preg);
        Cast<half, float, castTraitFp322Fp16>(xRegFp16, xRegFp32, preg);
        Cast<T_OUT, half, castTraitFp162Int8>(xOut, xRegFp16, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK4_B32>(dst + offset, xOut, preg);
    } else if constexpr (IsSameType<T_OUT, fp8_e4m3fn_t>::value || IsSameType<T_OUT, fp8_e5m2_t>::value) {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitFp322Fp8>(xOut, xRegFp32, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK4_B32>(dst + offset, xOut, preg);
    } else if constexpr (IsSameType<T_OUT, hifloat8_t>::value) {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitFp322Hifp8>(xOut, xRegFp32, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK4_B32>(dst + offset, xOut, preg);
    } else {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitB322B16>(xOut, xRegFp32, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, xOut, preg);
    }
}

// ==== Ascend960/950 架构融合指令辅助 ====
// 以下 callee 函数体 = master 原 960 分支内容逐字搬入；
// 调用点保留 #if/#else 结构，950（A5）路径逐字不变

// 960 HAS_ZEROPOINTS1：y1 量化级联（!divMode 用 MulDstAdd<ZEROING> 融合
// mul2*scales1+zp1， divMode 用 QuantDiv+Add）
template <typename T_ZEROPOINTS, typename T_Y, bool DIV_MODE>
__simd_callee__ inline void AddRmsNormQuantY1ZeroPoints960Callee(
    __ubuf__ T_ZEROPOINTS* zeroPoints1Addr, __ubuf__ T_Y* y1Addr, RegTensor<float>& zeroPoints1Reg,
    RegTensor<float>& scales1Reg, RegTensor<float>& mul2Reg, RegTensor<float>& scales1ResultReg, MaskReg& pregCurLoop,
    uint32_t i, uint32_t j, uint32_t sregyAlign, uint32_t vectorLenB32)
{
    LoadTensorForDtypeTIn(zeroPoints1Addr, zeroPoints1Reg, pregCurLoop, static_cast<uint32_t>(j * vectorLenB32));
    if constexpr (!DIV_MODE) {
        MulDstAdd<float, MaskMergeMode::ZEROING>(scales1Reg, mul2Reg, zeroPoints1Reg, pregCurLoop);
        StoreTensorForDtypeTOut(y1Addr, scales1Reg, pregCurLoop,
                                static_cast<uint32_t>((i * sregyAlign + j * vectorLenB32)));
    } else {
        QuantDiv(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
        Add(scales1ResultReg, scales1ResultReg, zeroPoints1Reg, pregCurLoop);
        StoreTensorForDtypeTOut(y1Addr, scales1ResultReg, pregCurLoop,
                                static_cast<uint32_t>((i * sregyAlign + j * vectorLenB32)));
    }
}

// 960 HAS_ZEROPOINTS2：y2 量化级联（HAS_SCALE2 时 MulDstAdd/QuantDiv+Add，否则
// Axpy(mul2,1.0) 直存 zp2）
template <bool HAS_SCALE2, typename T_ZEROPOINTS, typename T_SCALES, typename T_Y, bool DIV_MODE>
__simd_callee__ inline void AddRmsNormQuantY2ZeroPoints960Callee(
    __ubuf__ T_ZEROPOINTS* zeroPoints2Addr, __ubuf__ T_SCALES* scales2Addr, __ubuf__ T_Y* y2Addr,
    RegTensor<float>& zeroPoints2Reg, RegTensor<float>& scales2Reg, RegTensor<float>& scales2ResultReg,
    RegTensor<float>& mul2Reg, MaskReg& pregCurLoop, uint32_t i, uint32_t j, uint32_t sregyAlign, uint32_t vectorLenB32)
{
    LoadTensorForDtypeTIn(zeroPoints2Addr, zeroPoints2Reg, pregCurLoop, static_cast<uint32_t>(j * vectorLenB32));
    if constexpr (HAS_SCALE2) {
        LoadTensorForDtypeTIn(scales2Addr, scales2Reg, pregCurLoop, static_cast<uint32_t>(j * vectorLenB32));
        if constexpr (!DIV_MODE) {
            MulDstAdd<float>(scales2Reg, mul2Reg, zeroPoints2Reg, pregCurLoop);
            StoreTensorForDtypeTOut(y2Addr, scales2Reg, pregCurLoop,
                                    static_cast<uint32_t>((i * sregyAlign + j * vectorLenB32)));
        } else {
            QuantDiv(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
            Add(scales2ResultReg, scales2ResultReg, zeroPoints2Reg, pregCurLoop);
            StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop,
                                    static_cast<uint32_t>((i * sregyAlign + j * vectorLenB32)));
        }
    } else {
        Axpy(zeroPoints2Reg, mul2Reg, float(1.0), pregCurLoop);
        StoreTensorForDtypeTOut(y2Addr, zeroPoints2Reg, pregCurLoop,
                                static_cast<uint32_t>((i * sregyAlign + j * vectorLenB32)));
    }
}

// （if constexpr 分支结构原样保留）：y = round2Int8(x * rstd * gamma * scales +
// zeropoints)
template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, bool HAS_SCALES, bool HAS_ZEROPOINTS,
          bool HAS_BETA, bool DIV_MODE, bool HAS_RESOUT, bool COMPUTE_FP32_SUM_ON_THE_FLY>
__simd_vf__ inline void AddRmsNormQuantComputeYVF(__ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                  __ubuf__ T_X* gammaAddr, __ubuf__ T_X* betaAddr,
                                                  __ubuf__ T_SCALES* scalesAddr, __ubuf__ T_ZEROPOINTS* zeroPointsAddr,
                                                  __ubuf__ T_Y* yAddr, __ubuf__ T_X* resOutAddr,
                                                  __ubuf__ float* xOutFp32Addr, __ubuf__ T_X* x2Addr,
                                                  uint32_t rstdOffset, uint32_t sreg, uint16_t repeatTimes)
{
    if constexpr (IsSameType<T_X, float>::value) {
        RegTensor<float> xReg, rstdReg, gammaReg, betaReg, scalesReg, zeroPointsReg;
        RegTensor<int32_t> yRegInt32;
        RegTensor<half> yRegFp16;
        RegTensor<T_Y> yReg;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            if constexpr (COMPUTE_FP32_SUM_ON_THE_FLY) {
                RegTensor<float> x1Fp32Reg, x2Fp32Reg;
                AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, V_LENGTH);
                LoadAlign(x1Fp32Reg, xAddr, arOff0);
                AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<T_X>(i, V_LENGTH);
                LoadAlign(x2Fp32Reg, x2Addr, arOff1);
                Add(xReg, x1Fp32Reg, x2Fp32Reg, maskReg);
            } else {
                AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, V_LENGTH);
                LoadAlign(xReg, xOutFp32Addr, arOff2);
            }
            AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<T_X>(i, V_LENGTH);
            LoadAlign(gammaReg, gammaAddr, arOff3);
            if constexpr (HAS_BETA) {
                AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<T_X>(i, V_LENGTH);
                LoadAlign(betaReg, betaAddr, arOff4);
            }
            if constexpr (HAS_SCALES) {
                AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<T_SCALES>(i, V_LENGTH);
                LoadAlign(scalesReg, scalesAddr, arOff5);
            }
            if constexpr (HAS_ZEROPOINTS) {
                AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<T_ZEROPOINTS>(i, V_LENGTH);
                LoadAlign(zeroPointsReg, zeroPointsAddr, arOff6);
            }
            Mul(xReg, xReg, rstdReg, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (!HAS_SCALES && HAS_ZEROPOINTS && !HAS_RESOUT && !HAS_BETA) {
                MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, gammaReg, zeroPointsReg, maskReg);
            } else
#endif
            {
                Mul(xReg, xReg, gammaReg, maskReg);
                if constexpr (HAS_RESOUT) {
                    AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<T_X>(i, V_LENGTH);
                    StoreAlign<float>(resOutAddr, xReg, arOff7, maskReg);
                }
                if constexpr (HAS_BETA) {
                    Add(xReg, xReg, betaReg, maskReg);
                }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                if constexpr (HAS_SCALES && HAS_ZEROPOINTS && !DIV_MODE) {
                    MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, scalesReg, zeroPointsReg, maskReg);
                } else
#endif
                {
                    if constexpr (HAS_SCALES) {
                        if constexpr (DIV_MODE) {
                            QuantDiv(xReg, xReg, scalesReg, maskReg);
                        } else {
                            Mul(xReg, xReg, scalesReg, maskReg);
                        }
                    }
                    if constexpr (HAS_ZEROPOINTS) {
                        Add(xReg, xReg, zeroPointsReg, maskReg);
                    }
                }
            }
            if constexpr (IsSameType<T_Y, int8_t>::value) {
                Cast<int32_t, float, castTraitFp322Int32>(yRegInt32, xReg, maskReg);
                Cast<float, int32_t, castTraitInt322Fp32>(xReg, yRegInt32, maskReg);
                Cast<half, float, castTraitFp322Fp16>(yRegFp16, xReg, maskReg);
                Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
            } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
                Cast<T_Y, float, castTraitFp322Fp8>(yReg, xReg, maskReg);
            } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                Cast<T_Y, float, castTraitFp322Hifp8>(yReg, xReg, maskReg);
            }

            AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<T_Y>(i, V_LENGTH);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr, yReg, arOff8, maskReg);
        }
    } else {
        RegTensor<T_X> gammaReg, betaReg;
        RegTensor<T_SCALES> scalesReg;
        RegTensor<T_ZEROPOINTS> zeroPointsReg;
        RegTensor<float> rstdReg;
        RegTensor<float> xRegFp32, gammaRegFp32, betaRegFp32, scalesRegFp32, zeroPointsRegFp32;
        RegTensor<int32_t> yRegInt32;
        RegTensor<half> yRegFp16;
        RegTensor<T_Y> yReg;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<T_X>(i, V_LENGTH);
            LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(gammaReg, gammaAddr, arOff9);
            if constexpr (HAS_BETA) {
                AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<T_X>(i, V_LENGTH);
                LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(betaReg, betaAddr, arOff10);
            }
            if constexpr (HAS_SCALES) {
                if constexpr (IsSameType<T_SCALES, float>::value) {
                    AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<T_SCALES>(i, V_LENGTH);
                    LoadAlign(scalesRegFp32, scalesAddr, arOff11);
                } else {
                    AscendC::Reg::AddrReg arOff12 = AscendC::Reg::CreateAddrReg<T_SCALES>(i, V_LENGTH);
                    LoadAlign<T_SCALES, LoadDist::DIST_UNPACK_B16>(scalesReg, scalesAddr, arOff12);
                }
            }
            if constexpr (HAS_ZEROPOINTS) {
                if constexpr (IsSameType<T_ZEROPOINTS, float>::value) {
                    AscendC::Reg::AddrReg arOff13 = AscendC::Reg::CreateAddrReg<T_ZEROPOINTS>(i, V_LENGTH);
                    LoadAlign(zeroPointsRegFp32, zeroPointsAddr, arOff13);
                } else if constexpr (IsSameType<T_ZEROPOINTS, int32_t>::value) {
                    AscendC::Reg::AddrReg arOff14 = AscendC::Reg::CreateAddrReg<T_ZEROPOINTS>(i, V_LENGTH);
                    LoadAlign(zeroPointsReg, zeroPointsAddr, arOff14);
                } else {
                    AscendC::Reg::AddrReg arOff15 = AscendC::Reg::CreateAddrReg<T_ZEROPOINTS>(i, V_LENGTH);
                    LoadAlign<T_ZEROPOINTS, LoadDist::DIST_UNPACK_B16>(zeroPointsReg, zeroPointsAddr, arOff15);
                }
            }
            Cast<float, T_X, NormCommon::castTraitB162B32>(gammaRegFp32, gammaReg, maskReg);
            if constexpr (HAS_BETA) {
                Cast<float, T_X, NormCommon::castTraitB162B32>(betaRegFp32, betaReg, maskReg);
            }
            if constexpr (!IsSameType<T_SCALES, float>::value && HAS_SCALES) {
                Cast<float, T_SCALES, NormCommon::castTraitB162B32>(scalesRegFp32, scalesReg, maskReg);
            }
            if constexpr (HAS_ZEROPOINTS) {
                if constexpr (IsSameType<T_ZEROPOINTS, int32_t>::value) {
                    Cast<float, T_ZEROPOINTS, castTraitInt322Fp32>(zeroPointsRegFp32, zeroPointsReg, maskReg);
                } else {
                    Cast<float, T_ZEROPOINTS, NormCommon::castTraitB162B32>(zeroPointsRegFp32, zeroPointsReg, maskReg);
                }
            }
            if constexpr (COMPUTE_FP32_SUM_ON_THE_FLY) {
                RegTensor<T_X> x1Reg, x2Reg;
                RegTensor<float> x1Fp32Reg, x2Fp32Reg;
                AscendC::Reg::AddrReg iOff = AscendC::Reg::CreateAddrReg<T_X>(i, V_LENGTH);
                LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(x1Reg, xAddr, iOff);
                LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(x2Reg, x2Addr, iOff);
                Cast<float, T_X, NormCommon::castTraitB162B32>(x1Fp32Reg, x1Reg, maskReg);
                Cast<float, T_X, NormCommon::castTraitB162B32>(x2Fp32Reg, x2Reg, maskReg);
                Add(xRegFp32, x1Fp32Reg, x2Fp32Reg, maskReg);
            } else {
                AscendC::Reg::AddrReg arOff18 = AscendC::Reg::CreateAddrReg<float>(i, V_LENGTH);
                LoadAlign<float>(xRegFp32, xOutFp32Addr, arOff18);
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (!HAS_SCALES && HAS_ZEROPOINTS && !HAS_RESOUT && !HAS_BETA) {
                MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(xRegFp32, gammaRegFp32, zeroPointsRegFp32,
                                                                       maskReg);
            } else
#endif
            {
                Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                if constexpr (HAS_RESOUT) {
                    RegTensor<T_X> resOutReg;
                    Cast<T_X, float, NormCommon::castTraitB322B16>(resOutReg, xRegFp32, maskReg);
                    AscendC::Reg::AddrReg arOff19 = AscendC::Reg::CreateAddrReg<T_X>(i, V_LENGTH);
                    StoreAlign<T_X, StoreDist::DIST_PACK_B32>(resOutAddr, resOutReg, arOff19, maskReg);
                }
                if constexpr (HAS_BETA) {
                    Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
                }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                if constexpr (HAS_SCALES && HAS_ZEROPOINTS && !DIV_MODE) {
                    MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(xRegFp32, scalesRegFp32, zeroPointsRegFp32,
                                                                           maskReg);
                } else
#endif
                {
                    if constexpr (HAS_SCALES) {
                        if constexpr (DIV_MODE) {
                            QuantDiv(xRegFp32, xRegFp32, scalesRegFp32, maskReg);
                        } else {
                            Mul(xRegFp32, xRegFp32, scalesRegFp32, maskReg);
                        }
                    }
                    if constexpr (HAS_ZEROPOINTS) {
                        Add(xRegFp32, xRegFp32, zeroPointsRegFp32, maskReg);
                    }
                }
            }
            if constexpr (IsSameType<T_Y, int8_t>::value) {
                Cast<int32_t, float, castTraitFp322Int32>(yRegInt32, xRegFp32, maskReg);
                Cast<float, int32_t, castTraitInt322Fp32>(xRegFp32, yRegInt32, maskReg);
                Cast<half, float, castTraitFp322Fp16>(yRegFp16, xRegFp32, maskReg);
                Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
            } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
                Cast<T_Y, float, castTraitFp322Fp8>(yReg, xRegFp32, maskReg);
            } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                Cast<T_Y, float, castTraitFp322Hifp8>(yReg, xRegFp32, maskReg);
            }
            AscendC::Reg::AddrReg arOff20 = AscendC::Reg::CreateAddrReg<T_Y>(i, V_LENGTH);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr, yReg, arOff20, maskReg);
        }
    }
}

// y = cast((x * rstd * gamma) */ scales + zeropints)
template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, uint64_t TILING_KEY, bool DIV_MODE>
__simd_vf__ inline void AddRmsNormQuantCalculateQuantVF(
    __ubuf__ float* xAddr, __ubuf__ float* rstdAddr, __ubuf__ T_X* gammaAddr, __ubuf__ T_SCALES* scales1Addr,
    __ubuf__ T_SCALES* scales2Addr, __ubuf__ T_ZEROPOINTS* zeroPoints1Addr, __ubuf__ T_ZEROPOINTS* zeroPoints2Addr,
    __ubuf__ T_X* betaAddr, __ubuf__ T_Y* y1Addr, __ubuf__ T_Y* y2Addr, __ubuf__ T_X* resOutAddr, uint16_t loopsA,
    uint16_t loopsR, int64_t baseN, uint32_t sregxGammaAlign, uint32_t sregyAlign, uint32_t vectorLenB32)
{
    // 与 KernelAddRmsNormQuantRegbasePerf 类内 HAS_* 宏完全一致的编译期开关
    constexpr bool HAS_BETA = (((TILING_KEY % 1000) / 100) == 1);
    constexpr bool HAS_RESOUT = ((TILING_KEY / 1000) == 2);
    constexpr uint64_t INPUT_KEY = ((TILING_KEY % 100) / 10);
    constexpr bool HAS_ZEROPOINTS1 = ((INPUT_KEY >> 2) % 2 == 1);
    constexpr bool HAS_SCALE2 = ((INPUT_KEY >> 1) % 2 == 1);
    constexpr bool HAS_ZEROPOINTS2 = (INPUT_KEY % 2 == 1);
    constexpr bool HAS_Y2 = (HAS_SCALE2 || HAS_ZEROPOINTS2);

    RegTensor<float> xReg, rstdReg, gammaReg, betaReg;
    RegTensor<float> scales1Reg, zeroPoints1Reg, scales2Reg, zeroPoints2Reg;
    RegTensor<float> mul1Reg, mul2Reg;
    RegTensor<float> scales1ResultReg, scales2ResultReg;
    // ld scales and zeropoints
    for (uint16_t i = 0; i < loopsA; i++) {
        // ld rstd
        uint32_t sregElewiseNum = baseN;
        AscendC::Reg::AddrReg rstdOff = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr, rstdOff);
        for (uint16_t j = 0; j < loopsR; j++) {
            MaskReg pregCurLoop = UpdateMask<float>(sregElewiseNum);
            LoadTensorForDtypeTIn(xAddr, xReg, pregCurLoop,
                                  static_cast<uint32_t>((i * sregxGammaAlign + j * vectorLenB32)));
            Mul(mul1Reg, xReg, rstdReg, pregCurLoop);
            LoadTensorForDtypeTIn(gammaAddr, gammaReg, pregCurLoop, static_cast<uint32_t>(j * vectorLenB32));
            Mul(mul2Reg, gammaReg, mul1Reg, pregCurLoop);
            if constexpr (HAS_RESOUT) {
                StoreTensorForDtypeTOut<T_X>(resOutAddr, mul2Reg, pregCurLoop,
                                             static_cast<uint32_t>((i * sregxGammaAlign + j * vectorLenB32)));
            }
            if constexpr (HAS_BETA) {
                LoadTensorForDtypeTIn(betaAddr, betaReg, pregCurLoop, static_cast<uint32_t>(j * vectorLenB32));
                Add(mul2Reg, mul2Reg, betaReg, pregCurLoop);
            }
            LoadTensorForDtypeTIn(scales1Addr, scales1Reg, pregCurLoop, static_cast<uint32_t>(j * vectorLenB32));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (HAS_ZEROPOINTS1) {
                AddRmsNormQuantY1ZeroPoints960Callee<T_ZEROPOINTS, T_Y, DIV_MODE>(
                    zeroPoints1Addr, y1Addr, zeroPoints1Reg, scales1Reg, mul2Reg, scales1ResultReg, pregCurLoop, i, j,
                    sregyAlign, vectorLenB32);
            } else
#endif
            {
                if constexpr (DIV_MODE) {
                    QuantDiv(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
                } else {
                    Mul(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
                }

                if constexpr (HAS_ZEROPOINTS1) {
                    LoadTensorForDtypeTIn(zeroPoints1Addr, zeroPoints1Reg, pregCurLoop,
                                          static_cast<uint32_t>(j * vectorLenB32));
                    Add(scales1ResultReg, scales1ResultReg, zeroPoints1Reg, pregCurLoop);
                }

                StoreTensorForDtypeTOut(y1Addr, scales1ResultReg, pregCurLoop,
                                        static_cast<uint32_t>((i * sregyAlign + j * vectorLenB32)));
            }

            if constexpr (HAS_Y2) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                if constexpr (HAS_ZEROPOINTS2) {
                    AddRmsNormQuantY2ZeroPoints960Callee<HAS_SCALE2, T_ZEROPOINTS, T_SCALES, T_Y, DIV_MODE>(
                        zeroPoints2Addr, scales2Addr, y2Addr, zeroPoints2Reg, scales2Reg, scales2ResultReg, mul2Reg,
                        pregCurLoop, i, j, sregyAlign, vectorLenB32);
                } else
#endif
                {
                    if constexpr (HAS_SCALE2) {
                        LoadTensorForDtypeTIn(scales2Addr, scales2Reg, pregCurLoop,
                                              static_cast<uint32_t>(j * vectorLenB32));
                        if constexpr (DIV_MODE) {
                            QuantDiv(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
                        } else {
                            Mul(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
                        }
                    } else {
                        Muls(scales2ResultReg, mul2Reg, float(1.0), pregCurLoop);
                    }
                    if constexpr (HAS_ZEROPOINTS2) {
                        LoadTensorForDtypeTIn(zeroPoints2Addr, zeroPoints2Reg, pregCurLoop,
                                              static_cast<uint32_t>(j * vectorLenB32));
                        Add(scales2ResultReg, scales2ResultReg, zeroPoints2Reg, pregCurLoop);
                    }
                    StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop,
                                            static_cast<uint32_t>((i * sregyAlign + j * vectorLenB32)));
                }
            }
        }
    }
}

} // namespace AddRmsNormQuant

#endif // ADD_RMS_NORM_QUANT_VF_H_
