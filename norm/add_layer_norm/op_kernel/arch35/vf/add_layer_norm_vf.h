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
 * \file add_layer_norm_vf.h
 * \brief AddLayerNorm 的 SIMD VF 计算段（__simd_vf__）与 VF 体内专用的 __simd_callee__ 辅助函数。
 *
 *
 * 本头文件依赖 add_layer_norm_regbase_common.h 先行引入的 NormCommon 符号
 * （reduce_common_regbase.h），只能从 add_layer_norm_regbase_common.h 包含，不可单独包含
 * （与 norm_common/op_kernel/reduce_common_regbase_vf.h 的包含约定一致）。
 */

#ifndef ADD_LAYER_NORM_VF_H
#define ADD_LAYER_NORM_VF_H

#include "kernel_operator.h"

// tiling-key bias mode macros (moved from add_layer_norm_regbase_common.h; expanded wherever a
// TILING_KEY template parameter is in scope)
#define IS_BIAS_ELEWISE ((TILING_KEY % 10) == 1)
#define IS_BIAS_BROADCAST ((TILING_KEY % 10) == 2)
#define IS_BIAS_NONE ((TILING_KEY % 10) == 0)

namespace AddLayerNorm {
using namespace AscendC;
using AscendC::Reg::AddrReg;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

constexpr AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr int32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float);

constexpr AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// ---------------------------------------------------------------------------
// __simd_callee__ 辅助函数
// - LoadInputsToRegWithBias / LoadInputsToRegWithBiasNone / LoadInputsToReg：自
//   add_layer_norm_regbase_common.h 迁入（普查确认全部调用点均位于 VF 体内，范围外算子
//   仅使用各自的本地变体），直接改标记。
// - LoadGammaBetaCallee / StoreRegToOutputCallee：common.h 中的 __aicore__ 原版
//   （LoadGammaBeta / StoreRegToOutput）被范围外算子（quantize_add_layer_norm）在
//   __aicore__ 上下文调用而保留不动，此处为 VF 体内调用建 __simd_callee__ 变体，
//   逻辑完全一致。
// ---------------------------------------------------------------------------

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBias(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                    __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst, MaskReg& preg,
                                                    uint32_t offset0, uint32_t offset1, uint32_t offset2)
{
    RegTensor<float> x1Fp32, x2Fp32, biasFp32;

    if constexpr (IsSameType<X2_TYPE, float>::value) {
        LoadAlign(x2Fp32, (__ubuf__ X2_TYPE*)x2Addr + offset1);
    } else {
        RegTensor<X2_TYPE> x2;
        LoadAlign<X2_TYPE, LoadDist::DIST_UNPACK_B16>(x2, (__ubuf__ X2_TYPE*)x2Addr + offset1);
        Cast<float, X2_TYPE, castTraitB162B32>(x2Fp32, x2, preg);
    }

    if constexpr (IsSameType<BIAS_TYPE, float>::value) {
        LoadAlign(biasFp32, (__ubuf__ BIAS_TYPE*)biasAddr + offset2);
    } else {
        RegTensor<BIAS_TYPE> bias;
        LoadAlign<BIAS_TYPE, LoadDist::DIST_UNPACK_B16>(bias, (__ubuf__ BIAS_TYPE*)biasAddr + offset2);
        Cast<float, BIAS_TYPE, castTraitB162B32>(biasFp32, bias, preg);
    }
    Add<float>(dst, x2Fp32, biasFp32, preg);

    if constexpr (IsSameType<X1_TYPE, float>::value) {
        LoadAlign(x1Fp32, (__ubuf__ X1_TYPE*)x1Addr + offset0);
    } else {
        RegTensor<X1_TYPE> x1;
        LoadAlign<X1_TYPE, LoadDist::DIST_UNPACK_B16>(x1, (__ubuf__ X1_TYPE*)x1Addr + offset0);
        Cast<float, X1_TYPE, castTraitB162B32>(x1Fp32, x1, preg);
    }
    Add<float>(dst, dst, x1Fp32, preg);
}

template <typename X1_TYPE, typename X2_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBiasNone(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                        RegTensor<float>& dst, MaskReg& preg, uint32_t offset0,
                                                        uint32_t offset1)
{
    RegTensor<float> x1Fp32, x2Fp32;

    if constexpr (IsSameType<X1_TYPE, float>::value) {
        LoadAlign(x1Fp32, (__ubuf__ X1_TYPE*)x1Addr + offset0);
    } else {
        RegTensor<X1_TYPE> x1;
        LoadAlign<X1_TYPE, LoadDist::DIST_UNPACK_B16>(x1, (__ubuf__ X1_TYPE*)x1Addr + offset0);
        Cast<float, X1_TYPE, castTraitB162B32>(x1Fp32, x1, preg);
    }

    if constexpr (IsSameType<X2_TYPE, float>::value) {
        LoadAlign(x2Fp32, (__ubuf__ X2_TYPE*)x2Addr + offset1);
    } else {
        RegTensor<X2_TYPE> x2;
        LoadAlign<X2_TYPE, LoadDist::DIST_UNPACK_B16>(x2, (__ubuf__ X2_TYPE*)x2Addr + offset1);
        Cast<float, X2_TYPE, castTraitB162B32>(x2Fp32, x2, preg);
    }
    Add<float>(dst, x1Fp32, x2Fp32, preg);
}

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__simd_callee__ inline void LoadInputsToReg(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                            __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst, MaskReg& preg,
                                            uint32_t offset0, uint32_t offset1, uint32_t offset2)
{
    if constexpr (IS_BIAS_NONE) {
        LoadInputsToRegWithBiasNone(x1Addr, x2Addr, dst, preg, offset0, offset1);
    } else {
        LoadInputsToRegWithBias(x1Addr, x2Addr, biasAddr, dst, preg, offset0, offset1, offset2);
    }
}

// ---------------------------------------------------------------------------
// AddrReg 寻址版（offset 由 CreateAddrReg 生成，dtype 分支与上方 offset 版逐字一致）
// ---------------------------------------------------------------------------

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBiasAddrReg(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                           __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst,
                                                           MaskReg& preg, AddrReg& offset0, AddrReg& offset1,
                                                           AddrReg& offset2)
{
    RegTensor<float> x1Fp32, x2Fp32, biasFp32;

    if constexpr (IsSameType<X2_TYPE, float>::value) {
        LoadAlign(x2Fp32, (__ubuf__ X2_TYPE*)x2Addr, offset1);
    } else {
        RegTensor<X2_TYPE> x2;
        LoadAlign<X2_TYPE, LoadDist::DIST_UNPACK_B16>(x2, (__ubuf__ X2_TYPE*)x2Addr, offset1);
        Cast<float, X2_TYPE, castTraitB162B32>(x2Fp32, x2, preg);
    }

    if constexpr (IsSameType<BIAS_TYPE, float>::value) {
        LoadAlign(biasFp32, (__ubuf__ BIAS_TYPE*)biasAddr, offset2);
    } else {
        RegTensor<BIAS_TYPE> bias;
        LoadAlign<BIAS_TYPE, LoadDist::DIST_UNPACK_B16>(bias, (__ubuf__ BIAS_TYPE*)biasAddr, offset2);
        Cast<float, BIAS_TYPE, castTraitB162B32>(biasFp32, bias, preg);
    }
    Add<float>(dst, x2Fp32, biasFp32, preg);

    if constexpr (IsSameType<X1_TYPE, float>::value) {
        LoadAlign(x1Fp32, (__ubuf__ X1_TYPE*)x1Addr, offset0);
    } else {
        RegTensor<X1_TYPE> x1;
        LoadAlign<X1_TYPE, LoadDist::DIST_UNPACK_B16>(x1, (__ubuf__ X1_TYPE*)x1Addr, offset0);
        Cast<float, X1_TYPE, castTraitB162B32>(x1Fp32, x1, preg);
    }
    Add<float>(dst, dst, x1Fp32, preg);
}

template <typename X1_TYPE, typename X2_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBiasNoneAddrReg(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                               RegTensor<float>& dst, MaskReg& preg, AddrReg& offset0,
                                                               AddrReg& offset1)
{
    RegTensor<float> x1Fp32, x2Fp32;

    if constexpr (IsSameType<X1_TYPE, float>::value) {
        LoadAlign(x1Fp32, (__ubuf__ X1_TYPE*)x1Addr, offset0);
    } else {
        RegTensor<X1_TYPE> x1;
        LoadAlign<X1_TYPE, LoadDist::DIST_UNPACK_B16>(x1, (__ubuf__ X1_TYPE*)x1Addr, offset0);
        Cast<float, X1_TYPE, castTraitB162B32>(x1Fp32, x1, preg);
    }

    if constexpr (IsSameType<X2_TYPE, float>::value) {
        LoadAlign(x2Fp32, (__ubuf__ X2_TYPE*)x2Addr, offset1);
    } else {
        RegTensor<X2_TYPE> x2;
        LoadAlign<X2_TYPE, LoadDist::DIST_UNPACK_B16>(x2, (__ubuf__ X2_TYPE*)x2Addr, offset1);
        Cast<float, X2_TYPE, castTraitB162B32>(x2Fp32, x2, preg);
    }
    Add<float>(dst, x1Fp32, x2Fp32, preg);
}

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__simd_callee__ inline void LoadInputsToRegAddrReg(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                   __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst, MaskReg& preg,
                                                   AddrReg& offset0, AddrReg& offset1, AddrReg& offset2)
{
    if constexpr (IS_BIAS_NONE) {
        LoadInputsToRegWithBiasNoneAddrReg(x1Addr, x2Addr, dst, preg, offset0, offset1);
    } else {
        LoadInputsToRegWithBiasAddrReg(x1Addr, x2Addr, biasAddr, dst, preg, offset0, offset1, offset2);
    }
}

template <typename T>
__simd_callee__ inline void LoadGammaBetaCallee(__ubuf__ T* gammaAddr, __ubuf__ T* betaAddr, RegTensor<float>& gamma,
                                                RegTensor<float>& beta, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> gammaFp16;
        RegTensor<half> betaFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(gammaFp16, (__ubuf__ half*)gammaAddr + offset);
        Cast<float, half, castTraitB162B32>(gamma, gammaFp16, preg);
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(betaFp16, (__ubuf__ half*)betaAddr + offset);
        Cast<float, half, castTraitB162B32>(beta, betaFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> gammaBf16;
        RegTensor<bfloat16_t> betaBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(gammaBf16, (__ubuf__ bfloat16_t*)gammaAddr + offset);
        Cast<float, bfloat16_t, castTraitB162B32>(gamma, gammaBf16, preg);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(betaBf16, (__ubuf__ bfloat16_t*)betaAddr + offset);
        Cast<float, bfloat16_t, castTraitB162B32>(beta, betaBf16, preg);
    } else {
        LoadAlign(gamma, (__ubuf__ float*)gammaAddr + offset);
        LoadAlign(beta, (__ubuf__ float*)betaAddr + offset);
    }
}

template <typename T>
__simd_callee__ inline void StoreRegToOutputCallee(__ubuf__ T* dstAddr, RegTensor<float>& src, MaskReg& preg,
                                                   uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> dst;
        Cast<half, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>((__ubuf__ half*)dstAddr + offset, dst, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> dst;
        Cast<bfloat16_t, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>((__ubuf__ bfloat16_t*)dstAddr + offset, dst, preg);
    } else {
        StoreAlign((__ubuf__ float*)dstAddr + offset, src, preg);
    }
}

template <typename T>
__simd_callee__ inline void StoreRegToOutputAddrRegCallee(__ubuf__ T* dstAddr, RegTensor<float>& src, MaskReg& preg,
                                                          AddrReg& offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> dst;
        Cast<half, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>((__ubuf__ half*)dstAddr, dst, offset, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> dst;
        Cast<bfloat16_t, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>((__ubuf__ bfloat16_t*)dstAddr, dst, offset, preg);
    } else {
        StoreAlign((__ubuf__ float*)dstAddr, src, offset, preg);
    }
}

// __simd_callee__ 变体 of add_layer_norm_regbase_common.h 的 CEIL_DIV（__aicore__ 原版保留给宿主代码）
__simd_callee__ inline int32_t CeilDivCallee(int32_t x, int32_t y) { return (y > 0) ? (x + y - 1) / y : 0; }

// __simd_callee__ 变体 of NormCommon::DichotomyAdd（norm_common 共享文件内的 __aicore__ 原版，
// 被本仓多个算子的非 VF 上下文共用，不动；此处按模式 B 为 VF 体内调用建本仓变体，逻辑完全一致）
__simd_callee__ inline void DichotomyAddCallee(RegTensor<float>& dstReg, __local_mem__ float* src, uint16_t outerLoop,
                                               uint16_t innerLoop, uint32_t lastNum)
{
    RegTensor<float> tmpReg1;
    RegTensor<float> tmpReg2;
    RegTensor<float> tmpReg3;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t k = 0; k < outerLoop; k++) {
        innerLoop = innerLoop / NormCommon::DICHOTOMY_ADD_COEFF;
        for (uint16_t i = 0; i < innerLoop; i++) {
            DataCopy(tmpReg1, src + i * NormCommon::V_LENGTH);
            DataCopy(tmpReg2, src + (i + innerLoop) * NormCommon::V_LENGTH);
            Add(tmpReg3, tmpReg1, tmpReg2, pregMain);
            DataCopy(src + i * NormCommon::V_LENGTH, tmpReg3, pregMain);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    uint32_t sreg0 = lastNum;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    DataCopy(tmpReg3, src);
    ReduceSum(dstReg, tmpReg3, pregLoop);
}

// ---------------------------------------------------------------------------
// VF 体（__simd_vf__），由宿主薄包装经 asc_vf_call 启动
// ---------------------------------------------------------------------------

// ======================= add_layer_norm_regbase_common.h =======================

// ======================= add_layer_norm_regbase_welford.h =======================

// ======================= add_layer_norm_regbase_full_load.h =======================

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY, bool isMix>
__simd_vf__ inline void VFAddFrontendVF(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                        __ubuf__ BIAS_TYPE* biasAddr, __ubuf__ BIAS_TYPE* xOutAddr,
                                        __ubuf__ float* x32Addr, uint16_t rowsCount, uint32_t vlFp32,
                                        uint32_t colsPerLoop, uint16_t colsLoopCount, uint32_t colsPerLoopAlign,
                                        uint32_t colsPerLoopAlignB16, uint32_t colsPerLoopAlignB32,
                                        uint32_t colsPerLoopAlignBias)
{
    RegTensor<float> x;
    MaskReg pregLoop;
    for (uint16_t k = 0; k < rowsCount; k++) {
        uint32_t sreg0 = colsPerLoop;
        for (uint16_t i = 0; i < colsLoopCount; i++) {
            pregLoop = UpdateMask<float>(sreg0);
            if constexpr (isMix) {
                AddrReg x1Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlignB16);
                AddrReg x2Off = CreateAddrReg<X2_TYPE>(i, vlFp32, k, colsPerLoopAlignB16);
                if constexpr (IS_BIAS_BROADCAST) {
                    AddrReg biasOff = CreateAddrReg<BIAS_TYPE>(i, vlFp32);
                    LoadInputsToRegAddrReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(x1Addr, x2Addr, biasAddr, x,
                                                                                    pregLoop, x1Off, x2Off, biasOff);
                } else {
                    AddrReg biasOff = CreateAddrReg<BIAS_TYPE>(i, vlFp32, k, colsPerLoopAlignB16);
                    LoadInputsToRegAddrReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(x1Addr, x2Addr, biasAddr, x,
                                                                                    pregLoop, x1Off, x2Off, biasOff);
                }
                AddrReg xOutOff = CreateAddrReg<BIAS_TYPE>(i, vlFp32, k, colsPerLoopAlignBias);
                StoreRegToOutputAddrRegCallee(xOutAddr, x, pregLoop, xOutOff);
                AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlignB32);
                StoreAlign(x32Addr, x, x32Off, pregLoop);
            } else {
                AddrReg x1Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                AddrReg x2Off = CreateAddrReg<X2_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                if constexpr (IS_BIAS_BROADCAST) {
                    AddrReg biasOff = CreateAddrReg<BIAS_TYPE>(i, vlFp32);
                    LoadInputsToRegAddrReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(x1Addr, x2Addr, biasAddr, x,
                                                                                    pregLoop, x1Off, x2Off, biasOff);
                } else {
                    AddrReg biasOff = CreateAddrReg<BIAS_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                    LoadInputsToRegAddrReg<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(x1Addr, x2Addr, biasAddr, x,
                                                                                    pregLoop, x1Off, x2Off, biasOff);
                }
                AddrReg xOutOff = CreateAddrReg<BIAS_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                StoreRegToOutputAddrRegCallee(xOutAddr, x, pregLoop, xOutOff);
                AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
                StoreAlign(x32Addr, x, x32Off, pregLoop);
            }
        }
    }
}

} // namespace AddLayerNorm

#endif // ADD_LAYER_NORM_VF_H
