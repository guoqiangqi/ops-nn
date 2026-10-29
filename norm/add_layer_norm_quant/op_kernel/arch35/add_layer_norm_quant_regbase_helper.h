/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file add_layer_norm_quant_regbase_helper.h
 * \brief
 */

#ifndef ADD_LAYER_NORM_QUANT_REGBASE_COMMON_H
#define ADD_LAYER_NORM_QUANT_REGBASE_COMMON_H

#include "../../add_layer_norm/arch35/add_layer_norm_regbase_common.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <cmath>

namespace AddLayerNormQuantRegbase {
using namespace AddLayerNorm;
using namespace AscendC;
using AscendC::Reg::Add;
using AscendC::Reg::Cast;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::Truncate;
using AscendC::Reg::UpdateMask;

#define SCALE1_CODE 0x8
#define SCALE2_CODE 0x4
#define OFFSET1_CODE 0x2
#define OFFSET2_CODE 0x1

#define IS_SCALE1_EXIST ((OPT_CODE & SCALE1_CODE) > 0)
#define IS_SCALE2_EXIST ((OPT_CODE & SCALE2_CODE) > 0)
#define IS_OFFSET1_EXIST ((OPT_CODE & OFFSET1_CODE) > 0)
#define IS_OFFSET2_EXIST ((OPT_CODE & OFFSET2_CODE) > 0)

#define IS_DIV_SCALE (((TILING_KEY / 10) % 10) == 1)

#define CONST_CONDITIONAL_EXPR(_cond, _expr) \
    if constexpr (_cond) {                   \
        _expr;                               \
    }

#define CONST_CONDITIONAL_ASSIGN(_cond, _var, _expr) \
    if constexpr (_cond) {                           \
        _var = _expr;                                \
    }

// fake class members:
constexpr uint32_t vlFp32_ = GetVecLen() / sizeof(float);
constexpr uint32_t blockSize_ = GetDataBlockSizeInBytes();

constexpr AscendC::Reg::CastTrait quantCastTraitF32ToS32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait quantCastTraitS32ToF32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_TRUNC,
};

constexpr AscendC::Reg::CastTrait quantCastTraitF32ToF16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait quantCastTraitF16ToS8 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_TRUNC,
};

constexpr AscendC::Reg::DivSpecificMode divHighPrecMode = {
    AscendC::Reg::MaskMergeMode::ZEROING,
    true,
};

constexpr uint32_t FLOAT_BLOCK_ELEM = blockSize_ / sizeof(float);
constexpr float ZERO_ME = 0.0;

constexpr int32_t ONE = 1;
constexpr int32_t TWO = 2;
constexpr int32_t FOUR = 4;

template <HardEvent ent>
__aicore__ inline void SimpleNativePipeSync()
{
    event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(ent));
    SetFlag<ent>(event);
    WaitFlag<ent>(event);
}

// 仅被 VF 体内调用的辅助函数（原 __aicore__ 标记改为
// __simd_callee__，签名不变）
template <typename T>
__simd_callee__ inline void LoadQuantParams(__ubuf__ T* ubAddr, RegTensor<float>& dstTensor, MaskReg& preg,
                                            uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dstTensor, (__ubuf__ float*)ubAddr + offset);
    } else {
        RegTensor<T> dstB16;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(dstB16, (__ubuf__ T*)ubAddr + offset);
        Cast<float, T, castTraitB162B32>(dstTensor, dstB16, preg);
    }
}

__simd_callee__ inline void Round2Int8(RegTensor<int8_t>& dstTensor, RegTensor<float>& srcTensor, MaskReg& preg)
{
    RegTensor<half> tmpFp16;
    RegTensor<float> tmpFp32;
    Truncate<float, RoundMode::CAST_RINT>(tmpFp32, srcTensor, preg);
    Cast<half, float, quantCastTraitF32ToF16>(tmpFp16, tmpFp32, preg);
    Cast<int8_t, half, quantCastTraitF16ToS8>(dstTensor, tmpFp16, preg);
}

__simd_callee__ inline void ComputeDynamicQuantWithSmooth(RegTensor<int8_t>& dst, RegTensor<float>& src,
                                                          RegTensor<float>& smooth, RegTensor<float>& scale,
                                                          MaskReg& preg)
{
    RegTensor<float> sx;
    Mul(sx, src, smooth, preg);
    Div(sx, sx, scale, preg);
    Round2Int8(dst, sx, preg);
}

__simd_callee__ inline void ComputeDynamicQuantWithOutSmooth(RegTensor<int8_t>& dst, RegTensor<float>& src,
                                                             RegTensor<float>& scale, MaskReg& preg)
{
    RegTensor<float> sx;
    Div(sx, src, scale, preg);
    Round2Int8(dst, sx, preg);
}

template <typename X1_TYPE>
struct MeanVarLocalAddr {
    __ubuf__ X1_TYPE* x1Addr;
    __ubuf__ X1_TYPE* x2Addr;
    __ubuf__ X1_TYPE* biasAddr = nullptr;
    __ubuf__ X1_TYPE* xOutAddr;
    __ubuf__ float* x32Addr;
    __ubuf__ float* meanAddr;
    __ubuf__ float* varAddr;
};

template <typename X1_TYPE, int32_t TILING_KEY>
__aicore__ inline MeanVarLocalAddr<X1_TYPE> GetMeanVarLocalAddr(
    LocalTensor<X1_TYPE>& x1Local, LocalTensor<X1_TYPE>& x2Local, LocalTensor<X1_TYPE>& biasLocal,
    LocalTensor<X1_TYPE>& xOutLocal, LocalTensor<float>& x32Local, LocalTensor<float>& meanLocal,
    LocalTensor<float>& varLocal)
{
    MeanVarLocalAddr<X1_TYPE> localAddr;
    localAddr.x1Addr = (__ubuf__ X1_TYPE*)x1Local[0].GetPhyAddr();
    localAddr.x2Addr = (__ubuf__ X1_TYPE*)x2Local[0].GetPhyAddr();
    if constexpr ((IS_BIAS_ELEWISE || IS_BIAS_BROADCAST)) {
        localAddr.biasAddr = (__ubuf__ X1_TYPE*)biasLocal[0].GetPhyAddr();
    }
    localAddr.xOutAddr = (__ubuf__ X1_TYPE*)xOutLocal[0].GetPhyAddr();
    localAddr.x32Addr = (__ubuf__ float*)x32Local[0].GetPhyAddr();
    localAddr.meanAddr = (__ubuf__ float*)meanLocal[0].GetPhyAddr();
    localAddr.varAddr = (__ubuf__ float*)varLocal[0].GetPhyAddr();
    return localAddr;
}

template <typename T>
__aicore__ inline DataCopyPadExtParams<T> MakeZeroPadParams(int32_t copyLen, int32_t blockSize)
{
    int32_t copyLenAlign = BLOCK_ALIGN(copyLen * sizeof(T), blockSize) / sizeof(T);
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = true;
    padParams.paddingValue = static_cast<T>(0.0);
    padParams.rightPadding = copyLenAlign - copyLen;
    return padParams;
}

template <typename T>
__aicore__ inline DataCopyExtParams MakeDataCopyParams(int32_t copyLen, uint16_t blockCount = 1, uint16_t dstStride = 0,
                                                       uint16_t srcStride = 0)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = blockCount;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = srcStride;
    dataCopyParams.dstStride = dstStride;
    return dataCopyParams;
}

template <typename X1_TYPE, typename GammaQueue, typename BetaQueue>
__aicore__ inline void CopyGammaAndBetaToUBCommon(LocalTensor<X1_TYPE> gammaLocal, LocalTensor<X1_TYPE> betaLocal,
                                                  GlobalTensor<X1_TYPE>& gammaGm, GlobalTensor<X1_TYPE>& betaGm,
                                                  GammaQueue& gammaQueue, BetaQueue& betaQueue, int64_t offset,
                                                  int32_t copyLen, int32_t blockSize)
{
    DataCopyPadExtParams<X1_TYPE> padParams = MakeZeroPadParams<X1_TYPE>(copyLen, blockSize);
    DataCopyExtParams dataCopyParams = MakeDataCopyParams<X1_TYPE>(copyLen);
    DataCopyPad(betaLocal, betaGm[offset], dataCopyParams, padParams);
    betaQueue.EnQue(betaLocal);
    DataCopyPad(gammaLocal, gammaGm[offset], dataCopyParams, padParams);
    gammaQueue.EnQue(gammaLocal);
}

} // namespace AddLayerNormQuantRegbase

#include "vf/add_layer_norm_quant_vf.h"

namespace AddLayerNormQuantRegbase {

// AddLayerNormCommon
template <typename X1_TYPE, int32_t TILING_KEY>
__aicore__ inline void VFCalcMeanVarFast(LocalTensor<X1_TYPE>& x1Local, LocalTensor<X1_TYPE>& x2Local,
                                         LocalTensor<X1_TYPE>& biasLocal, LocalTensor<X1_TYPE>& xOutLocal,
                                         LocalTensor<float>& x32Local, LocalTensor<float>& meanLocal,
                                         LocalTensor<float>& varLocal, uint16_t rowsCount, int64_t powerOfTwo,
                                         uint32_t colsPerLoop, uint32_t colsPerLoopAlign, uint32_t vlFp32)
{
    // Set phy addr
    MeanVarLocalAddr<X1_TYPE> localAddr = GetMeanVarLocalAddr<X1_TYPE, TILING_KEY>(
        x1Local, x2Local, biasLocal, xOutLocal, x32Local, meanLocal, varLocal);

    // Compute VF params
    float colsNumFp = static_cast<float>(colsPerLoop);
    uint16_t rowsLoopCount = CEIL_DIV(rowsCount, vlFp32);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    colsNumFp = 1.0f / static_cast<float>(colsPerLoop);
#endif

    asc_vf_call<AddLayerNormQuantMeanVarFastVF<X1_TYPE, TILING_KEY>>(localAddr, colsNumFp, rowsCount, colsPerLoop,
                                                                     colsPerLoopAlign);
}

// 9201/9202 专用 VFCalcMean / VFCalcVar（master b1feeebbd..origin/master
// 新增函数， 按 VF 范式抽取：块外标量由宿主计算后传参，Load/Store helper 改用
// __simd_callee__ /
template <typename X1_TYPE, int32_t TILING_KEY, int32_t LAST_LOOP_NUMS>
__simd_vf__ inline void AddLayerNormQuantCalcMeanVF(
    MeanVarLocalAddr<X1_TYPE> localAddr, __ubuf__ float* binaryAddAddr, float colsNumFp, uint16_t rowsCount,
    uint32_t colsPerLoopAlign, uint32_t vlFp32, uint32_t binaryAddOffset, uint32_t binaryAddRemainder,
    uint16_t binaryAddRemainderLoop, uint16_t halfBinaryWithOutAddQuotientLoop,
    uint16_t remainBinaryWithOutAddQuotientLoop, uint16_t tailBinaryWithOutAddQuotientLoop, uint16_t halfRowsCount,
    uint16_t remainRowsCount, uint16_t tailRowsCount, uint32_t firstVcaddNum, uint32_t firstVcaddNumCeilAlign)
{
    RegTensor<float> x;
    RegTensor<float> meanTemp;
    RegTensor<float> meanTemp1;
    RegTensor<float> meanTemp2;
    RegTensor<float> mean;
    RegTensor<float> mean1;
    RegTensor<float> mean2;

    RegTensor<float> binaryAddQ; // 头
    RegTensor<float> binaryAddR; // 尾
    RegTensor<float> vlMean;
    RegTensor<float> vlMean1;
    RegTensor<float> vlMean2;

    RegTensor<float> colsNum;

    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    Duplicate(colsNum, colsNumFp, pregFull);

    // 先循环A（aubfactor），再循环尾块
    for (uint16_t k = 0; k < rowsCount; k++) {
        uint32_t sreg0 = binaryAddRemainder;
        for (uint16_t i = 0; i < binaryAddRemainderLoop; i++) {
            pregLoop = UpdateMask<float>(sreg0);
            AddrReg x1Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
            AddrReg x2Off = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
            if constexpr (IS_BIAS_BROADCAST) {
                AddrReg biasOff = CreateAddrReg<X1_TYPE>(i, vlFp32);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(localAddr.x1Addr, localAddr.x2Addr,
                                                                                    localAddr.biasAddr, binaryAddQ,
                                                                                    pregFull, x1Off, x2Off, biasOff);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + binaryAddOffset, localAddr.x2Addr + binaryAddOffset,
                    localAddr.biasAddr + binaryAddOffset, binaryAddR, pregLoop, x1Off, x2Off, biasOff);
            } else {
                AddrReg biasOff = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(localAddr.x1Addr, localAddr.x2Addr,
                                                                                    localAddr.biasAddr, binaryAddQ,
                                                                                    pregFull, x1Off, x2Off, biasOff);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + binaryAddOffset, localAddr.x2Addr + binaryAddOffset,
                    localAddr.biasAddr + binaryAddOffset, binaryAddR, pregLoop, x1Off, x2Off, biasOff);
            }
            AddrReg xOutOff = CreateAddrReg<X1_TYPE>(i, vlFp32, k, colsPerLoopAlign);
            StoreRegToOutputAddrRegCallee(localAddr.xOutAddr, binaryAddQ, pregFull, xOutOff);
            StoreRegToOutputAddrRegCallee(localAddr.xOutAddr + binaryAddOffset, binaryAddR, pregLoop, xOutOff);
            AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
            StoreAlign(localAddr.x32Addr, binaryAddQ, x32Off, pregFull);
            StoreAlign(localAddr.x32Addr + binaryAddOffset, binaryAddR, x32Off, pregLoop);

            Mul(binaryAddQ, binaryAddQ, colsNum, pregFull);
            Mul(binaryAddR, binaryAddR, colsNum, pregLoop);

            Add(binaryAddQ, binaryAddQ, binaryAddR, pregFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean, binaryAddQ, pregFull);
            AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(k, firstVcaddNumCeilAlign);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)binaryAddAddr + i, vlMean, arOff0,
                                                                 pregMerge);
        }
        uint32_t pairStride = TWO * vlFp32;
        uint32_t pairBase = static_cast<uint32_t>(binaryAddRemainderLoop * vlFp32);
        for (uint16_t i = 0; i < halfBinaryWithOutAddQuotientLoop; i++) {
            AddrReg x1Off = CreateAddrReg<X1_TYPE>(i, pairStride, k, colsPerLoopAlign);
            AddrReg x2Off = CreateAddrReg<X1_TYPE>(i, pairStride, k, colsPerLoopAlign);
            if constexpr (IS_BIAS_BROADCAST) {
                AddrReg biasOff = CreateAddrReg<X1_TYPE>(i, pairStride);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + pairBase, localAddr.x2Addr + pairBase, localAddr.biasAddr + pairBase, binaryAddQ,
                    pregFull, x1Off, x2Off, biasOff);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + pairBase + vlFp32, localAddr.x2Addr + pairBase + vlFp32,
                    localAddr.biasAddr + pairBase + vlFp32, binaryAddR, pregFull, x1Off, x2Off, biasOff);
            } else {
                AddrReg biasOff = CreateAddrReg<X1_TYPE>(i, pairStride, k, colsPerLoopAlign);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + pairBase, localAddr.x2Addr + pairBase, localAddr.biasAddr + pairBase, binaryAddQ,
                    pregFull, x1Off, x2Off, biasOff);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + pairBase + vlFp32, localAddr.x2Addr + pairBase + vlFp32,
                    localAddr.biasAddr + pairBase + vlFp32, binaryAddR, pregFull, x1Off, x2Off, biasOff);
            }
            AddrReg xOutOff = CreateAddrReg<X1_TYPE>(i, pairStride, k, colsPerLoopAlign);
            StoreRegToOutputAddrRegCallee(localAddr.xOutAddr + pairBase, binaryAddQ, pregFull, xOutOff);
            StoreRegToOutputAddrRegCallee(localAddr.xOutAddr + pairBase + vlFp32, binaryAddR, pregFull, xOutOff);
            AddrReg x32Off = CreateAddrReg<float>(i, pairStride, k, colsPerLoopAlign);
            StoreAlign(localAddr.x32Addr + pairBase, binaryAddQ, x32Off, pregFull);
            StoreAlign(localAddr.x32Addr + pairBase + vlFp32, binaryAddR, x32Off, pregFull);

            Mul(binaryAddQ, binaryAddQ, colsNum, pregFull);
            Mul(binaryAddR, binaryAddR, colsNum, pregFull);

            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean1, binaryAddQ, pregFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean2, binaryAddR, pregFull);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)binaryAddAddr +
                 static_cast<uint32_t>(k * firstVcaddNumCeilAlign + binaryAddRemainderLoop + TWO * i)),
                vlMean1, pregMerge);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)binaryAddAddr +
                 static_cast<uint32_t>(k * firstVcaddNumCeilAlign + binaryAddRemainderLoop + TWO * i + ONE)),
                vlMean2, pregMerge);
        }
        for (uint16_t i = 0; i < tailBinaryWithOutAddQuotientLoop; i++) {
            uint32_t tailBase = static_cast<uint32_t>((remainBinaryWithOutAddQuotientLoop + binaryAddRemainderLoop) *
                                                      vlFp32);
            AddrReg kOff = CreateAddrReg<X1_TYPE>(k, colsPerLoopAlign);
            if constexpr (IS_BIAS_BROADCAST) {
                AddrReg biasOff = CreateAddrReg<X1_TYPE>(0, 0);
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + tailBase, localAddr.x2Addr + tailBase, localAddr.biasAddr + tailBase, x,
                    pregFull, kOff, kOff, biasOff);
            } else {
                LoadInputsToRegAddrRegCallee<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                    localAddr.x1Addr + tailBase, localAddr.x2Addr + tailBase, localAddr.biasAddr + tailBase, x,
                    pregFull, kOff, kOff, kOff);
            }
            AddrReg xOutOff = CreateAddrReg<X1_TYPE>(k, colsPerLoopAlign);
            StoreRegToOutputAddrRegCallee(localAddr.xOutAddr + tailBase, x, pregFull, xOutOff);
            AddrReg x32Off = CreateAddrReg<float>(k, colsPerLoopAlign);
            StoreAlign(localAddr.x32Addr + tailBase, x, x32Off, pregFull);
            Mul(x, x, colsNum, pregFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean1, x, pregFull);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)binaryAddAddr +
                 static_cast<uint32_t>(k * firstVcaddNumCeilAlign + binaryAddRemainderLoop +
                                       remainBinaryWithOutAddQuotientLoop)),
                vlMean1, pregMerge);
        }
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    if constexpr (LAST_LOOP_NUMS == 1) {
        uint32_t sregSecondReduce = firstVcaddNum;
        MaskReg pregLast = UpdateMask<float>(sregSecondReduce);
        for (uint16_t k = 0; k < halfRowsCount; k++) {
            LoadAlign(meanTemp1, binaryAddAddr + static_cast<uint32_t>(TWO * k * firstVcaddNumCeilAlign));
            LoadAlign(meanTemp2, binaryAddAddr + static_cast<uint32_t>((TWO * k + ONE) * firstVcaddNumCeilAlign));
            Reduce<AscendC::Reg::ReduceType::SUM>(mean1, meanTemp1, pregLast);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean2, meanTemp2, pregLast);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.meanAddr + static_cast<uint32_t>(TWO * k)), mean1, pregMerge);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.meanAddr + static_cast<uint32_t>(TWO * k + ONE)), mean2, pregMerge);
        }
        for (uint16_t k = 0; k < tailRowsCount; k++) {
            LoadAlign(meanTemp, binaryAddAddr + static_cast<uint32_t>(remainRowsCount * firstVcaddNumCeilAlign));
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanTemp, pregLast);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.meanAddr + static_cast<uint32_t>(remainRowsCount)), mean, pregMerge);
        }
    } else if constexpr (LAST_LOOP_NUMS == 2) {
        uint32_t sregSecondReduce = firstVcaddNum - vlFp32;
        MaskReg pregLast = UpdateMask<float>(sregSecondReduce);
        for (uint16_t k = 0; k < halfRowsCount; k++) {
            LoadAlign(meanTemp1, binaryAddAddr + static_cast<uint32_t>(TWO * k * firstVcaddNumCeilAlign));
            LoadAlign(meanTemp2, binaryAddAddr + static_cast<uint32_t>((TWO * k + ONE) * firstVcaddNumCeilAlign));
            LoadAlign(binaryAddQ, binaryAddAddr + static_cast<uint32_t>(TWO * k * firstVcaddNumCeilAlign + vlFp32));
            LoadAlign(binaryAddR,
                      binaryAddAddr + static_cast<uint32_t>((TWO * k + ONE) * firstVcaddNumCeilAlign + vlFp32));
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(meanTemp1, meanTemp1, binaryAddQ, pregLast);
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(meanTemp2, meanTemp2, binaryAddR, pregLast);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean1, meanTemp1, pregLast);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean2, meanTemp2, pregLast);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.meanAddr + static_cast<uint32_t>(TWO * k)), mean1, pregMerge);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.meanAddr + static_cast<uint32_t>(TWO * k + ONE)), mean2, pregMerge);
        }
        for (uint16_t k = 0; k < tailRowsCount; k++) {
            LoadAlign(binaryAddQ, binaryAddAddr + static_cast<uint32_t>(remainRowsCount * firstVcaddNumCeilAlign));
            LoadAlign(binaryAddR,
                      binaryAddAddr + static_cast<uint32_t>(remainRowsCount * firstVcaddNumCeilAlign + vlFp32));
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(binaryAddQ, binaryAddQ, binaryAddR, pregLast);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, binaryAddQ, pregFull);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.meanAddr + static_cast<uint32_t>(remainRowsCount)), mean, pregMerge);
        }
    } else {
        for (uint16_t k = 0; k < rowsCount; k++) {
            AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(k, firstVcaddNumCeilAlign);
            LoadAlign(meanTemp1, binaryAddAddr, arOff1);
            AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(k, firstVcaddNumCeilAlign);
            LoadAlign(meanTemp2, binaryAddAddr + vlFp32, arOff2);
            LoadAlign(binaryAddQ, binaryAddAddr + static_cast<uint32_t>(k * firstVcaddNumCeilAlign + vlFp32 * 2));
            LoadAlign(binaryAddR, binaryAddAddr + static_cast<uint32_t>(k * firstVcaddNumCeilAlign + vlFp32 * 3));
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(meanTemp1, meanTemp1, meanTemp2, pregFull);
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(binaryAddQ, binaryAddQ, binaryAddR, pregFull);
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(meanTemp1, meanTemp1, binaryAddQ, pregFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanTemp1, pregFull);
            AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(k, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)localAddr.meanAddr, mean, arOff3,
                                                                 pregMerge);
        }
    }
}

template <typename X1_TYPE, int32_t TILING_KEY, int32_t LAST_LOOP_NUMS>
__aicore__ inline void VFCalcMean(MeanVarLocalAddr<X1_TYPE>& localAddr, __ubuf__ float* binaryAddAddr,
                                  uint16_t rowsCount, uint32_t colsPerLoop, uint32_t colsPerLoopAlign, uint32_t vlFp32,
                                  uint32_t binaryAddOffset)
{
    float colsNumFp = 1.0f / static_cast<float>(colsPerLoop);

    uint32_t binaryAddRemainder = colsPerLoop - binaryAddOffset;            // R - 向下的2幂次
    uint16_t binaryAddRemainderLoop = CEIL_DIV(binaryAddRemainder, vlFp32); // reg中尾块的循环次数
    uint16_t binaryAddQuotientLoop = CEIL_DIV(binaryAddOffset, vlFp32);     // 2的幂次的循环次数
    uint16_t binaryWithOutAddQuotientLoop = binaryAddQuotientLoop - binaryAddRemainderLoop; // 剩余块的循环次数
    uint16_t halfBinaryWithOutAddQuotientLoop = binaryWithOutAddQuotientLoop / TWO;
    uint16_t remainBinaryWithOutAddQuotientLoop = halfBinaryWithOutAddQuotientLoop * TWO;
    uint16_t tailBinaryWithOutAddQuotientLoop = binaryWithOutAddQuotientLoop - remainBinaryWithOutAddQuotientLoop;

    uint16_t halfRowsCount = rowsCount / TWO;
    uint16_t remainRowsCount = halfRowsCount * TWO;
    uint16_t tailRowsCount = rowsCount - remainRowsCount;

    uint32_t firstVcaddNum = CEIL_DIV(binaryAddOffset, vlFp32);
    uint32_t firstVcaddNumCeilAlign = static_cast<uint32_t>((firstVcaddNum + FLOAT_BLOCK_ELEM - 1) / FLOAT_BLOCK_ELEM *
                                                            FLOAT_BLOCK_ELEM);

    asc_vf_call<AddLayerNormQuantCalcMeanVF<X1_TYPE, TILING_KEY, LAST_LOOP_NUMS>>(
        localAddr, binaryAddAddr, colsNumFp, rowsCount, colsPerLoopAlign, vlFp32, binaryAddOffset, binaryAddRemainder,
        binaryAddRemainderLoop, halfBinaryWithOutAddQuotientLoop, remainBinaryWithOutAddQuotientLoop,
        tailBinaryWithOutAddQuotientLoop, halfRowsCount, remainRowsCount, tailRowsCount, firstVcaddNum,
        firstVcaddNumCeilAlign);
}

template <typename X1_TYPE, int32_t TILING_KEY, int32_t LAST_LOOP_NUMS>
__simd_vf__ inline void AddLayerNormQuantCalcVarVF(
    MeanVarLocalAddr<X1_TYPE> localAddr, __ubuf__ float* binaryAddAddr, float colsNumFp, uint16_t rowsCount,
    uint32_t colsPerLoopAlign, uint32_t vlFp32, uint32_t binaryAddOffset, uint32_t binaryAddRemainder,
    uint16_t binaryAddRemainderLoop, uint16_t halfBinaryWithOutAddQuotientLoop,
    uint16_t remainBinaryWithOutAddQuotientLoop, uint16_t tailBinaryWithOutAddQuotientLoop, uint16_t halfRowsCount,
    uint16_t remainRowsCount, uint16_t tailRowsCount, uint32_t firstVcaddNum, uint32_t firstVcaddNumCeilAlign)
{
    RegTensor<float> x;
    RegTensor<float> mean;

    RegTensor<float> y1;
    RegTensor<float> y1Pow;
    RegTensor<float> varTemp;
    RegTensor<float> varTemp1;
    RegTensor<float> var;
    RegTensor<float> var1;

    RegTensor<float> binaryAddQ; // 头
    RegTensor<float> binaryAddR; // 尾

    RegTensor<float> binaryAddQPow;
    RegTensor<float> binaryAddRPow;
    RegTensor<float> vlVar;
    RegTensor<float> vlVar1;

    RegTensor<float> colsNum;

    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    Duplicate(colsNum, colsNumFp, pregFull);

    // 先循环A（aubfactor），再循环尾块
    for (uint16_t k = 0; k < rowsCount; k++) {
        AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(k, 1);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, (__ubuf__ float*)localAddr.meanAddr, arOff4);

        uint32_t sreg0 = binaryAddRemainder;
        for (uint16_t i = 0; i < binaryAddRemainderLoop; i++) {
            pregLoop = UpdateMask<float>(sreg0);
            AddrReg x32Off = CreateAddrReg<float>(i, vlFp32, k, colsPerLoopAlign);
            LoadAlign(binaryAddQ, localAddr.x32Addr, x32Off);
            LoadAlign(binaryAddR, localAddr.x32Addr + binaryAddOffset, x32Off);
            Sub(binaryAddQ, binaryAddQ, mean, pregFull);
            Sub(binaryAddR, binaryAddR, mean, pregLoop);
            Mul(binaryAddQPow, binaryAddQ, binaryAddQ, pregFull);
            Mul(binaryAddRPow, binaryAddR, binaryAddR, pregLoop);

            Mul(binaryAddQPow, binaryAddQPow, colsNum, pregFull);
            Mul(binaryAddRPow, binaryAddRPow, colsNum, pregLoop);

            Add(binaryAddQPow, binaryAddQPow, binaryAddRPow, pregFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar, binaryAddQPow, pregFull);
            AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(k, firstVcaddNumCeilAlign);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)binaryAddAddr + i, vlVar, arOff5,
                                                                 pregMerge);
        }
        uint32_t pairStride = TWO * vlFp32;
        uint32_t pairBase = static_cast<uint32_t>(binaryAddRemainderLoop * vlFp32);
        for (uint16_t i = 0; i < halfBinaryWithOutAddQuotientLoop; i++) {
            AddrReg x32Off = CreateAddrReg<float>(i, pairStride, k, colsPerLoopAlign);
            LoadAlign(binaryAddQ, localAddr.x32Addr + pairBase, x32Off);
            LoadAlign(binaryAddR, localAddr.x32Addr + pairBase + vlFp32, x32Off);
            Sub(binaryAddQ, binaryAddQ, mean, pregFull);
            Sub(binaryAddR, binaryAddR, mean, pregFull);
            Mul(binaryAddQPow, binaryAddQ, binaryAddQ, pregFull);
            Mul(binaryAddRPow, binaryAddR, binaryAddR, pregFull);
            Mul(binaryAddQPow, binaryAddQPow, colsNum, pregFull);
            Mul(binaryAddRPow, binaryAddRPow, colsNum, pregFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar, binaryAddQPow, pregFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar1, binaryAddRPow, pregFull);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)binaryAddAddr +
                 static_cast<uint32_t>(k * firstVcaddNumCeilAlign + binaryAddRemainderLoop + TWO * i)),
                vlVar, pregMerge);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)binaryAddAddr +
                 static_cast<uint32_t>(k * firstVcaddNumCeilAlign + binaryAddRemainderLoop + TWO * i + ONE)),
                vlVar1, pregMerge);
        }
        for (uint16_t i = 0; i < tailBinaryWithOutAddQuotientLoop; i++) {
            uint32_t tailBase = static_cast<uint32_t>((remainBinaryWithOutAddQuotientLoop + binaryAddRemainderLoop) *
                                                      vlFp32);
            AddrReg x32Off = CreateAddrReg<float>(k, colsPerLoopAlign);
            LoadAlign(x, localAddr.x32Addr + tailBase, x32Off);
            Sub(y1, x, mean, pregFull);
            Mul(y1Pow, y1, y1, pregFull);
            Mul(y1Pow, y1Pow, colsNum, pregFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar, y1Pow, pregFull);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)binaryAddAddr +
                 static_cast<uint32_t>(k * firstVcaddNumCeilAlign + binaryAddRemainderLoop +
                                       remainBinaryWithOutAddQuotientLoop)),
                vlVar, pregMerge);
        }
    }

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    if constexpr (LAST_LOOP_NUMS == 1) {
        uint32_t sregSecondReduce = firstVcaddNum;
        MaskReg pregLast = UpdateMask<float>(sregSecondReduce);
        for (uint16_t k = 0; k < halfRowsCount; k++) {
            LoadAlign(varTemp, binaryAddAddr + static_cast<uint32_t>(TWO * k * firstVcaddNumCeilAlign));
            LoadAlign(varTemp1, binaryAddAddr + static_cast<uint32_t>((TWO * k + ONE) * firstVcaddNumCeilAlign));
            Reduce<AscendC::Reg::ReduceType::SUM>(var, varTemp, pregLast);
            Reduce<AscendC::Reg::ReduceType::SUM>(var1, varTemp1, pregLast);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.varAddr + static_cast<uint32_t>(TWO * k)), var, pregMerge);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.varAddr + static_cast<uint32_t>(TWO * k + ONE)), var1, pregMerge);
        }
        for (uint16_t k = 0; k < tailRowsCount; k++) {
            LoadAlign(varTemp, binaryAddAddr + static_cast<uint32_t>(remainRowsCount * firstVcaddNumCeilAlign));
            Reduce<AscendC::Reg::ReduceType::SUM>(var, varTemp, pregLast);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.varAddr + static_cast<uint32_t>(remainRowsCount)), var, pregMerge);
        }
    } else if constexpr (LAST_LOOP_NUMS == 2) {
        uint32_t sregSecondReduce = firstVcaddNum - vlFp32;
        MaskReg pregLast = UpdateMask<float>(sregSecondReduce);
        for (uint16_t k = 0; k < halfRowsCount; k++) {
            LoadAlign(varTemp, binaryAddAddr + static_cast<uint32_t>(TWO * k * firstVcaddNumCeilAlign));
            LoadAlign(varTemp1, binaryAddAddr + static_cast<uint32_t>((TWO * k + ONE) * firstVcaddNumCeilAlign));
            LoadAlign(binaryAddQ, binaryAddAddr + static_cast<uint32_t>(TWO * k * firstVcaddNumCeilAlign + vlFp32));
            LoadAlign(binaryAddR,
                      binaryAddAddr + static_cast<uint32_t>((TWO * k + ONE) * firstVcaddNumCeilAlign + vlFp32));
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(varTemp, varTemp, binaryAddQ, pregLast);
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(varTemp1, varTemp1, binaryAddR, pregLast);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, varTemp, pregLast);
            Reduce<AscendC::Reg::ReduceType::SUM>(var1, varTemp1, pregLast);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.varAddr + static_cast<uint32_t>(TWO * k)), var, pregMerge);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.varAddr + static_cast<uint32_t>(TWO * k + ONE)), var1, pregMerge);
        }
        for (uint16_t k = 0; k < tailRowsCount; k++) {
            LoadAlign(varTemp, binaryAddAddr + static_cast<uint32_t>(remainRowsCount * firstVcaddNumCeilAlign));
            LoadAlign(varTemp1,
                      binaryAddAddr + static_cast<uint32_t>(remainRowsCount * firstVcaddNumCeilAlign + vlFp32));
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(varTemp, varTemp, varTemp1, pregLast);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, varTemp, pregLast);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                ((__ubuf__ float*)localAddr.varAddr + static_cast<uint32_t>(remainRowsCount)), var, pregMerge);
        }
    } else {
        for (uint16_t k = 0; k < rowsCount; k++) {
            AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(k, firstVcaddNumCeilAlign);
            LoadAlign(varTemp, binaryAddAddr, arOff6);
            AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(k, firstVcaddNumCeilAlign);
            LoadAlign(varTemp1, binaryAddAddr + vlFp32, arOff7);
            LoadAlign(binaryAddQ, binaryAddAddr + static_cast<uint32_t>(k * firstVcaddNumCeilAlign + vlFp32 * 2));
            LoadAlign(binaryAddR, binaryAddAddr + static_cast<uint32_t>(k * firstVcaddNumCeilAlign + vlFp32 * 3));
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(varTemp, varTemp, varTemp1, pregFull);
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(binaryAddQ, binaryAddQ, binaryAddR, pregFull);
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(varTemp, varTemp, binaryAddQ, pregFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, varTemp, pregFull);
            AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<float>(k, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)localAddr.varAddr, var, arOff8,
                                                                 pregMerge);
        }
    }
}

template <typename X1_TYPE, int32_t TILING_KEY, int32_t LAST_LOOP_NUMS>
__aicore__ inline void VFCalcVar(MeanVarLocalAddr<X1_TYPE>& localAddr, __ubuf__ float* binaryAddAddr,
                                 uint16_t rowsCount, uint32_t colsPerLoop, uint32_t colsPerLoopAlign, uint32_t vlFp32,
                                 uint32_t binaryAddOffset)
{
    float colsNumFp = 1.0f / static_cast<float>(colsPerLoop);

    uint32_t binaryAddRemainder = colsPerLoop - binaryAddOffset;            // R - 向下的2幂次
    uint16_t binaryAddRemainderLoop = CEIL_DIV(binaryAddRemainder, vlFp32); // reg中尾块的循环次数
    uint16_t binaryAddQuotientLoop = CEIL_DIV(binaryAddOffset, vlFp32);     // 2的幂次的循环次数
    uint16_t binaryWithOutAddQuotientLoop = binaryAddQuotientLoop - binaryAddRemainderLoop; // 剩余块的循环次数
    uint16_t halfBinaryWithOutAddQuotientLoop = binaryWithOutAddQuotientLoop / TWO;
    uint16_t remainBinaryWithOutAddQuotientLoop = halfBinaryWithOutAddQuotientLoop * TWO;
    uint16_t tailBinaryWithOutAddQuotientLoop = binaryWithOutAddQuotientLoop - remainBinaryWithOutAddQuotientLoop;

    uint16_t halfRowsCount = rowsCount / TWO;
    uint16_t remainRowsCount = halfRowsCount * TWO;
    uint16_t tailRowsCount = rowsCount - remainRowsCount;

    uint32_t firstVcaddNum = CEIL_DIV(binaryAddOffset, vlFp32);
    uint32_t firstVcaddNumCeilAlign = static_cast<uint32_t>((firstVcaddNum + FLOAT_BLOCK_ELEM - 1) / FLOAT_BLOCK_ELEM *
                                                            FLOAT_BLOCK_ELEM);

    asc_vf_call<AddLayerNormQuantCalcVarVF<X1_TYPE, TILING_KEY, LAST_LOOP_NUMS>>(
        localAddr, binaryAddAddr, colsNumFp, rowsCount, colsPerLoopAlign, vlFp32, binaryAddOffset, binaryAddRemainder,
        binaryAddRemainderLoop, halfBinaryWithOutAddQuotientLoop, remainBinaryWithOutAddQuotientLoop,
        tailBinaryWithOutAddQuotientLoop, halfRowsCount, remainRowsCount, tailRowsCount, firstVcaddNum,
        firstVcaddNumCeilAlign);
}

template <typename X1_TYPE, int32_t TILING_KEY>
__aicore__ inline void VFCalcMeanVar(LocalTensor<X1_TYPE>& x1Local, LocalTensor<X1_TYPE>& x2Local,
                                     LocalTensor<X1_TYPE>& biasLocal, LocalTensor<X1_TYPE>& xOutLocal,
                                     LocalTensor<float>& x32Local, LocalTensor<float>& meanLocal,
                                     LocalTensor<float>& varLocal, LocalTensor<float> binaryAddLocal,
                                     uint16_t rowsCount, int64_t powerOfTwo, uint32_t colsPerLoop,
                                     uint32_t colsPerLoopAlign, uint32_t vlFp32, uint64_t binaryAddLastNum,
                                     uint32_t binaryAddOffset, uint16_t binaryAddKLoop)
{
    // Set phy addr
    MeanVarLocalAddr<X1_TYPE> localAddr = GetMeanVarLocalAddr<X1_TYPE, TILING_KEY>(
        x1Local, x2Local, biasLocal, xOutLocal, x32Local, meanLocal, varLocal);
    __ubuf__ float* binaryAddAddr = (__ubuf__ float*)binaryAddLocal.GetPhyAddr();

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    if (colsPerLoopAlign <= vlFp32 * vlFp32 * TWO) {
        VFCalcMean<X1_TYPE, TILING_KEY, ONE>(localAddr, binaryAddAddr, rowsCount, colsPerLoop, colsPerLoopAlign, vlFp32,
                                             binaryAddOffset);
        VFCalcVar<X1_TYPE, TILING_KEY, ONE>(localAddr, binaryAddAddr, rowsCount, colsPerLoop, colsPerLoopAlign, vlFp32,
                                            binaryAddOffset);
    } else if (colsPerLoopAlign <= vlFp32 * vlFp32 * TWO * TWO) {
        VFCalcMean<X1_TYPE, TILING_KEY, TWO>(localAddr, binaryAddAddr, rowsCount, colsPerLoop, colsPerLoopAlign, vlFp32,
                                             binaryAddOffset);
        VFCalcVar<X1_TYPE, TILING_KEY, TWO>(localAddr, binaryAddAddr, rowsCount, colsPerLoop, colsPerLoopAlign, vlFp32,
                                            binaryAddOffset);
    } else {
        VFCalcMean<X1_TYPE, TILING_KEY, FOUR>(localAddr, binaryAddAddr, rowsCount, colsPerLoop, colsPerLoopAlign,
                                              vlFp32, binaryAddOffset);
        VFCalcVar<X1_TYPE, TILING_KEY, FOUR>(localAddr, binaryAddAddr, rowsCount, colsPerLoop, colsPerLoopAlign, vlFp32,
                                             binaryAddOffset);
    }
#else
    // Compute VF params
    float colsNumFp = static_cast<float>(colsPerLoop);
    uint16_t rowsLoopCount = CEIL_DIV(rowsCount, vlFp32);

    int64_t binaryAddRemainder = colsPerLoop - binaryAddOffset;
    uint16_t binaryAddRemainderLoop = CEIL_DIV(binaryAddRemainder, vlFp32);
    uint16_t binaryAddQuotientLoop = CEIL_DIV(binaryAddOffset, vlFp32);
    uint16_t binaryAddLoopMean = ((binaryAddOffset / vlFp32) / vlFp32);
    uint16_t binaryAddLoopVar = binaryAddLoopMean;

    asc_vf_call<AddLayerNormQuantMeanVarVF<X1_TYPE, TILING_KEY>>(
        localAddr, binaryAddAddr, colsNumFp, rowsCount, colsPerLoopAlign, vlFp32, binaryAddRemainder,
        binaryAddRemainderLoop, binaryAddQuotientLoop, binaryAddLoopMean, binaryAddLoopVar, binaryAddLastNum,
        binaryAddOffset, binaryAddKLoop);
#endif
}

template <bool INIT, typename X1_TYPE, int32_t TILING_KEY>
__aicore__ inline void VFWelfordParallelUpdateCommon(LocalTensor<X1_TYPE>& x1Local, LocalTensor<X1_TYPE>& x2Local,
                                                     LocalTensor<X1_TYPE>& biasLocal, LocalTensor<X1_TYPE>& xLocal,
                                                     LocalTensor<float>& tmpMeanLocal, LocalTensor<float>& tmpVarLocal,
                                                     uint64_t calLen, uint16_t loopCount, float scale)
{
    __ubuf__ X1_TYPE* x1Addr = (__ubuf__ X1_TYPE*)x1Local[0].GetPhyAddr();
    __ubuf__ X1_TYPE* x2Addr = (__ubuf__ X1_TYPE*)x2Local[0].GetPhyAddr();
    __ubuf__ X1_TYPE* xOutAddr = (__ubuf__ X1_TYPE*)xLocal[0].GetPhyAddr();
    __ubuf__ float* tmpMeanAddr = (__ubuf__ float*)tmpMeanLocal.GetPhyAddr();
    __ubuf__ float* tmpVarAddr = (__ubuf__ float*)tmpVarLocal.GetPhyAddr();

    __ubuf__ X1_TYPE* biasAddr = nullptr;
    if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
        biasAddr = (__ubuf__ X1_TYPE*)biasLocal[0].GetPhyAddr();
    }

    AddLayerNorm::VFWelfordParallelUpdateCommon<INIT, X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
        x1Addr, x2Addr, biasAddr, xOutAddr, tmpMeanAddr, tmpVarAddr, calLen, loopCount, scale);
}

__aicore__ inline void VFWelfordParallelFinalizeNonAlign(LocalTensor<float>& meanLocal, LocalTensor<float>& rstdLocal,
                                                         LocalTensor<float>& tmpMeanLocal,
                                                         LocalTensor<float>& tmpVarLocal,
                                                         LocalTensor<float>& dichotomyAddLocal, uint32_t reduceCount,
                                                         uint32_t dichotomyAddPower, uint32_t dichotomyAddK,
                                                         uint32_t dichotomyAddLastNum, uint32_t offset,
                                                         uint32_t tailSize, float reduceScale, float cnt, float eps)
{
    __ubuf__ float* meanAddr = (__ubuf__ float*)meanLocal[0].GetPhyAddr();
    __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal[0].GetPhyAddr();
    __ubuf__ float* tmpMeanAddr = (__ubuf__ float*)tmpMeanLocal[0].GetPhyAddr();
    __ubuf__ float* tmpVarAddr = (__ubuf__ float*)tmpVarLocal.GetPhyAddr();
    __ubuf__ float* dichotomyAddAddr = (__ubuf__ float*)dichotomyAddLocal.GetPhyAddr();
    AddLayerNorm::VFWelfordParallelFinalizeNonAlign(meanAddr, rstdAddr, tmpMeanAddr, tmpVarAddr, dichotomyAddAddr,
                                                    reduceCount, dichotomyAddPower, dichotomyAddK, dichotomyAddLastNum,
                                                    offset, tailSize, reduceScale, 1.0f, cnt, eps);
}

// （DichotomyAdd 改用本文件 __simd_callee__ 变体；ComputeRstdNewtonRaphsonReg
// 改用
//  NormCommon::ComputeRstdNewtonRaphsonRegCallee）
__simd_vf__ inline void AddLayerNormQuantWelfordFinalizeAlignVF(
    __ubuf__ float* meanAddr, __ubuf__ float* rstdAddr, __ubuf__ float* tmpMeanAddr, __ubuf__ float* tmpVarAddr,
    __ubuf__ float* dichotomyAddAddr, uint16_t dichotomyAddReminderLoopCount, uint16_t dichotomyAddPowerLoopCount,
    uint32_t dichotomyAddPower, uint16_t innerLoopCountOrigin, uint32_t dichotomyAddReminder, uint32_t dichotomyAddK,
    uint32_t dichotomyAddLastNum, uint32_t offset, float reduceScale, float scale, float cnt, float eps)
{
    RegTensor<float> dichotomyAddMeanL;
    RegTensor<float> dichotomyAddMeanR;
    RegTensor<float> dichotomyAddVarL;
    RegTensor<float> dichotomyAddVarR;
    RegTensor<float> sumMean;
    RegTensor<float> mean;
    RegTensor<float> sumVar;
    RegTensor<float> var;
    RegTensor<float> deltaL;
    RegTensor<float> deltaR;
    RegTensor<float> rstd;
    MaskReg pregLoop;
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0 = dichotomyAddReminder;
    // 计算mean
    // PART1: 整尾块合并
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanAddr, arOff9);
        AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanAddr + dichotomyAddPower, arOff10);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, scale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddAddr, mean, arOff11, pregMerge);
    }

    // PART2: 整块剩余部分vcadd回刷UB
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount); i++) {
        LoadAlign(dichotomyAddMeanL,
                  tmpMeanAddr + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddAddr + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), mean, pregMerge);
    }

    DichotomyAddCallee(mean, dichotomyAddAddr, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanAddr + offset, mean, pregMerge);

    Duplicate(mean, mean, pregMain);
    sreg0 = dichotomyAddReminder;
    // PART1: 整尾块合并
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        AscendC::Reg::AddrReg arOff12 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanAddr, arOff12);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        AscendC::Reg::AddrReg arOff13 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarL, tmpVarAddr, arOff13);
        Axpy(dichotomyAddVarL, deltaL, cnt, pregMain);
#else
        Muls(deltaL, deltaL, cnt, pregMain);
        AscendC::Reg::AddrReg arOff14 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarL, tmpVarAddr, arOff14);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
#endif
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);

        AscendC::Reg::AddrReg arOff15 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanAddr + dichotomyAddPower, arOff15);
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        AscendC::Reg::AddrReg arOff16 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarR, tmpVarAddr + dichotomyAddPower, arOff16);
        Axpy(dichotomyAddVarR, deltaR, cnt, pregLoop);
#else
        Muls(deltaR, deltaR, cnt, pregLoop);
        AscendC::Reg::AddrReg arOff17 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarR, tmpVarAddr + dichotomyAddPower, arOff17);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
#endif
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        AscendC::Reg::AddrReg arOff18 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddAddr, var, arOff18, pregMerge);
    }

    // PART2: 整块剩余部分vcadd回刷UB
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount); i++) {
        LoadAlign(dichotomyAddMeanL,
                  tmpMeanAddr + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        LoadAlign(dichotomyAddVarL, tmpVarAddr + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
        Axpy(dichotomyAddVarL, deltaL, cnt, pregMain);
#else
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarAddr + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
#endif
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddAddr + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), var, pregMerge);
    }

    DichotomyAddCallee(var, dichotomyAddAddr, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + offset, rstd, pregMerge);
}

/*
  Welford Finalize对齐场景计算公式如下:
  finalize_mean = sum_fun(mean) / parallel_N
  finalize_delta = mean - finalize_mean
  finalize_delta_square = finalize_delta * finalize_delta
  M2_fixed = M2 + float(count) * finalize_delta_square
  finalize_std = sum_fun(M2_fixed) / float(parallel_N * count)

  welford采用二分累加计算mean和variance, 基本逻辑为:
  先将尾块折叠到整块上，整尾块vadd之后，做一次vcadd回刷到UB上，剩余整块直接vcadd回刷到UB上，最后对UB上的结果做完全二分对折
*/
__aicore__ inline void VFWelfordParallelFinalizeAlign(LocalTensor<float>& meanLocal, LocalTensor<float>& rstdLocal,
                                                      LocalTensor<float>& tmpMeanLocal, LocalTensor<float>& tmpVarLocal,
                                                      LocalTensor<float>& dichotomyAddLocal, uint32_t reduceCount,
                                                      uint32_t dichotomyAddPower, uint32_t dichotomyAddK,
                                                      uint32_t dichotomyAddLastNum, uint32_t offset, float reduceScale,
                                                      float scale, float cnt, float eps)
{
    __ubuf__ float* meanAddr = (__ubuf__ float*)meanLocal[0].GetPhyAddr();
    __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal[0].GetPhyAddr();
    __ubuf__ float* tmpMeanAddr = (__ubuf__ float*)tmpMeanLocal[0].GetPhyAddr();
    __ubuf__ float* tmpVarAddr = (__ubuf__ float*)tmpVarLocal.GetPhyAddr();
    __ubuf__ float* dichotomyAddAddr = (__ubuf__ float*)dichotomyAddLocal.GetPhyAddr();

    uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
    uint16_t dichotomyAddReminderLoopCount = CEIL_DIV(dichotomyAddReminder, VL_FP32);
    uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
    uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
    uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;

    asc_vf_call<AddLayerNormQuantWelfordFinalizeAlignVF>(
        meanAddr, rstdAddr, tmpMeanAddr, tmpVarAddr, dichotomyAddAddr, dichotomyAddReminderLoopCount,
        dichotomyAddPowerLoopCount, dichotomyAddPower, innerLoopCountOrigin, dichotomyAddReminder, dichotomyAddK,
        dichotomyAddLastNum, offset, reduceScale, scale, cnt, eps);
}

template <bool COUNT_OUT>
__aicore__ inline void MergeOutScales(LocalTensor<float>& tmpLocal, GlobalTensor<float>& ws1Gm,
                                      GlobalTensor<float>& ws2Gm, GlobalTensor<float>& outScale1Gm,
                                      GlobalTensor<float>& outScale2Gm)
{
    if (GetBlockIdx() == 0) {
        constexpr int64_t MAGIC_PAGE_BYTES = 128;
        PipeBarrier<PIPE_ALL>();

        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

        DataCopyExtParams cpInParam;
        cpInParam.blockCount = GetBlockNum();
        cpInParam.blockLen = sizeof(float) * 1;
        cpInParam.srcStride = MAGIC_PAGE_BYTES - sizeof(float);
        cpInParam.dstStride = 0;

        DataCopyPad<float, PaddingMode::Compact>(tmpLocal, ws1Gm, cpInParam, padParams);
        if constexpr (COUNT_OUT) {
            DataCopyPad<float, PaddingMode::Compact>(tmpLocal[256], ws2Gm, cpInParam, padParams);
        }

        event_t eeee = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
        SetFlag<HardEvent::MTE2_MTE3>(eeee);
        WaitFlag<HardEvent::MTE2_MTE3>(eeee);

        DataCopyExtParams cpOutParam;
        cpOutParam.blockCount = 1;
        cpOutParam.blockLen = sizeof(float) * GetBlockNum();
        cpOutParam.srcStride = 0;
        cpOutParam.dstStride = 0;

        DataCopyPad(outScale1Gm, tmpLocal, cpOutParam);
        if constexpr (COUNT_OUT) {
            DataCopyPad(outScale2Gm, tmpLocal[256], cpOutParam);
        }
    }
}

} // namespace AddLayerNormQuantRegbase

#endif // ADD_LAYER_NORM_QUANT_REGBASE_COMMON_H
