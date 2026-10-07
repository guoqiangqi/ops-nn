/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_grad_quant_common.h
 * \brief RmsNormGradQuant common
 */
#ifndef OPS_BUILT_IN_TBE_IMPL_ASCENDC_RMS_NORM_GRAD_QUANT_COMMON_H
#define OPS_BUILT_IN_TBE_IMPL_ASCENDC_RMS_NORM_GRAD_QUANT_COMMON_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "rms_norm_grad_quant_tiling_data.h"

namespace RmsNormGradQuant {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

namespace RmsNormGradRegbase {
__aicore__ inline constexpr uint32_t GetVRegSize()
{
#if __CCE_AICORE__ == 310 || __CCE_AICORE__ == 920
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}
} // namespace RmsNormGradRegbase

constexpr uint32_t ONCE_VECTOR_SIZE = 256;
constexpr uint32_t V_LENGTH = RmsNormGradRegbase::GetVRegSize() / sizeof(float);
constexpr uint32_t FLOAT_NUM_BLOCK = 8;
constexpr uint32_t HALF_NUM_BLOCK = 16;
constexpr uint32_t HIFP8_NUM_BLOCK = 32;
constexpr uint32_t FLOAT_NUM_2VL = 128;
constexpr uint32_t DB_NUM = 2;
constexpr uint32_t DEPTH_TWO = 2;
constexpr uint32_t NUM_ONE = 1;
constexpr uint32_t NUM_TWO = 2;
constexpr uint32_t UB_FACTOR_DX_FULL_LOAD = 6144;
constexpr uint32_t UB_FACTOR_DX_SPLIT_D = 4096;
constexpr uint32_t BLOCKSIZE = platform::GetUbBlockSize();
constexpr uint32_t BLOCKSIZEB32 = platform::GetUbBlockSize() / sizeof(float);

constexpr AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait castTraitFp322Hifp8 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_ROUND,
};

constexpr AscendC::Reg::CastTrait castTraitFp322Int32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait castTraitFp322Fp16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait castTraitFp162Int8 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_TRUNC,
};

constexpr AscendC::Reg::CastTrait castTraitInt322Fp32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline T Min(T left, T right)
{
    return (left < right ? left : right);
}

__aicore__ inline int32_t findPowerTwo(int32_t n)
{
    // find max power of 2 no more than n (32 bit)
    n |= n >> 1;  // 将最高位的1向右扩展1位， 11XX..X
    n |= n >> 2;  // 将最高位的1向右扩展2位， 1111X..X
    n |= n >> 4;  // 将最高位的1向右扩展4位
    n |= n >> 8;  // 将最高位的1向右扩展8位
    n |= n >> 16; // 将最高位的1向右扩展16位
    return (n + 1) >> 1;
}

template <typename T>
__simd_callee__ inline void LoadAndCast(RegTensor<float>& dstReg, __ubuf__ T* srcAddr, MaskReg& maskReg,
                                        uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dstReg, srcAddr + srcOffset);
    } else {
        RegTensor<T> dstRegB16;
        // LoadAlign<T, LoadDist::DIST_UNPACK_B16>(dstRegB16, srcAddr + ubFactorD_ + srcOffset);  // 后续不做偏移
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(dstRegB16, srcAddr + srcOffset); // 后续不做偏移
        Cast<float, T, castTraitB162B32>(dstReg, dstRegB16, maskReg);
    }
}

// 二分累加档位常量（自 rms_norm_grad_quant_dgamma_helper.h 迁入，VF 体内与宿主包装共用）
constexpr int32_t REDUCEBY8ELENUM = 16;
constexpr int32_t REDUCEBY4ELENUM = 8;
constexpr int32_t REDUCEBY2ELENUM = 4;
constexpr int32_t REDUCEBY1ELENUM = 2;
constexpr int32_t COMPRESSBY8ELENUM = 8;

} // namespace RmsNormGradQuant

// VF 定义依赖上方常量与 __simd_callee__ helper（LoadAndCast）
#include "vf/rms_norm_grad_quant_vf.h"

namespace RmsNormGradQuant {

/*!
 * Compute ReduceSum mean
 *
 * @param dstLocal dst levelTensor
 * @param srcLocal src LevelTenso
 * @param offset dst offset
 * @param count src level size
 * @return
 */
__aicore__ inline void LevelMerge(LocalTensor<float>& dstLocal, LocalTensor<float> srcLocal, uint64_t offset,
                                  uint32_t count)
{
    uint64_t calCount = count / 4;
    uint32_t sreg = (uint32_t)(calCount);
    uint16_t repeatTimes = CeilDivision(calCount, V_LENGTH);
    uint32_t meanTile = repeatTimes;

    __ubuf__ float* src1Addr = (__ubuf__ float*)srcLocal.GetPhyAddr() + 0 * calCount;
    __ubuf__ float* src2Addr = (__ubuf__ float*)srcLocal.GetPhyAddr() + 1 * calCount;
    __ubuf__ float* src3Addr = (__ubuf__ float*)srcLocal.GetPhyAddr() + 2 * calCount;
    __ubuf__ float* src4Addr = (__ubuf__ float*)srcLocal.GetPhyAddr() + 3 * calCount;
    __ubuf__ float* dstAddr = (__ubuf__ float*)dstLocal.GetPhyAddr();

    asc_vf_call<RmsNormGradQuantLevelMergeVF>(src1Addr, src2Addr, src3Addr, src4Addr, dstAddr, offset, repeatTimes,
                                              sreg);
}

/*!
 * The num of each level elements is 256, ReduceSum these elements and store to the next level.
 * @param level1Local level1Tensor
 * @param level2Local level2Tensor
 * @param level3Local level3Tensor
 * @param level1 level1 elements
 * @param level2 level2 elements
 * @param level3 level3 elements
 * @return void
 */
__aicore__ inline void ComputeMultiLevelReduce(LocalTensor<float>& level1Local, LocalTensor<float>& level2Local,
                                               LocalTensor<float>& level3Local, uint32_t& level1, uint32_t& level2,
                                               uint32_t& level3)
{
    if (level1 == ONCE_VECTOR_SIZE) {
        LevelMerge(level2Local, level1Local, level2, ONCE_VECTOR_SIZE);
        level1 = 0;
        level2 += 1;
    }
    if (level2 == ONCE_VECTOR_SIZE) {
        LevelMerge(level3Local, level2Local, level3, ONCE_VECTOR_SIZE);
        level2 = 0;
        level3 += 1;
    }
}

/*!
 * compute final ReduceSum result
 * @param dstLocal dst Tensor
 * @param offset dst offset
 * @param level1Local level1 Tensor
 * @param level2Local level2 Tensor
 * @param level3Local level3 Tensor
 * @param level1 level1 elements
 * @param level2 level2 elements
 * @param level3 level3 elements
 * @return
 */
__aicore__ inline void ComputeMultiLevelMean(LocalTensor<float>& dstLocal, uint32_t offset,
                                             LocalTensor<float>& level1Local, LocalTensor<float>& level2Local,
                                             LocalTensor<float>& level3Local, uint32_t& level1, uint32_t& level2)
{
    if (level1 > 0 && level1 < ONCE_VECTOR_SIZE) {
        LevelMerge(dstLocal, level1Local, offset, ONCE_VECTOR_SIZE);
    } else if (level2 > 0 && level2 < ONCE_VECTOR_SIZE) {
        LevelMerge(dstLocal, level2Local, offset, ONCE_VECTOR_SIZE);
    } else {
        LevelMerge(dstLocal, level3Local, offset, ONCE_VECTOR_SIZE);
    }
}

/*!
 * MultiReduceSum(AR pattern) impl by half add.
 * @param dstLocal dst Tensor
 * @param srcLocal src Tensor
 * @param workLocal  temp Tensor
 * @param rows calc rows once
 * @param colsAlign2VL cols aligned 512B.
 * @param powerSplit 2 ** k = powerSplit
 * @return void
 */
__aicore__ inline void MultiReduceSumImpl(LocalTensor<float>& dstLocal, LocalTensor<float>& srcLocal,
                                          LocalTensor<float>& workLocal, uint32_t rows, uint32_t colsAlign2VL,
                                          uint32_t powerSplit)
{
    uint32_t remainTile = colsAlign2VL - powerSplit;
    uint32_t remainRepeats = remainTile / (2 * V_LENGTH);

    uint32_t masterTile = powerSplit - remainTile;
    uint16_t masterRepeats = masterTile / (2 * V_LENGTH);

    uint32_t mergeTile = powerSplit / (2 * V_LENGTH);
    uint32_t mergeRepeats = mergeTile / (2 * V_LENGTH);

    uint32_t meanTile = mergeRepeats == 0 ? mergeTile : mergeRepeats;

    __ubuf__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __ubuf__ float* dstAddr = (__ubuf__ float*)dstLocal.GetPhyAddr();
    __ubuf__ float* srcBase = (__ubuf__ float*)srcLocal.GetPhyAddr();

    asc_vf_call<RmsNormGradQuantMultiReduceSumImplVF>(srcBase, workAddr, dstAddr, rows, colsAlign2VL, powerSplit,
                                                      remainTile, masterTile, mergeTile, meanTile, remainRepeats,
                                                      masterRepeats, mergeRepeats);
}

} // namespace RmsNormGradQuant
#endif // OPS_BUILT_IN_TBE_IMPL_ASCENDC_RMS_NORM_GRAD_QUANT_COMMON_H
