/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/* !
 * \file instance_norm_ara_welford.h
 * \brief
 */

#ifndef INSTANCE_NORM_ARA_WELFORD_REGBASE_H
#define INSTANCE_NORM_ARA_WELFORD_REGBASE_H

#include "instance_norm_common.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "vf/instance_norm_vf_common.h"

namespace InstanceNormOps {
using namespace AscendC;
using AscendC::Reg::AddrReg;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

/* !
 * \brief 以下 5 个 __simd_callee__ 由原 InstanceNormARAWelford 的类成员 helper
 * 移出 （调用点全部位于 VF 体内，逻辑原样保留；原类内常量改为函数内
 * constexpr）。
 */

/* ! \brief 原 InstanceNormARAWelford::BinaryAddVF。 */
__simd_callee__ inline void BinaryAddVF(__ubuf__ float* binaryAddTmpAddr, uint32_t rLoopStride, uint16_t binaryAddKLoop,
                                        uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop, MaskReg& pregLoop,
                                        uint32_t offset, RegTensor<float>& x1, RegTensor<float>& x2,
                                        RegTensor<float>& x3, RegTensor<float>& x4)
{
    constexpr uint32_t ROW_FOUR_OFFSET = 4;
    constexpr uint32_t ROW_TWO_OFFSET = 2;
    constexpr uint32_t ROW_THREE_OFFSET = 3;
    uint16_t curBinaryAddInnerLoop = binaryAddInnerLoop;
    __ubuf__ float* baseAddr = (__ubuf__ float*)binaryAddTmpAddr + offset;
    uint32_t strideRowFour = ROW_FOUR_OFFSET * rLoopStride;
    for (uint16_t i = 0; i < binaryAddKLoop; i++) {
        curBinaryAddInnerLoop = curBinaryAddInnerLoop / ROW_FOUR_OFFSET;
        for (uint16_t j = 0; j < curBinaryAddInnerLoop; j++) {
            AddrReg x1Off = CreateAddrReg<float>(j, strideRowFour);
            LoadAlign(x1, baseAddr, x1Off);
            AddrReg x2Off = CreateAddrReg<float>(j, strideRowFour);
            LoadAlign(x2, baseAddr + rLoopStride, x2Off);
            Add(x1, x1, x2, pregLoop);
            AddrReg x3Off = CreateAddrReg<float>(j, strideRowFour);
            LoadAlign(x3, baseAddr + ROW_TWO_OFFSET * rLoopStride, x3Off);
            AddrReg x4Off = CreateAddrReg<float>(j, strideRowFour);
            LoadAlign(x4, baseAddr + ROW_THREE_OFFSET * rLoopStride, x4Off);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            AddrReg xStoreOff = CreateAddrReg<float>(j, rLoopStride);
            StoreAlign(baseAddr, x1, xStoreOff, pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint16_t i = 0; i < binaryAddLastLoop; i++) {
        LoadAlign(x1, ((__ubuf__ float*)binaryAddTmpAddr + offset));
        LoadAlign(x2, ((__ubuf__ float*)binaryAddTmpAddr + rLoopStride + offset));
        Add(x1, x1, x2, pregLoop);
        StoreAlign(((__ubuf__ float*)binaryAddTmpAddr + offset), x1, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

/* ! \brief 原 InstanceNormARAWelford::TwoRowAddForMeanWithTail。 */
__simd_callee__ inline void TwoRowAddForMeanWithTail(RegTensor<float>& dst, __ubuf__ float* input,
                                                     __ubuf__ float* tCount, MaskReg& preg, uint32_t offset1,
                                                     uint32_t offset2, uint32_t offset3, uint32_t offset4,
                                                     uint32_t offset5, uint32_t offset6, uint32_t offset7,
                                                     uint32_t offset8, RegTensor<float>& rem, RegTensor<float>& nextRow,
                                                     RegTensor<float>& remNextRow, RegTensor<float>& dstCount,
                                                     RegTensor<float>& remCount, RegTensor<float>& nextRowCount,
                                                     RegTensor<float>& remNextRowCount, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(dstCount, ((__ubuf__ float*)(tCount) + (offset5)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tCount) + (offset6)));
    Mul(dst, dst, dstCount, preg);
    Mul(rem, rem, remCount, preg);
    Muls(dst, dst, n, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(nextRowCount, ((__ubuf__ float*)(tCount) + (offset7)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remNextRowCount, ((__ubuf__ float*)(tCount) + (offset8)));
    Mul(nextRow, nextRow, nextRowCount, preg);
    Mul(remNextRow, remNextRow, remNextRowCount, preg);
    Muls(nextRow, nextRow, n, preg);
    Muls(remNextRow, remNextRow, n, preg);
    Add(nextRow, nextRow, remNextRow, preg);
    Add(dst, dst, nextRow, preg);
}

/* ! \brief 原 InstanceNormARAWelford::TwoRowAddForMean。 */
__simd_callee__ inline void TwoRowAddForMean(RegTensor<float>& dst, __ubuf__ float* input, __ubuf__ float* tCount,
                                             MaskReg& preg, uint32_t offset1, uint32_t offset2, uint32_t offset5,
                                             uint32_t offset6, RegTensor<float>& rem, RegTensor<float>& dstCount,
                                             RegTensor<float>& remCount, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(dstCount, ((__ubuf__ float*)(tCount) + (offset5)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tCount) + (offset6)));
    Mul(dst, dst, dstCount, preg);
    Mul(rem, rem, remCount, preg);
    Muls(dst, dst, n, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);
}

/* ! \brief 原 InstanceNormARAWelford::TwoRowAddForVarWithTail。 */
__simd_callee__ inline void TwoRowAddForVarWithTail(
    RegTensor<float>& dst, __ubuf__ float* tmpMean, __ubuf__ float* tmpM2, __ubuf__ float* tCount, MaskReg& preg,
    uint32_t offset1, uint32_t offset2, uint32_t offset3, uint32_t offset4, uint32_t offset5, uint32_t offset6,
    uint32_t offset7, uint32_t offset8, RegTensor<float>& mean, RegTensor<float>& rem, RegTensor<float>& nextRow,
    RegTensor<float>& remNextRow, RegTensor<float>& dstCount, RegTensor<float>& remCount,
    RegTensor<float>& nextRowCount, RegTensor<float>& remNextRowCount, RegTensor<float>& dstM2, RegTensor<float>& remM2,
    RegTensor<float>& nextRowM2, RegTensor<float>& remNextRowM2, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(tmpMean) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(tmpMean) + (offset2)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(dstCount, ((__ubuf__ float*)(tCount) + (offset5)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tCount) + (offset6)));
    Sub(dst, dst, mean, preg);
    Mul(dst, dst, dst, preg);
    Sub(rem, rem, mean, preg);
    Mul(rem, rem, rem, preg);
    Mul(dst, dst, dstCount, preg);
    Mul(rem, rem, remCount, preg);
    LoadAlign(dstM2, ((__ubuf__ float*)(tmpM2) + (offset1)));
    LoadAlign(remM2, ((__ubuf__ float*)(tmpM2) + (offset2)));
    Add(dst, dstM2, dst, preg);
    Muls(dst, dst, n, preg);
    Add(rem, remM2, rem, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);

    LoadAlign(nextRow, ((__ubuf__ float*)(tmpMean) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(tmpMean) + (offset4)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(nextRowCount, ((__ubuf__ float*)(tCount) + (offset7)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remNextRowCount, ((__ubuf__ float*)(tCount) + (offset8)));
    Sub(nextRow, nextRow, mean, preg);
    Mul(nextRow, nextRow, nextRow, preg);
    Sub(remNextRow, remNextRow, mean, preg);
    Mul(remNextRow, remNextRow, remNextRow, preg);
    Mul(nextRow, nextRow, nextRowCount, preg);
    Mul(remNextRow, remNextRow, remNextRowCount, preg);
    LoadAlign(nextRowM2, ((__ubuf__ float*)(tmpM2) + (offset3)));
    LoadAlign(remNextRowM2, ((__ubuf__ float*)(tmpM2) + (offset4)));
    Add(nextRow, nextRowM2, nextRow, preg);
    Muls(nextRow, nextRow, n, preg);
    Add(remNextRow, remNextRowM2, remNextRow, preg);
    Muls(remNextRow, remNextRow, n, preg);
    Add(nextRow, nextRow, remNextRow, preg);

    Add(dst, dst, nextRow, preg);
}

/* ! \brief 原 InstanceNormARAWelford::TwoRowAddForVar。 */
__simd_callee__ inline void TwoRowAddForVar(RegTensor<float>& dst, __ubuf__ float* tmpMean, __ubuf__ float* tmpM2,
                                            __ubuf__ float* tCount, MaskReg& preg, uint32_t offset1, uint32_t offset2,
                                            uint32_t offset5, uint32_t offset6, RegTensor<float>& mean,
                                            RegTensor<float>& rem, RegTensor<float>& dstCount,
                                            RegTensor<float>& remCount, RegTensor<float>& dstM2,
                                            RegTensor<float>& remM2, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(tmpMean) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(tmpMean) + (offset2)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(dstCount, ((__ubuf__ float*)(tCount) + (offset5)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tCount) + (offset6)));
    Sub(dst, dst, mean, preg);
    Mul(dst, dst, dst, preg);
    Sub(rem, rem, mean, preg);
    Mul(rem, rem, rem, preg);
    Mul(dst, dst, dstCount, preg);
    Mul(rem, rem, remCount, preg);
    LoadAlign(dstM2, ((__ubuf__ float*)(tmpM2) + (offset1)));
    LoadAlign(remM2, ((__ubuf__ float*)(tmpM2) + (offset2)));
    Add(dst, dstM2, dst, preg);
    Muls(dst, dst, n, preg);
    Add(rem, remM2, rem, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);
}

/* !
 * \brief 以下 8 个 __simd_vf__ 为原 InstanceNormARAWelford
 * 各成员函数向量计算块的 VF 体。
 */

/* ! \brief 原 InstanceNormARAWelford::CalculateCountBuf 的向量计算块（SIMD VF
 * 体）。 */

/* ! \brief 原 InstanceNormARAWelford::WelfordParallelUpdateWithInitVF
 * 的向量计算块（SIMD VF 体）。 */

/* ! \brief 原 InstanceNormARAWelford::WelfordParallelUpdateVF
 * 的向量计算块（SIMD VF 体）。 */

/* ! \brief 原 InstanceNormARAWelford::WelfordFinalizeMeanVF 的向量计算块（SIMD
 * VF 体）。 */

/* ! \brief 原 InstanceNormARAWelford::WelfordFinalizeVarVF 的向量计算块（SIMD
 * VF 体）。 */

/* ! \brief 原 InstanceNormARAWelford::ComputeRstd 的向量计算块（SIMD VF 体）。
 */

/* ! \brief 原 InstanceNormARAWelford::NormalizeVF 的向量计算块（SIMD VF 体）。
 */
template <typename T, typename T_BETA>
__simd_vf__ inline void AraWelfordNormalizeVF(__ubuf__ T_BETA* betaInUbAddr, __ubuf__ T_BETA* gammaInUbAddr,
                                              __ubuf__ T* xInUbAddr, __ubuf__ T* yInUbAddr,
                                              __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* rstdLocal,
                                              uint16_t rLoopCount, uint16_t aLoopCount, uint32_t rLoopStride,
                                              int64_t currentANum)
{
    RegTensor<float> mean;
    RegTensor<float> rstd;

    RegTensor<float> gamma;
    RegTensor<float> beta;

    RegTensor<float> x2;
    RegTensor<float> y2;

    MaskReg pregLoop;
    uint32_t sreg = currentANum;
    for (uint16_t aIndex = 0; aIndex < aLoopCount; aIndex++) {
        pregLoop = UpdateMask<float>(sreg);

        AddrReg betaAddr = CreateAddrReg<T_BETA>(aIndex, VL_F32);
        AddrReg gammaAddr = CreateAddrReg<T_BETA>(aIndex, VL_F32);
        LoadTensorForDtypeTAddrRegCallee<T_BETA>(betaInUbAddr, beta, pregLoop, betaAddr);
        LoadTensorForDtypeTAddrRegCallee<T_BETA>(gammaInUbAddr, gamma, pregLoop, gammaAddr);
        AddrReg meanAddr = CreateAddrReg<float>(aIndex, VL_F32);
        AddrReg rstdAddr = CreateAddrReg<float>(aIndex, VL_F32);
        LoadAlign(mean, batchMeanInUbAddr, meanAddr);
        LoadAlign(rstd, rstdLocal, rstdAddr);

        for (uint16_t rIndex = 0; rIndex < rLoopCount; rIndex++) {
            AddrReg xAddr = CreateAddrReg<T>(aIndex, VL_F32, rIndex, rLoopStride);
            AddrReg yAddr = CreateAddrReg<T>(aIndex, VL_F32, rIndex, rLoopStride);
            LoadTensorForDtypeTAddrRegCallee<T>(xInUbAddr, x2, pregLoop, xAddr);
            Sub(x2, x2, mean, pregLoop);
            Mul(y2, x2, rstd, pregLoop);
            Mul(y2, y2, beta, pregLoop);
            Add(y2, y2, gamma, pregLoop);
            if constexpr (IsSameType<T, half>::value) {
                RegTensor<half> yFp16;
                Cast<half, float, castTraitB322B16>(yFp16, y2, pregLoop);
                StoreAlign<half, StoreDist::DIST_PACK_B32>(yInUbAddr, yFp16, yAddr, pregLoop);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                RegTensor<bfloat16_t> xBf16;
                Cast<bfloat16_t, float, castTraitB322B16>(xBf16, y2, pregLoop);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(yInUbAddr, xBf16, yAddr, pregLoop);
            } else {
                StoreAlign(yInUbAddr, y2, yAddr, pregLoop);
            }
        }
    }
}

/* ! \brief 原 InstanceNormARAWelford::CastMeanVar 的向量计算块（SIMD VF 体）。
 */

} // namespace InstanceNormOps

namespace InstanceNormOps {
using namespace AscendC;
using AscendC::Reg::AddrReg;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;
template <typename T_MEAN>
__simd_vf__ inline void AraWelfordCastMeanVarVF(__ubuf__ float* batchMeanInAddr, __ubuf__ float* batchVarInAddr,
                                                __ubuf__ T_MEAN* batchMeanOutAddr, __ubuf__ T_MEAN* batchVarOutAddr,
                                                uint32_t castCount, uint16_t castLoops)
{
    constexpr uint32_t VL_MEAN = VECTOR_REG_WIDTH / sizeof(T_MEAN);
    RegTensor<float> input_mean;
    RegTensor<float> input_var;
    RegTensor<T_MEAN> output_mean;
    RegTensor<T_MEAN> output_var;
    Reg::MaskReg pregLoop;
    for (uint16_t i = 0; i < castLoops; i++) {
        pregLoop = Reg::UpdateMask<float>(castCount);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(input_mean,
                                                        batchMeanInAddr + static_cast<uint32_t>(VL_F32 * i));
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(input_var, batchVarInAddr + static_cast<uint32_t>(VL_F32 * i));
        Cast<T_MEAN, float, castTraitB322B16>(output_mean, input_mean, pregLoop);
        Cast<T_MEAN, float, castTraitB322B16>(output_var, input_var, pregLoop);
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<T_MEAN>(i, VL_MEAN);
        StoreAlign<T_MEAN, StoreDist::DIST_PACK_B32>(batchMeanOutAddr, output_mean, arOff0, pregLoop);

        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<T_MEAN>(i, VL_MEAN);
        StoreAlign<T_MEAN, StoreDist::DIST_PACK_B32>(batchVarOutAddr, output_var, arOff1, pregLoop);
    }
}
template <typename T>
__simd_vf__ inline void AraWelfordWelfordParallelUpdateVF(__ubuf__ T* x1Local, __ubuf__ float* tmpMeanLocal,
                                                          __ubuf__ float* tmpVarLocal, uint64_t calLen,
                                                          uint16_t loopCount, float scale)
{
    RegTensor<float> x1;
    RegTensor<float> tmpMean;
    RegTensor<float> tmpVar;
    RegTensor<float> delta1;
    RegTensor<float> delta2;
    RegTensor<float> delta3;
    RegTensor<float> delat4;
    MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregLoop;
    uint32_t sreg0 = calLen;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        LoadTensorForDtypeTCallee<T>(x1Local, x1, pregLoop, static_cast<uint32_t>(i * VL_F32));

        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, VL_F32);
        LoadAlign(tmpMean, tmpMeanLocal, arOff2);
        // delata1 = x1 - mean
        Sub(delta1, x1, tmpMean, pregLoop);
        // delta2 = delta1 * scale
        Muls(delta2, delta1, scale, pregLoop);
        // mean = mean + delta2
        Add(tmpMean, tmpMean, delta2, pregLoop);
        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(i, VL_F32);
        StoreAlign(tmpMeanLocal, tmpMean, arOff3, pregLoop);

        AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(i, VL_F32);
        LoadAlign(tmpVar, tmpVarLocal, arOff4);
        // delta3 = x1 - mean
        Sub(delta3, x1, tmpMean, pregLoop);
        // delta4 = delta1 * delta3
        Mul(delat4, delta1, delta3, pregLoop);
        // var = var + delta4
        Add(tmpVar, tmpVar, delat4, pregLoop);
        AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(i, VL_F32);
        StoreAlign(tmpVarLocal, tmpVar, arOff5, pregLoop);
    }
}
template <typename T>
__simd_vf__ inline void AraWelfordWelfordParallelUpdateWithInitVF(__ubuf__ T* x1Local, __ubuf__ float* tmpMeanLocal,
                                                                  __ubuf__ float* tmpVarLocal, uint64_t calLen,
                                                                  uint16_t loopCount, float scale)
{
    RegTensor<float> x1;
    RegTensor<float> tmpMean;
    RegTensor<float> tmpVar;
    RegTensor<float> delta1;
    RegTensor<float> delta2;
    RegTensor<float> delta3;
    RegTensor<float> delat4;
    vector_bool pregMain = pset_b8(PAT_ALL);
    vector_bool pregLoop;
    uint32_t sreg0 = calLen;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = plt_b32(sreg0, POST_UPDATE);
        LoadTensorForDtypeTCallee<T>(x1Local, x1, pregLoop, static_cast<uint32_t>(i * VL_F32));
        Duplicate(tmpMean, 0.0, pregLoop);
        // delata1 = x1 - mean
        Sub(delta1, x1, tmpMean, pregLoop);
        // delta2 = delta1 * scale
        Muls(delta2, delta1, scale, pregLoop);
        // mean = mean + delta2
        Add(tmpMean, tmpMean, delta2, pregLoop);
        AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(i, VL_F32);
        StoreAlign(tmpMeanLocal, tmpMean, arOff6, pregLoop);

        Duplicate(tmpVar, 0.0, pregLoop);
        // delta3 = x1 - mean
        Sub(delta3, x1, tmpMean, pregLoop);
        // delta4 = delta1 * delta3
        Mul(delat4, delta1, delta3, pregLoop);
        // var = var + delta4
        Add(tmpVar, tmpVar, delat4, pregLoop);
        AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(i, VL_F32);
        StoreAlign(tmpVarLocal, tmpVar, arOff7, pregLoop);
    }
}

template <typename T, typename T_BETA, typename T_MEAN>
class InstanceNormARAWelford {
public:
    __aicore__ inline uint32_t CEIL_DIV(uint32_t x, uint32_t y)
    {
        if (y > 0) {
            return (x + y - 1) / y;
        }
        return 0;
    }

    __aicore__ inline InstanceNormARAWelford(const InstanceNormARAWelfordTilingData* tilingData)
    {
        this->r = tilingData->r;
        this->a0 = tilingData->a0;
        this->a0Outer = tilingData->a0Outer;
        this->totalTiles = tilingData->totalTiles;
        this->tileA0Tail = tilingData->tileA0Tail;

        this->usedCoreNum = tilingData->usedCoreNum;
        this->rFactor = tilingData->welfordrFactor;
        this->tilesPerCore = tilingData->tilesPerCore;
        this->tileA0Len = tilingData->tileA0Len;

        this->binaryAddQuotient = tilingData->binaryAddQuotient;
        this->binaryAddK = tilingData->binaryAddK;
        this->binaryAddLast = tilingData->binaryAddLast;

        this->epsilon = tilingData->epsilon;

        int64_t powerOfTwoForR = tilingData->powerOfTwoForR;
        this->nFactor = static_cast<float>(1) / static_cast<float>(powerOfTwoForR);
        this->nCorrectionFactor = static_cast<float>(powerOfTwoForR) / static_cast<float>(this->r);
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR beta, GM_ADDR gamma, GM_ADDR y, GM_ADDR mean_out, GM_ADDR var_out)
    {
        blockIdx = GetBlockIdx();
        this->singleA = (blockIdx == this->usedCoreNum - 1) ?
                            (this->totalTiles - this->tilesPerCore * (this->usedCoreNum - 1)) :
                            this->tilesPerCore;
        xGm.SetGlobalBuffer((__gm__ T*)x);
        betaGm.SetGlobalBuffer((__gm__ T_BETA*)beta);
        gammaGm.SetGlobalBuffer((__gm__ T_BETA*)gamma);

        yGm.SetGlobalBuffer((__gm__ T*)y);
        batchMeanGm.SetGlobalBuffer((__gm__ T_MEAN*)mean_out);
        batchVarGm.SetGlobalBuffer((__gm__ T_MEAN*)var_out);

        pipe.InitBuffer(xQueue, DOUBLE_BUFFER, this->rFactor * this->tileA0Len * sizeof(T));
        pipe.InitBuffer(yQueue, DOUBLE_BUFFER, this->rFactor * this->tileA0Len * sizeof(T));

        // 可能T为fp16,
        // T_BETA为float的场景，tileA0Len对齐值为fp16的对齐值，betaQueue按照fp16的对齐值申请block对齐的ub
        pipe.InitBuffer(betaQueue, 1, this->tileA0Len * sizeof(T_BETA));
        pipe.InitBuffer(gammaQueue, 1, this->tileA0Len * sizeof(T_BETA));

        pipe.InitBuffer(batchMeanQueue, 1, this->tileA0Len * sizeof(float));
        pipe.InitBuffer(batchVarQueue, 1, this->tileA0Len * sizeof(float));

        pipe.InitBuffer(rstdBuff, this->tileA0Len * sizeof(float));
        pipe.InitBuffer(tMeanBuff, this->rFactor * this->tileA0Len * sizeof(float));
        pipe.InitBuffer(tVarBuff, this->rFactor * this->tileA0Len * sizeof(float));
        int64_t rFactorAlign = (((this->rFactor * sizeof(float) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) /
                               sizeof(float);
        pipe.InitBuffer(tCountBuff, rFactorAlign * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        // R不切核
        LocalTensor<float> tCountTensor = tCountBuff.Get<float>();
        __ubuf__ float* tmpCountLocal = (__ubuf__ float*)tCountTensor.GetPhyAddr();
        int64_t parallelCount = this->r / this->rFactor;
        int64_t parallelReminder = this->r % this->rFactor;
        float quotientAddCount = static_cast<float>(parallelCount);
        float remaninderAddCount = static_cast<float>(parallelCount + 1);
        uint16_t quotientLoopCount = CEIL_DIV(this->rFactor, VL_F32);
        uint16_t remainderLoopCount = CEIL_DIV(parallelReminder, VL_F32);
        uint32_t quotientNum = this->rFactor;
        uint32_t remainderNum = parallelReminder;

        asc_vf_call<AraWelfordCalculateCountBufVF>(tmpCountLocal, quotientLoopCount, remainderLoopCount, quotientNum,
                                                   remainderNum, quotientAddCount, remaninderAddCount);
        // 加入A1的ID和A0的ID,A0的ID用于标识gamma和beta的位置；A1的ID用于标识mean和var输出的位置
        int64_t beginIdx = blockIdx * this->tilesPerCore;
        int64_t endIdx = beginIdx + this->tilesPerCore;
        endIdx = (endIdx > this->totalTiles) ? this->totalTiles : endIdx;

        for (int64_t curIdx = beginIdx; curIdx < endIdx; ++curIdx) {
            int64_t curA0Idx = curIdx % this->a0Outer;
            int64_t curA1Idx = curIdx / this->a0Outer;
            int64_t currentA = (curA0Idx == (this->a0Outer - 1)) ? this->tileA0Tail : this->tileA0Len;
            currentANumAlign = (((currentA * sizeof(T) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T);
            currentALoopCount = CEIL_DIV(currentA, VL_F32);
            ProcessAInner(curA0Idx, curA1Idx, currentA);
        }
    }

private:
    __aicore__ inline void ProcessAInner(int64_t curA0Idx, int64_t curA1Idx, int64_t currentANum)
    {
        LocalTensor<float> rstdTensor = rstdBuff.Get<float>();
        LocalTensor<float> tMeanTensor = tMeanBuff.Get<float>();
        LocalTensor<float> tVarTensor = tVarBuff.Get<float>();
        LocalTensor<float> tCountTensor = tCountBuff.Get<float>();
        __ubuf__ float* rstdLocal = (__ubuf__ float*)rstdTensor.GetPhyAddr();
        __ubuf__ float* tmpMeanLocal = (__ubuf__ float*)tMeanTensor.GetPhyAddr();
        __ubuf__ float* tmpVarLocal = (__ubuf__ float*)tVarTensor.GetPhyAddr();
        __ubuf__ float* tmpCountLocal = (__ubuf__ float*)tCountTensor.GetPhyAddr();

        ProcessWelfordUpdate(curA0Idx, curA1Idx, currentANum, tmpMeanLocal, tmpVarLocal);
        CopyInGammaBeta(curA0Idx, currentANum);

        LocalTensor<float> batchMeanOutUb = batchMeanQueue.AllocTensor<float>();
        LocalTensor<float> batchVarOutUb = batchVarQueue.AllocTensor<float>();
        __ubuf__ float* batchMeanInUbAddr = (__ubuf__ float*)batchMeanOutUb.GetPhyAddr();
        __ubuf__ float* batchVarInUbAddr = (__ubuf__ float*)batchVarOutUb.GetPhyAddr();
        ProcessWelfordFinalize(currentANum, tmpMeanLocal, tmpVarLocal, tmpCountLocal, batchMeanInUbAddr,
                               batchVarInUbAddr);
        // 此时batchMean 和
        // batchVar都是累加计算结果，大小是aFactor，输出的mean和var应该是这个，后面开始计算rstd
        uint16_t aLoop = currentALoopCount;
        asc_vf_call<AraWelfordComputeRstdVF>(rstdLocal, batchVarInUbAddr, currentANum, aLoop, this->epsilon);
        batchMeanQueue.EnQue(batchMeanOutUb);
        batchVarQueue.EnQue(batchVarOutUb);
        Normalize(curA0Idx, curA1Idx, currentANum, batchMeanInUbAddr, rstdLocal);
        CopyOutSaveMeanVar(curA0Idx, curA1Idx, currentANum);
    }

    __aicore__ inline void ProcessWelfordUpdate(int64_t curA0Idx, int64_t curA1Idx, int64_t currentANum,
                                                __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal)
    {
        int64_t quotient = (this->r + this->rFactor - 1) / this->rFactor;
        for (int64_t rLoopIdx = 0; rLoopIdx < quotient; rLoopIdx++) {
            int64_t copyXOffset = curA1Idx * this->r * this->a0 + rLoopIdx * this->rFactor * this->a0 +
                                  curA0Idx * this->tileA0Len;
            int64_t currentR = (rLoopIdx == (quotient - 1)) ? (this->r - (quotient - 1) * this->rFactor) :
                                                              this->rFactor;

            CopyInX(copyXOffset, currentR, currentANum);

            LocalTensor<T> xInUb = xQueue.DeQue<T>();
            __ubuf__ T* xLocal = (__ubuf__ T*)xInUb.GetPhyAddr();
            // process welford after copy ubSize data into ub.
            float scale = (float)1.0 / static_cast<float>(rLoopIdx + 1);
            uint64_t processNum = currentR * currentANumAlign;
            uint16_t updateLoopCount = CEIL_DIV(processNum, VL_F32);
            if (rLoopIdx == 0) {
                // 第一次更新时，需要将tmp mean和tmp var清0
                asc_vf_call<AraWelfordWelfordParallelUpdateWithInitVF<T>>(xLocal, tmpMeanLocal, tmpVarLocal, processNum,
                                                                          updateLoopCount, scale);
            } else {
                asc_vf_call<AraWelfordWelfordParallelUpdateVF<T>>(xLocal, tmpMeanLocal, tmpVarLocal, processNum,
                                                                  updateLoopCount, scale);
            }
            xQueue.FreeTensor(xInUb);
        }
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t currentRNum, int64_t currentANum)
    {
        LocalTensor<T> xInUb = xQueue.AllocTensor<T>();
        DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = (currentANum != currentANumAlign);
        dataCopyPadExtParams.leftPadding = 0;
        // isPad配置True，rightPadding配置0，表示自动Pad到32B对齐
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = currentRNum;
        copyInParams.blockLen = currentANum * sizeof(T);
        copyInParams.srcStride = (this->a0 - currentANum) * sizeof(T);
        copyInParams.dstStride = 0;
        DataCopyPad(xInUb, xGm[offset], copyInParams, dataCopyPadExtParams);
        xQueue.EnQue(xInUb);
    }

    __aicore__ inline void CopyInGammaBeta(int64_t curA0Idx, int64_t currentANum)
    {
        int64_t offset = curA0Idx * this->tileA0Len;
        LocalTensor<T_BETA> betaInUb = betaQueue.AllocTensor<T_BETA>();
        LocalTensor<T_BETA> gammaInUb = gammaQueue.AllocTensor<T_BETA>();
        DataCopyPadExtParams<T_BETA> dataCopyPadExtParamsT;
        dataCopyPadExtParamsT.isPad = false;
        dataCopyPadExtParamsT.leftPadding = 0;
        dataCopyPadExtParamsT.rightPadding = 0;
        dataCopyPadExtParamsT.paddingValue = 0;
        DataCopyExtParams copyInParamsT;
        copyInParamsT.blockCount = 1;
        copyInParamsT.blockLen = currentANum * sizeof(T_BETA);
        copyInParamsT.srcStride = 0;
        copyInParamsT.dstStride = 0;
        DataCopyPad(betaInUb, betaGm[offset], copyInParamsT, dataCopyPadExtParamsT);
        DataCopyPad(gammaInUb, gammaGm[offset], copyInParamsT, dataCopyPadExtParamsT);
        betaQueue.EnQue(betaInUb);
        gammaQueue.EnQue(gammaInUb);
    }

    __aicore__ inline void ProcessWelfordFinalize(int64_t currentANum, __ubuf__ float* tmpMeanLocal,
                                                  __ubuf__ float* tmpVarLocal, __ubuf__ float* tmpCountLocal,
                                                  __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchVarInUbAddr)
    {
        LocalTensor<T> yInUb = yQueue.AllocTensor<T>();
        __ubuf__ float* yInUbAddr = (__ubuf__ float*)yInUb.GetPhyAddr();
        WelfordFinalizeMeanVF(currentANum, tmpMeanLocal, tmpVarLocal, tmpCountLocal, batchMeanInUbAddr,
                              batchVarInUbAddr, yInUbAddr);
        uint16_t varRLoopCount = this->rFactor;
        uint16_t varALoopCount = this->currentALoopCount;
        uint32_t varRLoopStride = currentANumAlign;

        uint16_t varRemainderLoopCount = (this->rFactor - this->binaryAddQuotient) / SCALE_COEF_EIGHT;
        uint16_t varQuotientLoopCount = (this->binaryAddQuotient / SCALE_COEF_EIGHT) - varRemainderLoopCount;
        uint32_t varBaseLineOffset = SCALE_COEF_EIGHT * varRLoopStride;
        uint32_t varRemainderOffset = this->binaryAddQuotient * currentANumAlign;
        uint32_t varRemainderCountOffset = this->binaryAddQuotient;

        uint16_t varBinaryAddKLoop = this->binaryAddK;
        uint16_t varBinaryAddInnerLoop = this->binaryAddQuotient / SCALE_COEF_EIGHT;
        uint16_t varBinaryAddLastLoop = this->binaryAddLast;

        float varNumScale = (float)1.0 / static_cast<float>(this->r);

        uint32_t varTwoRLoopSize = ROW_TWO_OFFSET * varRLoopStride;
        uint32_t varThreeRLoopSize = ROW_THREE_OFFSET * varRLoopStride;
        uint32_t varFourRLoopSize = ROW_FOUR_OFFSET * varRLoopStride;
        uint32_t varFiveRLoopSize = ROW_FIVE_OFFSET * varRLoopStride;
        uint32_t varSixRLoopSize = ROW_SIX_OFFSET * varRLoopStride;
        uint32_t varSevenRLoopSize = ROW_SEVEN_OFFSET * varRLoopStride;
        asc_vf_call<AraWelfordWelfordFinalizeVarVF>(
            currentANum, tmpMeanLocal, tmpVarLocal, tmpCountLocal, batchMeanInUbAddr, batchVarInUbAddr, yInUbAddr,
            varALoopCount, varRLoopStride, varRemainderLoopCount, varQuotientLoopCount, varBaseLineOffset,
            varRemainderOffset, varRemainderCountOffset, varBinaryAddKLoop, varBinaryAddInnerLoop, varBinaryAddLastLoop,
            varNumScale, varTwoRLoopSize, varThreeRLoopSize);
        yQueue.FreeTensor(yInUb);
    }

    __aicore__ inline void WelfordFinalizeMeanVF(int64_t currentANum, __ubuf__ float* tmpMeanLocal,
                                                 __ubuf__ float* tmpVarLocal, __ubuf__ float* tmpCountLocal,
                                                 __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchVarInUbAddr,
                                                 __ubuf__ float* binaryAddTmpAddr)
    {
        uint16_t rLoopCount = this->rFactor;
        uint16_t aLoopCount = this->currentALoopCount;
        uint32_t rLoopStride = currentANumAlign;

        uint16_t remainderLoopCount = (this->rFactor - this->binaryAddQuotient) /
                                      SCALE_COEF_EIGHT;  // (rubf - 2对齐点) / 4
        uint16_t quotientLoopCount = (this->binaryAddQuotient / SCALE_COEF_EIGHT) -
                                     remainderLoopCount; // 没加对折块剩余四折一
        uint32_t baseLineOffset = SCALE_COEF_EIGHT * rLoopStride;
        uint32_t remainderOffset = this->binaryAddQuotient * currentANumAlign;
        uint32_t remainderCountOffset = this->binaryAddQuotient;

        uint16_t binaryAddKLoop = this->binaryAddK;
        uint16_t binaryAddInnerLoop = this->binaryAddQuotient / SCALE_COEF_EIGHT;
        uint16_t binaryAddLastLoop = this->binaryAddLast;

        float numScale = this->nFactor;
        float scaleCorrection = this->nCorrectionFactor;

        uint32_t twoRLoopSize = ROW_TWO_OFFSET * rLoopStride;
        uint32_t threeRLoopSize = ROW_THREE_OFFSET * rLoopStride;
        uint32_t fourRLoopSize = ROW_FOUR_OFFSET * rLoopStride;
        uint32_t fiveRLoopSize = ROW_FIVE_OFFSET * rLoopStride;
        uint32_t sixRLoopSize = ROW_SIX_OFFSET * rLoopStride;
        uint32_t sevenRLoopSize = ROW_SEVEN_OFFSET * rLoopStride;
        asc_vf_call<AraWelfordWelfordFinalizeMeanVF>(
            currentANum, tmpMeanLocal, tmpCountLocal, batchMeanInUbAddr, binaryAddTmpAddr, aLoopCount, rLoopStride,
            remainderLoopCount, quotientLoopCount, baseLineOffset, remainderOffset, remainderCountOffset,
            binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop, numScale, scaleCorrection, twoRLoopSize,
            threeRLoopSize);
    }

    // BinaryAddVF / TwoRowAddForMean(WithTail) /
    // TwoRowAddForVar(WithTail)：调用点全部位于 VF 体内，

    __aicore__ inline void Normalize(int64_t curA0Idx, int64_t curA1Idx, int64_t currentANum,
                                     __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* rstdLocal)
    {
        LocalTensor<T_BETA> betaInUb = betaQueue.template DeQue<T_BETA>();
        LocalTensor<T_BETA> gammaInUb = gammaQueue.template DeQue<T_BETA>();
        __ubuf__ T_BETA* betaInUbAddr = (__ubuf__ T_BETA*)betaInUb.GetPhyAddr();
        __ubuf__ T_BETA* gammaInUbAddr = (__ubuf__ T_BETA*)gammaInUb.GetPhyAddr();
        int64_t quotient = (this->r + this->rFactor - 1) / this->rFactor;
        for (int64_t rLoopIdx = 0; rLoopIdx < quotient; rLoopIdx++) {
            int64_t copyXOffset = curA1Idx * this->r * this->a0 + rLoopIdx * this->rFactor * this->a0 +
                                  curA0Idx * this->tileA0Len;
            int64_t currentR = (rLoopIdx == (quotient - 1)) ? (this->r - (quotient - 1) * this->rFactor) :
                                                              this->rFactor;

            CopyInX(copyXOffset, currentR, currentANum);
            NormalizeVF(currentR, currentANum, batchMeanInUbAddr, rstdLocal, betaInUbAddr, gammaInUbAddr);
            CopyOutY(copyXOffset, currentR, currentANum);
        }
        betaQueue.FreeTensor(betaInUb);
        gammaQueue.FreeTensor(gammaInUb);
    }

    __aicore__ inline void NormalizeVF(int64_t currentR, int64_t currentANum, __ubuf__ float* batchMeanInUbAddr,
                                       __ubuf__ float* rstdLocal, __ubuf__ T_BETA* betaInUbAddr,
                                       __ubuf__ T_BETA* gammaInUbAddr)
    {
        LocalTensor<T> xInUb = xQueue.DeQue<T>();
        LocalTensor<T> yInUb = yQueue.AllocTensor<T>();
        __ubuf__ T* xInUbAddr = (__ubuf__ T*)xInUb.GetPhyAddr();
        __ubuf__ T* yInUbAddr = (__ubuf__ T*)yInUb.GetPhyAddr();

        uint16_t rLoopCount = currentR;
        uint16_t aLoopCount = currentALoopCount;
        uint32_t rLoopStride = currentANumAlign;
        asc_vf_call<AraWelfordNormalizeVF<T, T_BETA>>(betaInUbAddr, gammaInUbAddr, xInUbAddr, yInUbAddr,
                                                      batchMeanInUbAddr, rstdLocal, rLoopCount, aLoopCount, rLoopStride,
                                                      currentANum);
        yQueue.EnQue(yInUb);
        xQueue.FreeTensor(xInUb);
    }

    __aicore__ inline void CopyOutSaveMeanVar(int64_t curA0Idx, int64_t curA1Idx, int64_t currentANum)
    {
        // 搬出var和mean，长度是aFactor，如果不是fp32，执行转换
        int64_t offset = curA1Idx * this->a0 + curA0Idx * this->tileA0Len;
        LocalTensor<float> batchMeanInUb = batchMeanQueue.template DeQue<float>();
        LocalTensor<float> batchVarInUb = batchVarQueue.template DeQue<float>();
        if constexpr (!IsSameType<T_MEAN, float>::value) {
            __ubuf__ float* batchMeanInAddr = (__ubuf__ float*)batchMeanInUb.GetPhyAddr();
            __ubuf__ float* batchVarInAddr = (__ubuf__ float*)batchVarInUb.GetPhyAddr();
            __ubuf__ T_MEAN* batchMeanOutAddr = (__ubuf__ T_MEAN*)batchMeanInUb.GetPhyAddr();
            __ubuf__ T_MEAN* batchVarOutAddr = (__ubuf__ T_MEAN*)batchVarInUb.GetPhyAddr();

            uint32_t castCount = static_cast<uint32_t>(currentANum);
            uint16_t castLoops = static_cast<uint32_t>((castCount + VL_F32 - 1) / VL_F32);
            asc_vf_call<AraWelfordCastMeanVarVF<T_MEAN>>(batchMeanInAddr, batchVarInAddr, batchMeanOutAddr,
                                                         batchVarOutAddr, castCount, castLoops);
            batchMeanQueue.EnQue(batchMeanInUb);
            batchVarQueue.EnQue(batchVarInUb);
            batchMeanInUb = batchMeanQueue.template DeQue<float>();
            batchVarInUb = batchVarQueue.template DeQue<float>();

            uint32_t castDmaCount = static_cast<uint32_t>(currentANum);
            uint32_t castDmaLoops = static_cast<uint32_t>(castDmaCount / VL_F32);
            if (castDmaLoops > 0) {
                DataCopyExtParams copyInParams;
                copyInParams.blockCount = castDmaLoops;
                copyInParams.blockLen = VL_F32 * sizeof(T_MEAN);
                copyInParams.srcStride = (VECTOR_REG_WIDTH - VL_F32 * sizeof(T_MEAN)) / BLOCK_SIZE;
                copyInParams.dstStride = 0;
                DataCopyPad(batchMeanGm[offset], batchMeanInUb.ReinterpretCast<T_MEAN>(), copyInParams);
                DataCopyPad(batchVarGm[offset], batchVarInUb.ReinterpretCast<T_MEAN>(), copyInParams);
            }

            uint32_t tailSize = static_cast<uint32_t>(castDmaCount % VL_F32);
            if (tailSize > 0) {
                DataCopyExtParams copyInParamsTail;
                copyInParamsTail.blockCount = 1;
                copyInParamsTail.blockLen = tailSize * sizeof(T_MEAN);
                copyInParamsTail.srcStride = 0;
                copyInParamsTail.dstStride = 0;
                DataCopyPad(batchMeanGm[offset + castDmaLoops * VL_F32],
                            batchMeanInUb[castDmaLoops * VL_F32].ReinterpretCast<T_MEAN>(), copyInParamsTail);
                DataCopyPad(batchVarGm[offset + castDmaLoops * VL_F32],
                            batchVarInUb[castDmaLoops * VL_F32].ReinterpretCast<T_MEAN>(), copyInParamsTail);
            }
            batchMeanQueue.FreeTensor(batchMeanInUb);
            batchVarQueue.FreeTensor(batchVarInUb);
        } else {
            DataCopyExtParams copyInParams;
            copyInParams.blockCount = 1;
            copyInParams.blockLen = currentANum * sizeof(float);
            copyInParams.srcStride = 0;
            copyInParams.dstStride = 0;
            DataCopyPad(batchMeanGm[offset], batchMeanInUb, copyInParams);
            DataCopyPad(batchVarGm[offset], batchVarInUb, copyInParams);
            batchMeanQueue.FreeTensor(batchMeanInUb);
            batchVarQueue.FreeTensor(batchVarInUb);
        }
    }

    __aicore__ inline void CopyOutY(int64_t offset, int64_t currentRNum, int64_t currentANum)
    {
        LocalTensor<T> yOutUb = yQueue.template DeQue<T>();

        DataCopyExtParams copyInParams;
        copyInParams.blockCount = currentRNum;
        copyInParams.blockLen = currentANum * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = (this->a0 - currentANum) * sizeof(T);
        DataCopyPad(yGm[offset], yOutUb, copyInParams);
        yQueue.FreeTensor(yOutUb);
    }

    // global memory address
    GlobalTensor<T> xGm;
    GlobalTensor<T_BETA> gammaGm;
    GlobalTensor<T_BETA> betaGm;

    GlobalTensor<T> yGm;
    GlobalTensor<T_MEAN> batchMeanGm;
    GlobalTensor<T_MEAN> batchVarGm;

    // variable
    int64_t blockIdx;
    int64_t r;
    int64_t rFactor;
    int64_t tileA0Len;
    int64_t a1;
    int64_t a0;
    int64_t a0Outer;
    int64_t totalTiles;
    int64_t tileA0Tail;

    int64_t usedCoreNum;
    int64_t tilesPerCore;
    int64_t singleA;
    int64_t currentANumAlign;
    int64_t currentALoopCount;

    int64_t binaryAddQuotient;
    int64_t binaryAddK;
    int64_t binaryAddLast;

    static constexpr uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);
    static constexpr int64_t NDDMA_THRESHOLD = 32;
    static constexpr int64_t BLOCK_SIZE = 32;
    static constexpr int64_t DOUBLE_BUFFER = 2;
    static constexpr int64_t SCALE_COEF_EIGHT = 4;
    constexpr static int64_t NDDMA_DIM_NUM = 2;

    static constexpr uint32_t ROW_TWO_OFFSET = 2;
    static constexpr uint32_t ROW_THREE_OFFSET = 3;
    static constexpr uint32_t ROW_FOUR_OFFSET = 4;
    static constexpr uint32_t ROW_FIVE_OFFSET = 5;
    static constexpr uint32_t ROW_SIX_OFFSET = 6;
    static constexpr uint32_t ROW_SEVEN_OFFSET = 7;
    // VL_MEAN / POS_INF 为 VF 体内局部 constexpr（见本文件 VF 区域）

    float epsilon = 1e-5;
    float nFactor;
    float nCorrectionFactor;

    // ascendc variable
    TPipe pipe;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> xQueue;
    TQue<QuePosition::VECIN, 1> betaQueue;
    TQue<QuePosition::VECIN, 1> gammaQueue;

    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> yQueue;
    TQue<QuePosition::VECOUT, 1> batchMeanQueue;
    TQue<QuePosition::VECOUT, 1> batchVarQueue;

    TBuf<TPosition::VECCALC> rstdBuff;
    TBuf<TPosition::VECCALC> tMeanBuff;
    TBuf<TPosition::VECCALC> tVarBuff;
    TBuf<TPosition::VECCALC> tCountBuff;

private:
    static __simd_vf__ inline void AraWelfordCalculateCountBufVF(__ubuf__ float* tmpCountLocal,
                                                                 uint16_t quotientLoopCount,
                                                                 uint16_t remainderLoopCount, uint32_t quotientNum,
                                                                 uint32_t remainderNum, float quotientAddCount,
                                                                 float remaninderAddCount)
    {
        RegTensor<float> tmpCount;

        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregLoop;

        uint32_t sreg1 = quotientNum;
        Duplicate(tmpCount, quotientAddCount, pregMain);
        for (uint16_t i = 0; i < quotientLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg1);
            AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<float>(i, VL_F32);
            StoreAlign(tmpCountLocal, tmpCount, arOff8, pregLoop);
        }
        uint32_t sreg2 = remainderNum;
        Duplicate(tmpCount, remaninderAddCount, pregMain);
        for (uint16_t i = 0; i < remainderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg2);
            AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<float>(i, VL_F32);
            StoreAlign(tmpCountLocal, tmpCount, arOff9, pregLoop);
        }
    }

    static __simd_vf__ inline void AraWelfordComputeRstdVF(__ubuf__ float* rstdLocal, __ubuf__ float* batchVarInUbAddr,
                                                           int64_t currentANum, uint16_t aLoop, float epsilon)
    {
        constexpr float POS_INF = 3.40282366920938E+38;
        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> var;
        RegTensor<float> one;
        RegTensor<float> r;
        RegTensor<float> y;
        RegTensor<float> s;
        RegTensor<float> t;
        RegTensor<float> scalar1;
        RegTensor<float> scalarInf;
        RegTensor<float> scalarZero;
        RegTensor<float> t1;
        RegTensor<float> t2;
        RegTensor<float> t3;
        RegTensor<float> t4;
        RegTensor<float> rstd;

        MaskReg cmpRegZero;
        MaskReg cmpRegInf;
        MaskReg pregLoop;

        Duplicate(one, 1.0, pregMain);
        uint32_t sreg0 = static_cast<uint32_t>(currentANum);
        for (uint16_t a = 0; a < aLoop; a++) {
            pregLoop = UpdateMask<float>(sreg0);
            Duplicate(scalar1, float(0.5), pregLoop);
            Duplicate(scalarInf, POS_INF, pregLoop);
            Duplicate(scalarZero, float(0.0), pregLoop);
            Duplicate(t1, float(1.5), pregLoop);
            Duplicate(s, float(1.0), pregLoop);

            // rstd
            AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<float>(a, VL_F32);
            LoadAlign(var, batchVarInUbAddr, arOff10);
            Adds(var, var, epsilon, pregLoop);
            Div(r, one, var, pregLoop);
            Sqrt(y, r, pregLoop);
            Muls(t, var, float(-0.5), pregLoop);
            Mul(t, t, y, pregLoop);                // -0.5 * x * y
            Mula(t1, t, y, pregLoop);              // 1.5 + (-0.5 * x * y) * y
            Mul(rstd, y, t1, pregLoop);            // y = y * (1.5 - 0.5 * x * y)
            Muls(t3, var, float(-1.0), pregLoop);  // -1 * x
            Mula(s, t3, r, pregLoop);              // 1 + (-1) * x * r
            Muls(t4, rstd, float(-1.0), pregLoop); // (-1) * y
            Mula(r, t4, rstd, pregLoop);           // r + (-1) * y * y
            Mula(s, var, r, pregLoop);             // s + x * t
            Mul(s, s, rstd, pregLoop);             // e * y
            Mula(rstd, s, scalar1, pregLoop);      // y + y * e * 0.5
            Compares(cmpRegZero, var, POS_INF, pregLoop);
            Select(rstd, scalarZero, rstd, cmpRegZero);
            Compares(cmpRegInf, var, float(0.0), pregLoop);
            Select(rstd, scalarInf, rstd, cmpRegInf);
            AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<float>(a, VL_F32);
            StoreAlign(rstdLocal, rstd, arOff11, pregLoop);
        }
    }

    static __simd_vf__ inline void AraWelfordWelfordFinalizeMeanVF(
        int64_t currentANum, __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpCountLocal,
        __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* binaryAddTmpAddr, uint16_t aLoopCount, uint32_t rLoopStride,
        uint16_t remainderLoopCount, uint16_t quotientLoopCount, uint32_t baseLineOffset, uint32_t remainderOffset,
        uint32_t remainderCountOffset, uint16_t binaryAddKLoop, uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop,
        float numScale, float scaleCorrection, uint32_t twoRLoopSize, uint32_t threeRLoopSize)
    {
        constexpr int64_t SCALE_COEF_EIGHT = 4;
        constexpr uint32_t ROW_TWO_OFFSET = 2;
        constexpr uint32_t ROW_THREE_OFFSET = 3;
        RegTensor<float> tmpMean;
        RegTensor<float> saveMean;

        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> x3;
        RegTensor<float> x4;

        RegTensor<float> nextRow;
        RegTensor<float> rem;
        RegTensor<float> remNextRow;

        RegTensor<float> rowCount;
        RegTensor<float> nextRowCount;
        RegTensor<float> remCount;
        RegTensor<float> nextRemCount;

        RegTensor<float> rowM2;
        RegTensor<float> nextRowM2;
        RegTensor<float> remM2;
        RegTensor<float> nextRemM2;

        MaskReg pregLoop;
        uint32_t sreg0 = currentANum; // 当前A长度，一般为tileA0Len 存在尾块场景
        for (uint16_t aIndex = 0; aIndex < aLoopCount; aIndex++) {
            uint32_t aLoopOffset = aIndex * VL_F32;
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            for (uint16_t i = 0; i < remainderLoopCount; i++) {
                uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
                uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
                uint32_t quotCountOffset = i * SCALE_COEF_EIGHT;
                uint32_t remCountOffset = i * SCALE_COEF_EIGHT + remainderCountOffset;
                TwoRowAddForMeanWithTail(x1, tmpMeanLocal, tmpCountLocal, pregLoop, quotOffset, remOffset,
                                         quotOffset + rLoopStride, remOffset + rLoopStride, quotCountOffset,
                                         remCountOffset, quotCountOffset + 1, remCountOffset + 1, rem, nextRow,
                                         remNextRow, rowCount, nextRowCount, remCount, nextRemCount, numScale);
                TwoRowAddForMeanWithTail(x2, tmpMeanLocal, tmpCountLocal, pregLoop, quotOffset + twoRLoopSize,
                                         remOffset + twoRLoopSize, quotOffset + threeRLoopSize,
                                         remOffset + threeRLoopSize, quotCountOffset + ROW_TWO_OFFSET,
                                         remCountOffset + ROW_TWO_OFFSET, quotCountOffset + ROW_THREE_OFFSET,
                                         remCountOffset + ROW_THREE_OFFSET, rem, nextRow, remNextRow, rowCount,
                                         nextRowCount, remCount, nextRemCount, numScale);
                Add(x1, x1, x2, pregLoop);
                AddrReg yOutOff = CreateAddrReg<float>(i, rLoopStride, aIndex, VL_F32);
                StoreAlign(binaryAddTmpAddr, x1, yOutOff, pregLoop);
            }
            // 剩余的前半部分，一次for循环，处理8行
            for (uint16_t i = 0; i < quotientLoopCount; i++) {
                uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
                uint32_t baseCountOffset = (remainderLoopCount + i) * SCALE_COEF_EIGHT;
                TwoRowAddForMean(x1, tmpMeanLocal, tmpCountLocal, pregLoop, baseOffset, baseOffset + rLoopStride,
                                 baseCountOffset, baseCountOffset + 1, rem, rowCount, nextRowCount, numScale);
                TwoRowAddForMean(x2, tmpMeanLocal, tmpCountLocal, pregLoop, baseOffset + twoRLoopSize,
                                 baseOffset + threeRLoopSize, baseCountOffset + ROW_TWO_OFFSET,
                                 baseCountOffset + ROW_THREE_OFFSET, rem, rowCount, nextRowCount, numScale);
                Add(x1, x1, x2, pregLoop);
                AddrReg yOutQuotOff = CreateAddrReg<float>(i, rLoopStride, aIndex, VL_F32);
                StoreAlign(binaryAddTmpAddr + remainderLoopCount * rLoopStride, x1, yOutQuotOff, pregLoop);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            BinaryAddVF(binaryAddTmpAddr, rLoopStride, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop, pregLoop,
                        aLoopOffset, x1, x2, x3, x4);
            LoadAlign(x1, (binaryAddTmpAddr + aLoopOffset));
            Muls(x1, x1, scaleCorrection, pregLoop);
            StoreAlign((batchMeanInUbAddr + aLoopOffset), x1, pregLoop);
        }
    }

    static __simd_vf__ inline void AraWelfordWelfordFinalizeVarVF(
        int64_t currentANum, __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal, __ubuf__ float* tmpCountLocal,
        __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchVarInUbAddr, __ubuf__ float* binaryAddTmpAddr,
        uint16_t aLoopCount, uint32_t rLoopStride, uint16_t remainderLoopCount, uint16_t quotientLoopCount,
        uint32_t baseLineOffset, uint32_t remainderOffset, uint32_t remainderCountOffset, uint16_t binaryAddKLoop,
        uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop, float numScale, uint32_t twoRLoopSize,
        uint32_t threeRLoopSize)
    {
        constexpr int64_t SCALE_COEF_EIGHT = 4;
        constexpr uint32_t ROW_TWO_OFFSET = 2;
        constexpr uint32_t ROW_THREE_OFFSET = 3;
        RegTensor<float> tmpMean;
        RegTensor<float> saveMean;
        RegTensor<float> saveVar;

        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> x3;
        RegTensor<float> x4;

        RegTensor<float> nextRow;
        RegTensor<float> rem;
        RegTensor<float> remNextRow;

        RegTensor<float> rowCount;
        RegTensor<float> nextRowCount;
        RegTensor<float> remCount;
        RegTensor<float> nextRemCount;

        RegTensor<float> rowM2;
        RegTensor<float> nextRowM2;
        RegTensor<float> remM2;
        RegTensor<float> nextRemM2;

        MaskReg pregLoop;
        uint32_t sreg0 = currentANum;
        for (uint16_t aIndex = 0; aIndex < aLoopCount; aIndex++) {
            uint32_t aLoopOffset = aIndex * VL_F32;
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(saveMean, (batchMeanInUbAddr + aLoopOffset));
            for (uint16_t i = 0; i < remainderLoopCount; i++) {
                uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
                uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
                uint32_t quotCountOffset = i * SCALE_COEF_EIGHT;
                uint32_t remCountOffset = i * SCALE_COEF_EIGHT + remainderCountOffset;
                TwoRowAddForVarWithTail(x1, tmpMeanLocal, tmpVarLocal, tmpCountLocal, pregLoop, quotOffset, remOffset,
                                        quotOffset + rLoopStride, remOffset + rLoopStride, quotCountOffset,
                                        remCountOffset, quotCountOffset + 1, remCountOffset + 1, saveMean, rem, nextRow,
                                        remNextRow, rowCount, nextRowCount, remCount, nextRemCount, rowM2, nextRowM2,
                                        remM2, nextRemM2, numScale);
                TwoRowAddForVarWithTail(x2, tmpMeanLocal, tmpVarLocal, tmpCountLocal, pregLoop,
                                        quotOffset + twoRLoopSize, remOffset + twoRLoopSize,
                                        quotOffset + threeRLoopSize, remOffset + threeRLoopSize,
                                        quotCountOffset + ROW_TWO_OFFSET, remCountOffset + ROW_TWO_OFFSET,
                                        quotCountOffset + ROW_THREE_OFFSET, remCountOffset + ROW_THREE_OFFSET, saveMean,
                                        rem, nextRow, remNextRow, rowCount, nextRowCount, remCount, nextRemCount, rowM2,
                                        nextRowM2, remM2, nextRemM2, numScale);
                Add(x1, x1, x2, pregLoop);
                AddrReg yOutOff = CreateAddrReg<float>(i, rLoopStride, aIndex, VL_F32);
                StoreAlign(binaryAddTmpAddr, x1, yOutOff, pregLoop);
            }
            // 剩余的前半部分，一次for循环，处理8行
            for (uint16_t i = 0; i < quotientLoopCount; i++) {
                uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
                uint32_t baseCountOffset = (remainderLoopCount + i) * SCALE_COEF_EIGHT;
                TwoRowAddForVar(x1, tmpMeanLocal, tmpVarLocal, tmpCountLocal, pregLoop, baseOffset,
                                baseOffset + rLoopStride, baseCountOffset, baseCountOffset + 1, saveMean, rem, rowCount,
                                nextRowCount, rowM2, remM2, numScale);
                TwoRowAddForVar(x2, tmpMeanLocal, tmpVarLocal, tmpCountLocal, pregLoop, baseOffset + twoRLoopSize,
                                baseOffset + threeRLoopSize, baseCountOffset + ROW_TWO_OFFSET,
                                baseCountOffset + ROW_THREE_OFFSET, saveMean, rem, rowCount, nextRowCount, rowM2, remM2,
                                numScale);
                Add(x1, x1, x2, pregLoop);
                AddrReg yOutQuotOff = CreateAddrReg<float>(i, rLoopStride, aIndex, VL_F32);
                StoreAlign(binaryAddTmpAddr + remainderLoopCount * rLoopStride, x1, yOutQuotOff, pregLoop);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            BinaryAddVF(binaryAddTmpAddr, rLoopStride, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop, pregLoop,
                        aLoopOffset, x1, x2, x3, x4);
            LoadAlign(x1, (binaryAddTmpAddr + aLoopOffset));
            StoreAlign((batchVarInUbAddr + aLoopOffset), x1, pregLoop);
        }
    }
};
} // namespace InstanceNormOps
#endif
