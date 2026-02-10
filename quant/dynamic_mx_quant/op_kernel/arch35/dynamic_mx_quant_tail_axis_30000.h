/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_mx_quant_hp.h
 * \brief
 */

#ifndef DYNAMIC_MX_QUANT_HP_30000_H
#define DYNAMIC_MX_QUANT_HP_30000_H

#include "dynamic_mx_quant_common.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace DynamicMxQuant {
using namespace AscendC;

template <typename xDtype, typename yDtype>
class DynamicMxQuantHP30000 {
public:
    __aicore__ inline DynamicMxQuantHP30000(const DynamicMxQuant4OptimizeTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitParams();
    __aicore__ inline void InitCalcParams(int64_t index);
    template <const bool scaleAlg, RoundMode roundMode>
    __aicore__ inline void ProcessOneLoop(int64_t index);
    __aicore__ inline void CopyOut(int64_t yOffset, int64_t scaleOutOffset, int64_t blockCount, int64_t dataLen);
    __aicore__ inline void CopyIn(int64_t offset, int64_t blockCount, int64_t dataLen);
    template <const bool scaleAlg, RoundMode roundMode>
    __aicore__ inline void ComputeAll(int64_t blockCount, int64_t dataLen);

    __aicore__ inline void ComputeMaxExpOCP(
        __ubuf__ xDtype* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint32_t totalCountInUB, uint16_t loopNum);

    __aicore__ inline void ComputeScaleOCP(
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale);

    template <RoundMode roundMode>
    __aicore__ inline void ComputeData(
        __ubuf__ xDtype* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ uint8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum);

private:
    // tiling data
    const DynamicMxQuant4OptimizeTilingData* tilingData_;

    // pipe & queue & buf
    TPipe* pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue;
    TQue<QuePosition::VECOUT, DB_BUFFER> mxScaleQueue;
    TBuf<TPosition::VECCALC> maxExpBuffer_;
    TBuf<TPosition::VECCALC> maxhalfScaleBuffer_;

    // gm
    GlobalTensor<xDtype> xGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;

    // base varible
    int64_t blockIdx_ = 0;
    int64_t blockOffset_ = 0;
    int64_t loopPerCore_ = 0;
    int64_t ubRowLen_ = 0;
    int64_t ubRowLenTail_ = 0;
    int64_t ubRowCount_ = 0;
    int64_t ubRowCountTail_ = 0;
    int64_t mGroupSizeInOneN_ = 0;
    int64_t roundMode_ = 0;
    int64_t blockCountPerPage_ = 0;
    uint32_t INV_DTYPE_MAX = 0;
    uint16_t DTYPE_Y_MAX_EXP = 0;
    uint16_t blockSize_ = 0;

    // runtime varible
    int64_t calcRow_ = 0;
    int64_t calcCol_ = 0;
    int64_t ubOffset_ = 0;
    int64_t scaleOffset_ = 0;
    int64_t calcBlockLoop_ = 0;
    int64_t calcBlockTail_ = 0;
    int64_t dataLen16Align_ = 0;
    int64_t dataLen32Align_ = 0;
    int64_t dataLen64Align_ = 0;
    bool scaleNeedsPad_ = false;
    bool scaleAlg_ = false;
    uint16_t f8Emax_ = 0;
    uint32_t dtypeMax = 0;
    int64_t vlForHalfNumber_ = 0;
};

template <typename xDtype, typename yDtype>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::InitParams()
{
    blockIdx_ = GetBlockIdx();
    int64_t headCoreNum = tilingData_->totalTaskNum <= tilingData_->totalCoreNum ?
                              tilingData_->totalTaskNum :
                              tilingData_->totalTaskNum % tilingData_->usedCoreNum;
    if (blockIdx_ < headCoreNum) {
        loopPerCore_ = tilingData_->rowPerHeadCore;
        blockOffset_ = blockIdx_ * loopPerCore_;
    } else {
        loopPerCore_ = tilingData_->rowPerTailCore;
        blockOffset_ = headCoreNum * tilingData_->rowPerHeadCore + (blockIdx_ - headCoreNum) * loopPerCore_;
    }

    blockSize_ = static_cast<uint16_t>(tilingData_->blockSize);

    // 一次vf计算的行长度，如果是tail后续处理
    ubRowLen_ = 256;
    ubRowLenTail_ = tilingData_->postAxisSize % ubRowLen_ == 0 ? ubRowLen_ : tilingData_->postAxisSize % ubRowLen_;

    // 一次UB计算的行数，如果是tail后续处理
    ubRowCount_ = tilingData_->groupPerUb * 32;
    ubRowCountTail_ =
        tilingData_->preAxisSize % ubRowCount_ == 0 ? ubRowCount_ : tilingData_->preAxisSize % ubRowCount_;

    if constexpr (IsSame<DTYPE_Y, fp8_e4m3fn_t>::value) {
        DTYPE_Y_MAX_EXP = FP8_E4M3_MAX_EXP;
        INV_DTYPE_MAX = FP8_E4M3_MAX;
    } else if constexpr (IsSame<DTYPE_Y, fp8_e5m2_t>::value) {
        DTYPE_Y_MAX_EXP = FP8_E5M2_MAX_EXP;
        INV_DTYPE_MAX = FP8_E5M2_MAX;
    } else if constexpr (IsSame<DTYPE_Y, fp4x2_e2m1_t>::value) {
        DTYPE_Y_MAX_EXP = FP4_E2M1_BF16_MAX_EXP;
    }

    roundMode_ = tilingData_->roundMode;
    scaleAlg_ =
        (IsSame<DTYPE_Y, fp4x2_e2m1_t>::value || IsSame<DTYPE_Y, fp4x2_e1m2_t>::value) ? false : tilingData_->scaleAlg;
}

template <typename xDtype, typename yDtype>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::InitCalcParams(int64_t index)
{
    calcRow_ = ((blockOffset_ + index) % tilingData_->nAlignBlockSize == tilingData_->nAlignBlockSize - 1) ?
                   ubRowLenTail_ :
                   ubRowLen_; // 本次ub计算的列数
    calcCol_ = ((blockOffset_ + index) / tilingData_->nAlignBlockSize % tilingData_->mAlignBlockSize) ==
                       (tilingData_->mAlignBlockSize - 1) ?
                   ubRowCountTail_ :
                   ubRowCount_; // 本次ub计算的行数

    int64_t nIdx = (blockOffset_ + index) % tilingData_->nAlignBlockSize;
    int64_t mIdx = (blockOffset_ + index) / tilingData_->nAlignBlockSize;
    ubOffset_ =
        mIdx * tilingData_->postAxisSize * (tilingData_->preAxisSize / tilingData_->mAlignBlockSize) + nIdx * 256;
    scaleOffset_ =
        mIdx * tilingData_->postAxisSize / blockSize_ * (tilingData_->preAxisSize / tilingData_->mAlignBlockSize) +
        nIdx * 8;

    // Align for fp16, fp8, fp4
    dataLen16Align_ = (calcRow_ + 15) / 16 * 16;
    dataLen32Align_ = (calcRow_ + 31) / 32 * 32;
    dataLen64Align_ = (calcRow_ + 63) / 64 * 64;
}

template <typename xDtype, typename yDtype>
template <const bool scaleAlg, RoundMode roundMode>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::ProcessOneLoop(int64_t index)
{
    CopyIn(ubOffset_, calcCol_, calcRow_);
    ComputeAll<scaleAlg, roundMode>(calcCol_, calcRow_);
    CopyOut(ubOffset_, scaleOffset_, calcCol_, calcRow_);
}

template <typename xDtype, typename yDtype>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::CopyIn(
    int64_t offset, int64_t blockCount, int64_t dataLen)
{
    int64_t rightPadding = (dataLen * sizeof(xDtype) + 31) / 32 * 32 / sizeof(xDtype) - dataLen;
    DataCopyExtParams copyInParams = {
        static_cast<uint16_t>(blockCount), static_cast<uint32_t>(dataLen * sizeof(xDtype)),
        static_cast<uint32_t>((tilingData_->postAxisSize - dataLen) * sizeof(xDtype)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPadExtParams<xDtype> padParams{true, 0, static_cast<uint8_t>(rightPadding), 0};

    LocalTensor<xDtype> xLocal = inQueue.template AllocTensor<xDtype>();
    DataCopyPad(xLocal, xGm_[offset], copyInParams, padParams);
    inQueue.template EnQue(xLocal);
}

template <typename xDtype, typename yDtype>
template <const bool scaleAlg, RoundMode roundMode>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::ComputeAll(int64_t blockCount, int64_t dataLen)
{
    LocalTensor<xDtype> x = inQueue.template DeQue<xDtype>();
    LocalTensor<uint16_t> mxScale = mxScaleQueue.template AllocTensor<uint16_t>();
    LocalTensor<uint8_t> y = outQueue.template AllocTensor<uint8_t>();
    LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
    LocalTensor<uint16_t> halfScaleLocal = maxhalfScaleBuffer_.Get<uint16_t>();

    auto xAddr = (__ubuf__ xDtype*)x.GetPhyAddr();
    auto yAddr = (__ubuf__ uint8_t*)y.GetPhyAddr();
    auto mxScaleAddr = (__ubuf__ uint16_t*)mxScale.GetPhyAddr();
    auto maxExpAddr = (__ubuf__ uint16_t*)maxExpLocal.GetPhyAddr();
    auto halfScaleLocalAddr = (__ubuf__ uint16_t*)halfScaleLocal.GetPhyAddr();

    ComputeMaxExpOCP(xAddr, maxExpAddr, dataLen * blockCount, blockCount);

    ComputeScaleOCP(
        maxExpAddr, mxScaleAddr, halfScaleLocalAddr, dataLen * blockCount / blockSize_,
        dataLen * blockCount / blockSize_ / vlForHalfNumber_);

    ComputeData<roundMode>(xAddr, halfScaleLocalAddr, yAddr, dataLen * blockCount, blockCount);

    mxScaleQueue.template EnQue(mxScale);
    outQueue.template EnQue(y);
    inQueue.template FreeTensor(x);
}

template <typename xDtype, typename yDtype>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::CopyOut(
    int64_t yOffset, int64_t scaleOutOffset, int64_t blockCount, int64_t dataLen)
{
    uint16_t outBurst = 0;
    uint32_t outBlockLen = 0;
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    int64_t YOffset = yOffset;

    if constexpr (IsSame<yDtype, fp4x2_e2m1_t>::value || IsSame<yDtype, fp4x2_e1m2_t>::value) {
        outBurst = blockCount;
        outBlockLen = dataLen / DIGIT_TWO * sizeof(uint8_t);
        srcStride = 0;
        dstStride = (tilingData_->postAxisSize - dataLen) / DIGIT_TWO * sizeof(uint8_t);
        YOffset = yOffset / DIGIT_TWO;
    } else {
        outBurst = blockCount;
        outBlockLen = dataLen * sizeof(uint8_t);
        srcStride = 0;
        dstStride = (tilingData_->postAxisSize - dataLen) * sizeof(uint8_t);
        YOffset = yOffset;
    }
    DataCopyExtParams yCopyOutParams = {
        static_cast<uint16_t>(outBurst), static_cast<uint32_t>(outBlockLen), static_cast<uint32_t>(srcStride),
        static_cast<uint32_t>(dstStride), static_cast<uint32_t>(0)};

    DataCopyExtParams scaleCopyOutParams = {0, 0, 0, 0, 0};
    scaleCopyOutParams.blockCount = blockCount;
    scaleCopyOutParams.blockLen = dataLen / blockSize_;
    scaleCopyOutParams.srcStride = 0;
    scaleCopyOutParams.dstStride = (tilingData_->postAxisSize / blockSize_ - dataLen / blockSize_) * sizeof(uint8_t);

    LocalTensor<uint8_t> yLocal = outQueue.template DeQue<uint8_t>();
    DataCopyPad(yGm_[YOffset], yLocal, yCopyOutParams);
    outQueue.FreeTensor(yLocal);

    LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue.template DeQue<uint8_t>();
    DataCopyPad<uint8_t, PaddingMode::Compact>(mxScaleGm_[scaleOutOffset], mxScaleLocal, scaleCopyOutParams);
    mxScaleQueue.FreeTensor(mxScaleLocal);
}

template <typename xDtype, typename yDtype>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::ComputeMaxExpOCP(
    __ubuf__ xDtype* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint32_t totalCountInUB, uint16_t loopNum)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<xDtype> vdExp0;
        AscendC::MicroAPI::RegTensor<xDtype> vdExp1;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpSelect0;
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpSelect1;
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract0;
        AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract1;

        AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16;
        AscendC::MicroAPI::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);

        AscendC::MicroAPI::RegTensor<uint16_t> invalidMaskFP16;
        AscendC::MicroAPI::Duplicate(invalidMaskFP16, INVALID_FLOAT16);
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
        AscendC::MicroAPI::MaskReg scaleMask1;
        AscendC::MicroAPI::MaskReg scaleMask2;
        AscendC::MicroAPI::MaskReg invalidDataMask0;
        AscendC::MicroAPI::MaskReg invalidDataMask1;
        AscendC::MicroAPI::UnalignReg u1;
        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
            AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
        for (uint16_t i = 0; i < loopNum; i++) {
            scaleMask1 = AscendC::MicroAPI::UpdateMask<xDtype>(totalCountInUB);
            scaleMask2 = AscendC::MicroAPI::UpdateMask<xDtype>(totalCountInUB);
            AscendC::MicroAPI::DataCopy<
                xDtype, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, vlForHalfNumber_ * DIGIT_TWO);
            if constexpr (IsSame<xDtype, half>::value) {
                AscendC::MicroAPI::And(
                    vdExpSelect0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, invalidMaskFP16, scaleMask1);
                AscendC::MicroAPI::And(
                    vdExpSelect1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, invalidMaskFP16, scaleMask1);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask0, vdExpSelect0, invalidMaskFP16, scaleMask1);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask1, vdExpSelect1, invalidMaskFP16, scaleMask1);
                AscendC::MicroAPI::Cast<bfloat16_t, xDtype, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, scaleMask1);
                AscendC::MicroAPI::Cast<bfloat16_t, xDtype, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, scaleMask1);
                AscendC::MicroAPI::And(
                    vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16, scaleMask1);
                AscendC::MicroAPI::And(
                    vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16, scaleMask1);
                AscendC::MicroAPI::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
                AscendC::MicroAPI::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
            } else {
                AscendC::MicroAPI::And(
                    vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
                AscendC::MicroAPI::And(
                    vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);
            }

            AscendC::MicroAPI::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
            AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);

            AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, u1, 8);
        }
        AscendC::MicroAPI::DataCopyUnAlignPost(maxExpAddr, u1, 0);
    }
    return;
}

template <typename xDtype, typename yDtype>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::ComputeScaleOCP(
    __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
    uint32_t totalScaleInUB, uint16_t loopNumScale)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint16_t> expMask;
        AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_BF16);
        AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;

        AscendC::MicroAPI::RegTensor<xDtype> vdExp0;
        AscendC::MicroAPI::RegTensor<xDtype> vdExp1;

        AscendC::MicroAPI::MaskReg cmpResult;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg cmpResultSub;
        AscendC::MicroAPI::MaskReg preMaskScale;
        AscendC::MicroAPI::RegTensor<uint16_t> maxExpValue;
        AscendC::MicroAPI::Duplicate(maxExpValue, f8Emax_);
        AscendC::MicroAPI::RegTensor<uint16_t> sharedExp;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleValue;
        AscendC::MicroAPI::RegTensor<uint16_t> scaleBias;
        AscendC::MicroAPI::Duplicate(scaleBias, BF16_EXP_BIAS);
        AscendC::MicroAPI::RegTensor<uint16_t> halfScale;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
        AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;
        AscendC::MicroAPI::Duplicate(zeroRegTensor, 0);
        AscendC::MicroAPI::RegTensor<uint16_t> nanRegTensor;
        AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        AscendC::MicroAPI::MaskReg invalidDataMask;
        AscendC::MicroAPI::MaskReg specialDataMask;
        AscendC::MicroAPI::RegTensor<uint16_t> specialExpRegTensor;
        AscendC::MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
        preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(totalScaleInUB);
        for (uint16_t i = 0; i < loopNumScale; i++) {
            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, maxExpAddr, vlForHalfNumber_);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale); // INF/NAN
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            AscendC::MicroAPI::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

            AscendC::MicroAPI::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            AscendC::MicroAPI::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);

            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                mxScaleLocalAddr, scaleValue, vlForHalfNumber_ / DIGIT_TWO, preMaskScale);

            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            AscendC::MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            AscendC::MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                halfScaleLocalAddr, halfScale, vlForHalfNumber_, preMaskScale);
        }
    }
    return;
}

template <typename xDtype, typename yDtype>
template <RoundMode roundMode>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::ComputeData(
    __ubuf__ xDtype* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ uint8_t* outLocalAddr,
    uint32_t totalCountInUB, uint16_t loopNum)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::MaskReg dataMask1;
        AscendC::MicroAPI::MaskReg dataMask2;
        AscendC::MicroAPI::MaskReg dataMask3;
        AscendC::MicroAPI::MaskReg dataMask4;
        AscendC::MicroAPI::MaskReg dataMask5;
        AscendC::MicroAPI::MaskReg maskAll =
            AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
        AscendC::MicroAPI::RegTensor<float> floatScaleForMul;
        AscendC::MicroAPI::RegTensor<xDtype> vdExp0;
        AscendC::MicroAPI::RegTensor<xDtype> vdExp1;
        AscendC::MicroAPI::RegTensor<xDtype> vdExp0Convert;
        AscendC::MicroAPI::RegTensor<xDtype> vdExp1Convert;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;
        AscendC::MicroAPI::RegTensor<float> vdExp0FP32Zero;
        AscendC::MicroAPI::RegTensor<float> vdExp0FP32One;
        AscendC::MicroAPI::RegTensor<float> vdExp1FP32Zero;
        AscendC::MicroAPI::RegTensor<float> vdExp1FP32One;
        AscendC::MicroAPI::RegTensor<yDtype> vdExp0FP8Zero;
        AscendC::MicroAPI::RegTensor<yDtype> vdExp0FP8One;
        AscendC::MicroAPI::RegTensor<yDtype> vdExp1FP8Zero;
        AscendC::MicroAPI::RegTensor<yDtype> vdExp1FP8One;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp0FP4;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp1FP4;
        static constexpr AscendC::MicroAPI::CastTrait castTrait = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};
        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
            AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
        static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to80 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to81 = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to82 = {
            AscendC::MicroAPI::RegLayout::TWO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to83 = {
            AscendC::MicroAPI::RegLayout::THREE, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        dataMask1 = AscendC::MicroAPI::CreateMask<xDtype>();
        dataMask2 = AscendC::MicroAPI::CreateMask<xDtype>();
        dataMask3 = AscendC::MicroAPI::CreateMask<xDtype>();
        dataMask4 = AscendC::MicroAPI::CreateMask<xDtype>();
        dataMask5 = AscendC::MicroAPI::CreateMask<yDtype>();
        for (uint16_t i = 0; i < loopNum; i++) {
            AscendC::MicroAPI::DataCopy<
                xDtype, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, vlForHalfNumber_ * DIGIT_TWO);
            AscendC::MicroAPI::DataCopy<
                uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                halfScaleForMul, halfScaleLocalAddr, 8);
            if constexpr (IsSame<xDtype, half>::value) {
                AscendC::MicroAPI::Cast<float, xDtype, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                AscendC::MicroAPI::Cast<float, xDtype, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(
                    floatScaleForMul, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
                AscendC::MicroAPI::Mul(vdExp0FP32Zero, vdExp0FP32Zero, floatScaleForMul, dataMask3);
                AscendC::MicroAPI::Mul(vdExp0FP32One, vdExp0FP32One, floatScaleForMul, dataMask4);
                AscendC::MicroAPI::Cast<float, xDtype, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask1);
                AscendC::MicroAPI::Cast<float, xDtype, castTraitOne>(vdExp1FP32One, vdExp1, dataMask1);
                AscendC::MicroAPI::Mul(vdExp1FP32Zero, vdExp1FP32Zero, floatScaleForMul, dataMask3);
                AscendC::MicroAPI::Mul(vdExp1FP32One, vdExp1FP32One, floatScaleForMul, dataMask4);
            } else {
                AscendC::MicroAPI::Mul(
                    vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<xDtype>&)halfScaleForMul, dataMask1);
                AscendC::MicroAPI::Mul(
                    vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<xDtype>&)halfScaleForMul, dataMask1);
                AscendC::MicroAPI::Cast<float, xDtype, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                AscendC::MicroAPI::Cast<float, xDtype, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                AscendC::MicroAPI::Cast<float, xDtype, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask2);
                AscendC::MicroAPI::Cast<float, xDtype, castTraitOne>(vdExp1FP32One, vdExp1, dataMask2);
            }
            AscendC::MicroAPI::Cast<yDtype, float, castTrait32to80>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
            AscendC::MicroAPI::Cast<yDtype, float, castTrait32to82>(vdExp0FP8One, vdExp0FP32One, dataMask3);
            AscendC::MicroAPI::Cast<yDtype, float, castTrait32to81>(vdExp1FP8Zero, vdExp1FP32Zero, dataMask4);
            AscendC::MicroAPI::Cast<yDtype, float, castTrait32to83>(vdExp1FP8One, vdExp1FP32One, dataMask4);

            AscendC::MicroAPI::Add(
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8One, dataMask5);
            AscendC::MicroAPI::Add(
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp1FP8Zero, dataMask5);
            AscendC::MicroAPI::Add(
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp1FP8One, dataMask5);

            AscendC::MicroAPI::DataCopy<
                uint8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE, AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                outLocalAddr, (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero, 256, dataMask5);
        }
    }
    return;
}

template <typename xDtype, typename yDtype>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale)
{
#if (__NPU_ARCH__ == 3101)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    // init block params
    InitParams();

    vlForHalfNumber_ = Ops::Base::GetVRegSize() / sizeof(xDtype);

    xGm_.SetGlobalBuffer((__gm__ xDtype*)(x));
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y));
    mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale));

    int64_t inBufferSize_ = Ops::Base::CeilAlign(
        static_cast<int64_t>(ubRowLen_ * ubRowCount_ * sizeof(xDtype)),
        static_cast<int64_t>(Ops::Base::GetUbBlockSize()));
    int64_t mxScaleBufferSize_ = Ops::Base::CeilAlign(
        static_cast<int64_t>(ubRowLen_ * ubRowCount_ / blockSize_), static_cast<int64_t>(Ops::Base::GetUbBlockSize()));
    int64_t outBufferSize_ = Ops::Base::CeilAlign(
        static_cast<int64_t>(ubRowLen_ * ubRowCount_), static_cast<int64_t>(Ops::Base::GetUbBlockSize()));
    int64_t tmpBufferSize_ = Ops::Base::CeilAlign(
        static_cast<int64_t>(ubRowLen_ * ubRowCount_ / blockSize_), static_cast<int64_t>(Ops::Base::GetUbBlockSize()));
    int64_t tmpScaleBufferSize_ = Ops::Base::CeilAlign(
        static_cast<int64_t>(ubRowLen_ * ubRowCount_ / blockSize_ * sizeof(xDtype)),
        static_cast<int64_t>(Ops::Base::GetUbBlockSize()));

    pipe_->InitBuffer(inQueue, DB_BUFFER, inBufferSize_);
    pipe_->InitBuffer(mxScaleQueue, DB_BUFFER, mxScaleBufferSize_);
    pipe_->InitBuffer(outQueue, DB_BUFFER, outBufferSize_);
    pipe_->InitBuffer(maxhalfScaleBuffer_, tmpBufferSize_);
    pipe_->InitBuffer(maxExpBuffer_, tmpScaleBufferSize_);

    if constexpr (IsSame<yDtype, fp8_e4m3fn_t>::value) {
        f8Emax_ = FP8_E4M3_MAX_EXP;
        dtypeMax = FP8_E4M3_MAX;
    } else {
        f8Emax_ = FP8_E5M2_MAX_EXP;
        dtypeMax = FP8_E5M2_MAX;
    }
}

template <typename xDtype, typename yDtype>
__aicore__ inline void DynamicMxQuantHP30000<xDtype, yDtype>::Process()
{
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    for (int64_t i = 0; i < loopPerCore_; i++) {
        // init runtime ub params
        InitCalcParams(i);
        if constexpr (IsSame<DTYPE_Y, fp8_e4m3fn_t>::value || IsSame<DTYPE_Y, fp8_e5m2_t>::value) {
            if (scaleAlg_) {
                ProcessOneLoop<true, RoundMode::CAST_RINT>(i);
            } else {
                ProcessOneLoop<false, RoundMode::CAST_RINT>(i);
            }
        } else if (roundMode_ == MODE_RINT) {
            if (scaleAlg_) {
                ProcessOneLoop<true, RoundMode::CAST_RINT>(i);
            } else {
                ProcessOneLoop<false, RoundMode::CAST_RINT>(i);
            }
        } else if (roundMode_ == MODE_ROUND) {
            if (scaleAlg_) {
                ProcessOneLoop<true, RoundMode::CAST_ROUND>(i);
            } else {
                ProcessOneLoop<false, RoundMode::CAST_ROUND>(i);
            }
        } else if (roundMode_ == MODE_FLOOR) {
            if (scaleAlg_) {
                ProcessOneLoop<true, RoundMode::CAST_FLOOR>(i);
            } else {
                ProcessOneLoop<false, RoundMode::CAST_FLOOR>(i);
            }
        }
    }
}

} // namespace DynamicMxQuant
#endif // DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_FP8_H