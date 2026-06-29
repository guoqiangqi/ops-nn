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
 * \file grouped_dynamic_mx_quant_not_tail_axis_fp8.h
 * \brief
 */

#ifndef GROUPED_DYNAMIC_MX_QUANT_DEMO_H
#define GROUPED_DYNAMIC_MX_QUANT_DEMO_H
#include "grouped_dynamic_mx_quant_common.h"
#include "grouped_dynamic_mx_quant_tilingdata.h"
#include "grouped_dynamic_mx_quant_struct.h"
#include "grouped_split_base.h"
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace GroupedDynamicMxQuant {
using namespace AscendC;
#define FLOAT_OVERFLOW_MODE_CTRL 60

constexpr int64_t NUM_TWO = 2;


template <typename T, typename U>
class GroupedDynamicMxQuantFP8 : public GroupedSplitBase::GroupedSplit<GroupedDynamicMxQuantFP8<T, U>> {
public:
    __aicore__ inline GroupedDynamicMxQuantFP8(const GroupedDynamicMxQuantTilingData* tilingData, TPipe* pipe) : tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessOneLoop(const int64_t curBlockRowSize, const int64_t curBlockColSize, const int64_t blockRowIdx, const int64_t blockColIdx, const int64_t groupStart, const int64_t groupIdx);

private:
    __aicore__ inline void InitTilingData();
    __aicore__ inline void SplitPostAxisCompute(int64_t dataLen, int64_t blockCount);
    __aicore__ inline void CopyIn(int64_t offset, int64_t blockCount, int64_t dataLen);
    __aicore__ inline void CopyOut(int64_t xOffset, int64_t scaleOffset, int64_t blockCount, int64_t dataLen);
    template <const bool padMode>
    __aicore__ inline void ComputeOcp(int64_t dataLen, uint16_t loop0, uint16_t loop1, __ubuf__ T *xAddr, __ubuf__ uint8_t *mxScaleAddr, __ubuf__ uint8_t *yAddr);
    __aicore__ inline void ComputeOcpScale(int64_t dataLen, uint16_t loop0, __ubuf__ T *xAddr, Reg::RegTensor<uint8_t>& scaleReg, Reg::RegTensor<uint16_t>& reversedScaleReg);
    __aicore__ inline void ComputeData(int64_t dataLen, uint16_t loop0, __ubuf__ T *xAddr, __ubuf__ uint8_t *yAddr, Reg::RegTensor<uint16_t> reversedScaleReg);


private:
    TPipe *pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue_;
    TQue<QuePosition::VECOUT, DB_BUFFER> mxScaleQueue_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<int32_t> groupIndexGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;

    const GroupedDynamicMxQuantTilingData* tilingData_{};

    int64_t coreIdx_ = 0;
    int64_t rowSize_ = 0;
    int64_t colSize_ = 0;
    int64_t blockRowSize_ = 128;
    int64_t blockColSize_ = 64;
    int64_t blockRowTailSize_ = 0;
    int64_t blockRowCount_ = 0;
    int64_t groupNum_ = 0;
    int64_t totalCoreNum_ = 0;
    int64_t scaleAlg_ = 0;
};


template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::Init(GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale)
{
#if (__NPU_ARCH__ == 3510)
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif

    coreIdx_ = GetBlockIdx();
    if (this->coreIdx_ >= tilingData_->usedCoreNum) {
        return;
    }
    this->InitGroup(groupIndex);
    InitTilingData();
    
    int64_t bufferSize = blockColSize_ * blockRowSize_ * sizeof(T);

    this->xGm_.SetGlobalBuffer((__gm__ T *)(x));
    this->yGm_.SetGlobalBuffer((__gm__ uint8_t *)(y));
    this->mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t *)(mxScale));

    bufferSize = Ops::Base::CeilAlign(bufferSize, static_cast<int64_t>(Ops::Base::GetUbBlockSize()));
    this->pipe_->InitBuffer(this->inQueue_, DB_BUFFER, bufferSize);
    this->pipe_->InitBuffer(this->mxScaleQueue_, DB_BUFFER, bufferSize);
    this->pipe_->InitBuffer(this->outQueue_, DB_BUFFER, bufferSize);
}

template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::InitTilingData()
{
    blockRowCount_ = tilingData_->uo;
    blockRowTailSize_ = tilingData_->tailUbFactor;
    groupNum_ = tilingData_->groupSize;
    totalCoreNum_ = tilingData_->totalCoreNum;
    rowSize_ = tilingData_->postAxisSize;
    colSize_ = tilingData_->preAxisSize;
    scaleAlg_ = tilingData_->scaleAlg;
}

template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::Process()
{
    this->ProcessBase(totalCoreNum_, coreIdx_, groupNum_, blockColSize_, blockRowSize_, blockRowTailSize_, blockRowCount_);
}

template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::ProcessOneLoop(const int64_t curBlockRowSize, const int64_t curBlockColSize, const int64_t blockRowIdx, const int64_t blockColIdx, const int64_t groupStart, const int64_t groupIdx)
{
    int64_t xOffset = (groupStart + blockColIdx * blockColSize_) * rowSize_ + blockRowIdx * blockRowSize_;
    int64_t scaleOffset = (groupStart / 64 + groupIdx + blockColIdx) * rowSize_ * NUM_TWO + blockRowIdx * blockRowSize_ * NUM_TWO;

    CopyIn(xOffset, curBlockColSize, curBlockRowSize);
    SplitPostAxisCompute(curBlockColSize, (curBlockRowSize + 31) / 32 * 32);
    CopyOut(xOffset, scaleOffset, curBlockColSize, curBlockRowSize);
}


template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::CopyIn(int64_t offset, int64_t blockCount, int64_t dataLen)
{
    DataCopyExtParams inCopyParams_ = {
        static_cast<uint16_t>(blockCount),
        static_cast<uint32_t>(dataLen * sizeof(T)),
        static_cast<uint32_t>((rowSize_ - dataLen) * sizeof(T)),
        static_cast<uint32_t>((dataLen + 31) / 32 * 2 - (dataLen + 15) / 16),
        static_cast<uint32_t>(0)
    };
    
    DataCopyPadExtParams<T> padParams_ = { false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0) };
    LocalTensor<T> x = inQueue_.AllocTensor<T>();
    DataCopyPad(x, xGm_[offset], inCopyParams_, padParams_);
    inQueue_.EnQue(x);
}

template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::CopyOut(int64_t xOffset, int64_t scaleOffset,
    int64_t blockCount, int64_t dataLen)
{
    DataCopyExtParams outCopyParams_ = {
        static_cast<uint16_t>(blockCount),
        static_cast<uint32_t>(dataLen * sizeof(uint8_t)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>((rowSize_ - dataLen) * sizeof(uint8_t)),
        static_cast<uint32_t>(0)
    };

    DataCopyExtParams scaleCopyOutParams = {
        static_cast<uint16_t>(1), 
        static_cast<uint32_t>(dataLen * 2 * sizeof(uint8_t)),
        static_cast<uint32_t>(0),  // 搬入pad做完交织后变成2倍pad
        static_cast<uint32_t>(2 * (rowSize_ - dataLen) * sizeof(uint8_t)), 
        static_cast<uint32_t>(0)
    };

    LocalTensor<uint8_t> y = outQueue_.DeQue<uint8_t>();
    DataCopyPad(yGm_[xOffset], y, outCopyParams_);
    outQueue_.FreeTensor(y);

    LocalTensor<uint8_t> mxScale = mxScaleQueue_.DeQue<uint8_t>();
    DataCopyPad(mxScaleGm_[scaleOffset], mxScale, scaleCopyOutParams);
    mxScaleQueue_.FreeTensor(mxScale);
}
64 * 128
30 *128
50 *128
template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::SplitPostAxisCompute(int64_t blockCount, int64_t dataLen)
{
    LocalTensor<T> x = this->inQueue_.template DeQue<T>();
    LocalTensor<uint8_t> mxScale = this->mxScaleQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> y = this->outQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> tmpBuff = calcBuf_.Get<uint8_t>();

    auto xAddr = (__ubuf__ T *)x.GetPhyAddr();
    auto mxScaleAddr = (__ubuf__ uint8_t *)tmpBuff.GetPhyAddr();
    auto yAddr = (__ubuf__ uint8_t *)y.GetPhyAddr();

    uint16_t loop0 = 0;
    uint16_t loop1 = 0;

    if(blockCount <= 32) {
        loop0 = static_cast<uint16_t>(blockCount);
        loop1 = 0;
        if (scaleAlg_ == 0) {
            ComputeOcp<0>(dataLen, loop0, loop1, xAddr, mxScaleAddr, yAddr);
        } else if (scaleAlg_ == 1) {
            ComputeOcp<0>(dataLen, loop0, loop1, xAddr, mxScaleAddr, yAddr);
        }
    } else {
        loop0 = static_cast<uint16_t>(BLOCK_SIZE);
        loop1 = static_cast<uint16_t>(blockCount - BLOCK_SIZE);
        if (scaleAlg_ == 0) {
            ComputeOcp<1>(dataLen, loop0, loop1, xAddr, mxScaleAddr, yAddr);
        } else if (scaleAlg_ == 1) {
            ComputeOcp<1>(dataLen, loop0, loop1, xAddr, mxScaleAddr, yAddr);
        }
    }

    this->mxScaleQueue_.template EnQue(mxScale);
    this->outQueue_.template EnQue(y);
    this->inQueue_.template FreeTensor(x);
}

template <typename T, typename U>
template <const int64_t padMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::ComputeOcp(int64_t dataLen, uint16_t loop0, uint16_t loop1, __ubuf__ T *xAddr, __ubuf__ uint8_t *mxScaleAddr, __ubuf__ uint8_t *yAddr)
{
    int64_t offset = dataLen * BLOCK_SIZE;
     __VEC_SCOPE__
    {
        Reg::RegTensor<uint8_t> scaleReg0;
        Reg::RegTensor<uint16_t> reversedScaleReg0;
        Reg::RegTensor<uint8_t> scaleReg1;
        Reg::RegTensor<uint16_t> reversedScaleReg1;

        ComputeOcpScale(dataLen, loop0, xAddr, scaleReg0, reversedScaleReg0);
        ComputeData(dataLen, loop0, xAddr, yAddr, reversedScaleReg0);
        if constexpr (padMode == 0) {
            Reg::Duplicate(scaleReg1, 0);
        } else {
            ComputeOcpScale(dataLen, loop1, xAddr + offset, scaleReg1, reversedScaleReg1);
            ComputeData(dataLen, loop1, xAddr + offset, yAddr + offset, reversedScaleReg1);
        }
        Reg::LoadAlign<uint8_t, Reg::StoreDist::DIST_INTLV_B8>(mxScaleAddr, scaleReg0, scaleReg1, maskAll);
    }
}
template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::ComputeOcpScale(int64_t dataLen, uint16_t loop, __ubuf__ T *xAddr, Reg::RegTensor<uint8_t>& scaleReg, Reg::RegTensor<uint16_t>& reversedScaleReg)
{
    Reg::RegTensor<T> xReg;
    Reg::RegTensor<bfloat16_t> xBf16Reg;
    Reg::RegTensor<uint16_t> expReg;
    Reg::RegTensor<uint16_t> expMaxReg;
    Reg::RegTensor<uint16_t> mxScaleReg;

    Reg::RegTensor<uint16_t> infReg;
    Reg::RegTensor<uint16_t> fp8ExpMaxReg;
    Reg::RegTensor<uint16_t> fp8NanReg;
    Reg::RegTensor<uint16_t> zeroReg;
    Reg::RegTensor<uint16_t> biasReg;
    Reg::RegTensor<uint16_t> nanReg;
    Reg::RegTensor<uint16_t> specialExpReg;

    Reg::MaskReg invalidDataMask;
    Reg::MaskReg infMask;
    Reg::MaskReg specialDataMask;
    Reg::MaskReg maskAll = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();

    if constexpr (IsSame<U, fp8_e4m3fn_t>::value){
        Reg::Duplicate(fp8ExpMaxReg, FP8_E4M3_MAX_EXP);
    } else if constexpr (IsSame<U, fp8_e5m2_t>::value){
        Reg::Duplicate(fp8ExpMaxReg, FP8_E5M2_MAX_EXP);
    }
    Reg::Duplicate(infReg, MAX_EXP_FOR_BF16);
    Reg::Duplicate(fp8NanReg, MAX_EXP_FOR_FP8);
    Reg::Duplicate(zeroReg, 0);
    Reg::Duplicate(biasReg, BF16_EXP_BIAS);
    Reg::Duplicate(nanReg, NAN_CUSTOMIZATION);
    Reg::Duplicate(specialExpReg, SPECIAL_EXP_THRESHOLD);

    Reg::Duplicate(expMaxReg, 0);
    for(uint16_t loopIdx1 = 0; loopIdx1 < loop; loopIdx1++) {
        Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(xReg, xAddr, dataLen);
        if constexpr (IsSame<T, half>::value) {
            Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBf16Reg, xReg, maskAll);
            Reg::And(expReg, (Reg::RegTensor<uint16_t>&)xBf16Reg, infReg, maskAll);
        } else {
            Reg::And(expReg, (Reg::RegTensor<uint16_t>&)xReg, infReg, maskAll);
        }
        Reg::Max(expMaxReg, expMaxReg, expReg, maskAll);
    }
    Reg::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxReg, infReg, maskAll);
    Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMaxReg, fp8ExpMaxReg, maskAll);
    Reg::Sub(expMaxReg, expMaxReg, fp8ExpMaxReg, maskAll);
    Reg::ShiftRights(mxScaleReg, expMaxReg, SHR_NUM_FOR_BF16, maskAll);
    Reg::Select<uint16_t>(mxScaleReg, mxScaleReg, fp8NanReg, infMask);
    Reg::Select<uint16_t>(mxScaleReg, mxScaleReg, zeroReg, invalidDataMask);
    Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(scaleReg, mxScaleReg);
    Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxReg, biasReg, maskAll);
    Reg::Sub(reversedScaleReg, biasReg, expMaxReg, maskAll);
    Reg::Select<uint16_t>(reversedScaleReg, reversedScaleReg, nanReg, infMask);
    Reg::Select<uint16_t>(reversedScaleReg, reversedScaleReg, zeroReg, invalidDataMask);
    Reg::Select<uint16_t>(reversedScaleReg, specialExpReg, reversedScaleReg, specialDataMask);
}

template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::ComputeCublasScale(int64_t dataLen, uint16_t loop, __ubuf__ T *xAddr, Reg::RegTensor<uint8_t>& scaleReg, Reg::RegTensor<uint16_t>& reversedScaleReg)
{
    Reg::RegTensor<T> xReg;
    Reg::RegTensor<T> xAbsReg;
    Reg::RegTensor<T> xMaxReg;
    Reg::RegTensor<float> xMax0Reg;
    Reg::RegTensor<float> xMax1Reg;
    Reg::RegTensor<uint32_t> expMax0Reg;
    Reg::RegTensor<uint32_t> expMax1Reg;
    Reg::RegTensor<uint32_t> manMax0Reg;
    Reg::RegTensor<uint32_t> manMax1Reg;
    Reg::RegTensor<uint16_t> expMax0Reg16;
    Reg::RegTensor<uint16_t> expMax1Reg16;

    Reg::RegTensor<uint16_t> absMaskReg;
    Reg::RegTensor<float> dstTypeMaxReg;
    Reg::RegTensor<uint32_t> manMaskReg;
    Reg::RegTensor<uint16_t> infReg;
    Reg::RegTensor<uint16_t> biasReg;
    Reg::RegTensor<uint16_t> nanReg;
    Reg::RegTensor<uint16_t> specialExpReg;

    Reg::MaskReg maskAll = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg p0;
    Reg::MaskReg p1;


    if constexpr (IsSame<U, fp8_e4m3fn_t>::value) {
        Reg::Duplicate(dstTypeMaxReg, FP8_E4M3_INV_MAX); // 1.0f / 448.0f
    } else if constexpr (IsSame<U, fp8_e5m2_t>::value) {
        Reg::Duplicate(dstTypeMaxReg, FP8_E5M2_INV_MAX);   // 1.0f / 57344.0f
    }
    Reg::Duplicate(absMaskReg, ABS_FOR_UINT16);
    Reg::Duplicate(manMaskReg, MAN_FOR_FP32);
    Reg::Duplicate(infReg, MAX_EXP_FOR_BF16);
    Reg::Duplicate(biasReg, BF16_EXP_BIAS);
    Reg::Duplicate(nanReg, NAN_CUSTOMIZATION);
    Reg::Duplicate(specialExpReg, SPECIAL_EXP_THRESHOLD);

    Reg::Duplicate(xMaxReg, 0);
    for(int i = 0; i < loop; i++) {
        Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(xReg, xAddr, dataLen);
        Reg::And((Reg::RegTensor<uint16_t>&)xAbsReg, (Reg::RegTensor<uint16_t>&)xReg, absMaskReg, maskAll);
        Reg::Max(xMaxReg, xMaxReg, xAbsReg, maskAll);
    }

    Reg::Cast<float, T, castTraitZero>(xMax0Reg, xMaxReg, maskAll);
    Reg::Cast<float, T, castTraitOne>(xMax1Reg, xMaxReg, maskAll);

    Reg::Mul(xMax0Reg, xMax0Reg, dstTypeMaxReg, maskAll);
    Reg::Mul(xMax1Reg, xMax1Reg, dstTypeMaxReg, maskAll);

    Reg::ShiftRights(expMax0Reg, (Reg::RegTensor<uint32_t>&)xMax0Reg, SHR_NUM_FOR_FP32, maskAll);
    Reg::And(manMax0Reg, (Reg::RegTensor<uint32_t>&)xMax0Reg, manMaskReg, maskAll);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, expMax0Reg, NUMBER_ZERO, maskAll);
    Reg::CompareScalar<uint32_t, CMPMODE::LT>(p0, expMax0Reg, NUMBER_TWO_FIVE_FOUR, p0);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, manMax0Reg, NUMBER_ZERO, p0);
    Reg::CompareScalar<uint32_t, CMPMODE::EQ>(p1, expMax0Reg, NUMBER_ZERO, maskAll);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(p1, manMax0Reg, NUMBER_HALF, p1);
    Reg::MaskXor(p0, p0, p1, maskAll);
    Reg::Adds(manMax0Reg, expMax0Reg, 1, maskAll);
    Reg::Select(expMax0Reg, manMax0Reg, expMax0Reg, p1);
    Reg::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(expMax0Reg16, expMax0Reg);

    Reg::ShiftRights(expMax1Reg, (Reg::RegTensor<uint32_t>&)xMax1Reg, SHR_NUM_FOR_FP32, maskAll);
    Reg::And(manMax1Reg, (Reg::RegTensor<uint32_t>&)xMax1Reg, manMaskReg, maskAll);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, expMax1Reg, NUMBER_ZERO, maskAll);
    Reg::CompareScalar<uint32_t, CMPMODE::LT>(p0, expMax1Reg, NUMBER_TWO_FIVE_FOUR, p0);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, manMax1Reg, NUMBER_ZERO, p0);
    Reg::CompareScalar<uint32_t, CMPMODE::EQ>(p1, expMax1Reg, NUMBER_ZERO, maskAll);
    Reg::CompareScalar<uint32_t, CMPMODE::GT>(p1, manMax1Reg, NUMBER_HALF, p1);
    Reg::MaskXor(p0, p0, p1, maskAll);
    Reg::Adds(manMax1Reg, expMax1Reg, 1, maskAll);
    Reg::Select(expMax1Reg, manMax1Reg, expMax1Reg, p1);
    Reg::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(expMax1Reg16, expMax1Reg);

    Reg::Interleave(expMax0Reg16, expMax1Reg16, expMax0Reg16, expMax1Reg16);
    Reg::ShiftLefts(expMax0Reg16, expMax0Reg16, SHR_NUM_FOR_BF16, maskAll);
    Reg::Pack<uint8_t, uint16_t, AscendC::MicroAPI::HighLowPart::LOWEST>(scaleReg, expMax0Reg16);

    AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(p0, expMax0Reg16, infReg, maskAll);
    AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(p1, expMax0Reg16, biasReg, maskAll);
    AscendC::MicroAPI::Sub(reversedScaleReg, biasReg, expMax0Reg16, maskAll);
    AscendC::MicroAPI::Select<uint16_t>(reversedScaleReg, reversedScaleReg, nanReg, p0);
    AscendC::MicroAPI::Select<uint16_t>(reversedScaleReg, specialExpReg, reversedScaleReg, p1);
}

template <typename T, typename U>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::ComputeData(int64_t dataLen, uint16_t loop, __ubuf__ T *xAddr, __ubuf__ uint8_t *yAddr, Reg::RegTensor<uint16_t> reversedScaleReg)
{
    Reg::RegTensor<T> xReg;
    Reg::RegTensor<float> reversedScale0Reg;
    Reg::RegTensor<float> reversedScale1Reg;
    Reg::RegTensor<float> x0Reg;
    Reg::RegTensor<float> x1Reg;
    Reg::RegTensor<uint8_t> y0Reg;
    Reg::RegTensor<uint8_t> y1Reg;

    Reg::MaskReg maskAll = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();


    Reg::Cast<float, bfloat16_t, castTraitZero>(reversedScale0Reg, (Reg::RegTensor<bfloat16_t>&)reversedScaleReg, maskAll);
    Reg::Cast<float, bfloat16_t, castTraitOne>(reversedScale1Reg, (Reg::RegTensor<bfloat16_t>&)reversedScaleReg, maskAll);
    for (uint16_t loopIdx2 = 0; loopIdx2 < loop; loopIdx2++) {
        Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(xReg, xAddr, dataLen);

        Reg::Cast<float, T, castTraitZero>(x0Reg, xReg, maskAll);
        Reg::Cast<float, T, castTraitOne>(x1Reg, xReg, maskAll);
        Reg::Mul(x0Reg, x0Reg, reversedScale0Reg, maskAll);
        Reg::Mul(x1Reg, x1Reg, reversedScale1Reg, maskAll);

        Reg::Cast<U, float, castTrait32to8>((Reg::RegTensor<U>&)y0Reg, x0Reg, maskAll);
        Reg::Cast<U, float, castTrait32to8>((Reg::RegTensor<U>&)y1Reg, x1Reg, maskAll);
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)y0Reg, (Reg::RegTensor<uint32_t>&)y0Reg);
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)y1Reg, (Reg::RegTensor<uint32_t>&)y1Reg);
        Reg::Interleave((Reg::RegTensor<uint16_t>&)y0Reg, (Reg::RegTensor<uint16_t>&)y1Reg, (Reg::RegTensor<uint16_t>&)y0Reg, (Reg::RegTensor<uint16_t>&)y1Reg);

        Reg::LoadAlign<uint8_t, Reg::StoreDist::DIST_PACK_B16, Reg::PostLiteral::POST_MODE_UPDATE>(yAddr, y0Reg, dataLen, maskAll);
    }
}


// template <typename T, typename U>
// __aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::ComputeOCP(int64_t dataLen, int64_t blockCount,
//     __ubuf__ T *xAddr, __ubuf__ uint8_t *mxScaleAddr, __ubuf__ uint8_t *yAddr)
// {
//     constexpr uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(T); // 寄存器单次处理能处理的长度
//     constexpr uint32_t vfNum = Ops::Base::GetVRegSize() / sizeof(float); // cast到FP32后单个寄存器中的元素个数
//     uint16_t regLoop = static_cast<uint16_t>(dataLen) / static_cast<uint16_t>(vfLen); // 当前loop需要处理的长度
//     uint16_t tailVfLen = static_cast<uint16_t>(dataLen) % static_cast<uint16_t>(vfLen);
//     uint32_t loopNum0 = dataLen <= vfNum ? vfLen : vfNum;
//     uint32_t loopNum1 = dataLen <= vfNum ? 0 : (vfLen - vfNum);
//     uint32_t tailLoopNum0 = tailVfLen <= vfNum ? tailVfLen : vfNum;
//     uint32_t tailLoopNum1 = tailVfLen <= vfNum ? 0 : (tailVfLen - vfNum);
//     int64_t outDataLenAlign = dataLen;
//     uint16_t FP8_BF16_MAX_EXP = 0;
//     int64_t blockCountLoop = blockCount / 2;
//     if constexpr (IsSame<U, fp8_e4m3fn_t>::value){
//         FP8_BF16_MAX_EXP = FP8_E4M3_MAX_EXP;
//     } else if constexpr (IsSame<U, fp8_e5m2_t>::value){
//         FP8_BF16_MAX_EXP = FP8_E5M2_MAX_EXP;
//     }

//     __VEC_SCOPE__
//     {
//         Reg::RegTensor<T> xRegTensor;
//         Reg::RegTensor<uint16_t> expRegTensor;
//         Reg::RegTensor<uint16_t> expMaxRegTensor;
//         Reg::RegTensor<T> xRegTensor0;
//         Reg::RegTensor<T> xRegTensor1;
//         Reg::RegTensor<bfloat16_t> xBF16RegTensor0;
//         Reg::RegTensor<bfloat16_t> xBF16RegTensor1;
//         Reg::RegTensor<uint16_t> expMaxRegTensor0;
//         Reg::RegTensor<uint16_t> expMaxRegTensor1;
//         Reg::RegTensor<uint16_t> maxEleRegTensor;
//         Reg::RegTensor<uint16_t> fp8MaxExpRegTensor;
//         Reg::RegTensor<uint16_t> fp8NanRegTensor;
//         Reg::RegTensor<uint16_t> mxScaleRegTensor;
//         Reg::RegTensor<uint8_t> mxScale;
//         Reg::RegTensor<uint16_t> reversedShareExpRegTensor;
//         Reg::RegTensor<float> reversedShareExpRegTensorFP32Zero;
//         Reg::RegTensor<float> reversedShareExpRegTensorFP32One;
//         Reg::RegTensor<uint16_t> specialExpRegTensor;
//         Reg::RegTensor<uint16_t> biasRegTensor;
//         Reg::RegTensor<uint16_t> zeroRegTensor;
//         Reg::RegTensor<uint16_t> nanRegTensor;
//         Reg::RegTensor<uint16_t> yRegTensorZero;
//         Reg::RegTensor<uint16_t> yRegTensorOne;
//         Reg::RegTensor<uint8_t> outZero;
//         Reg::RegTensor<uint8_t> outOne;
//         Reg::RegTensor<float> yZero;
//         Reg::RegTensor<float> yOne;
//         Reg::RegTensor<U> yZeroFP8;
//         Reg::RegTensor<U> yOneFP8;
//         Reg::RegTensor<bfloat16_t> valueRegTensor;

//         Reg::UnalignReg u0;
//         Reg::MaskReg infMask;
//         Reg::MaskReg zeroMask;
//         Reg::MaskReg invalidDataMask;
//         Reg::MaskReg specialDataMask;
//         Reg::MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

//         static constexpr Reg::CastTrait castTraitZero = {
//             Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
//             Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
//         static constexpr Reg::CastTrait castTraitOne = {
//             Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
//             Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
//         static constexpr Reg::CastTrait castTrait32to8 = {
//             Reg::RegLayout::ZERO, Reg::SatMode::SAT,
//             Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
//         static constexpr Reg::CastTrait castTraitHalf2Bf16 = {
//             Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
//             Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC}; 

//         Reg::Duplicate(maxEleRegTensor, MAX_EXP_FOR_BF16);
//         Reg::Duplicate(fp8MaxExpRegTensor, FP8_BF16_MAX_EXP);
//         Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
//         Reg::Duplicate(biasRegTensor, BF16_EXP_BIAS);
//         Reg::Duplicate(zeroRegTensor, 0);
//         Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
//         Reg::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
//         Reg::Duplicate(expMaxRegTensor, 0);

//         for (uint16_t i = 0; i < regLoop; i++) {
//             uint32_t pnum = vfLen;
//             Reg::MaskReg p0 = Reg::UpdateMask<uint16_t>(pnum);
//             for (uint16_t j = 0; j <= static_cast<uint16_t>(blockCountLoop); j++) {
//                 Reg::LoadAlign(xRegTensor0, xAddr + j * dataLen + i * vfLen);
//                 Reg::LoadAlign(xRegTensor1, xAddr + (static_cast<uint16_t>(blockCount) - j - 1) * dataLen + i * vfLen);
//                 if constexpr (IsSame<T, half>::value) {
//                     Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16RegTensor0, xRegTensor0, p0);
//                     Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16RegTensor1, xRegTensor1, p0);
//                     Reg::And(expMaxRegTensor0, (Reg::RegTensor<uint16_t>&)xBF16RegTensor0, maxEleRegTensor, p0);
//                     Reg::And(expMaxRegTensor1, (Reg::RegTensor<uint16_t>&)xBF16RegTensor1, maxEleRegTensor, p0);
//                 } else {
//                     Reg::And(expMaxRegTensor0, (Reg::RegTensor<uint16_t>&)xRegTensor0, maxEleRegTensor, p0);
//                     Reg::And(expMaxRegTensor1, (Reg::RegTensor<uint16_t>&)xRegTensor1, maxEleRegTensor, p0);
//                 }   
//                 Reg::Max(expRegTensor, expMaxRegTensor0, expMaxRegTensor1, p0);
//                 Reg::Max(expMaxRegTensor, expRegTensor, expMaxRegTensor, p0);
//             }
//             Reg::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxRegTensor, maxEleRegTensor, p0);
//             Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxRegTensor, zeroRegTensor, p0);
//             Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMaxRegTensor, fp8MaxExpRegTensor, p0);
//             Reg::Select<uint16_t>(expMaxRegTensor, fp8MaxExpRegTensor, expMaxRegTensor, invalidDataMask);
//             Reg::Sub(expMaxRegTensor, expMaxRegTensor, fp8MaxExpRegTensor, p0);
//             Reg::ShiftRights(mxScaleRegTensor, expMaxRegTensor, SHR_NUM_FOR_BF16, p0);
//             Reg::Select<uint16_t>(mxScaleRegTensor, mxScaleRegTensor, fp8NanRegTensor, infMask);
//             Reg::Select<uint16_t>(mxScaleRegTensor, mxScaleRegTensor, zeroRegTensor, zeroMask);
//             Reg::Pack(mxScale, mxScaleRegTensor);
//             Reg::StoreUnAlign(mxScaleAddr, mxScale, u0, vfLen);
//             Reg::StoreUnAlignPost(mxScaleAddr, u0, 0);

//             // 求1/scale
//             Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxRegTensor, biasRegTensor, p0);
//             Reg::Sub(reversedShareExpRegTensor, biasRegTensor, expMaxRegTensor, p0);
//             Reg::Select<uint16_t>(reversedShareExpRegTensor, reversedShareExpRegTensor, nanRegTensor, infMask);
//             Reg::Select<uint16_t>(reversedShareExpRegTensor, reversedShareExpRegTensor, zeroRegTensor, zeroMask);
//             Reg::Select<uint16_t>(reversedShareExpRegTensor, specialExpRegTensor, reversedShareExpRegTensor, specialDataMask);

//             // 求data value
//             if constexpr (IsSame<T, half>::value) {
//                 Reg::Cast<float, bfloat16_t, castTraitZero>(reversedShareExpRegTensorFP32Zero,
//                     (Reg::RegTensor<bfloat16_t>&)reversedShareExpRegTensor, p0);
//                 Reg::Cast<float, bfloat16_t, castTraitOne>(reversedShareExpRegTensorFP32One,
//                     (Reg::RegTensor<bfloat16_t>&)reversedShareExpRegTensor, p0);
//             }
//             for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
//                 Reg::LoadAlign(xRegTensor, xAddr + j * dataLen + i * vfLen);
//                 if constexpr (IsSame<T, half>::value) {
//                     Reg::Cast<float, T, castTraitZero>(yZero, xRegTensor, p0);
//                     Reg::Cast<float, T, castTraitOne>(yOne, xRegTensor, p0);
//                     Reg::Mul(yZero, yZero, reversedShareExpRegTensorFP32Zero, maskAll);
//                     Reg::Mul(yOne, yOne, reversedShareExpRegTensorFP32One, maskAll);
//                 } else {
//                     Reg::Mul(valueRegTensor, xRegTensor,
//                         (Reg::RegTensor<bfloat16_t>&)reversedShareExpRegTensor, p0);
//                     Reg::Cast<float, bfloat16_t, castTraitZero>(yZero, valueRegTensor, maskAll);
//                     Reg::Cast<float, bfloat16_t, castTraitOne>(yOne, valueRegTensor, maskAll);
//                 }
//                 Reg::Interleave(yZero, yOne, yZero, yOne);
//                 Reg::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
//                 Reg::Cast<U, float, castTrait32to8>(yOneFP8, yOne, maskAll);
//                 Reg::Pack(yRegTensorZero, (Reg::RegTensor<uint32_t>&)yZeroFP8);
//                 Reg::Pack(outZero, yRegTensorZero);
//                 Reg::Pack(yRegTensorOne, (Reg::RegTensor<uint32_t>&)yOneFP8);
//                 Reg::Pack(outOne, yRegTensorOne);
//                 auto addr0 = yAddr + (j * outDataLenAlign + i * vfLen);
//                 Reg::StoreUnAlign(addr0, outZero, u0, loopNum0);
//                 Reg::StoreUnAlignPost(addr0, u0, 0);
//                 auto addr1 = yAddr + (j * outDataLenAlign + i * vfLen) + loopNum0;
//                 Reg::StoreUnAlign(addr1, outOne, u0, loopNum1);
//                 Reg::StoreUnAlignPost(addr1, u0, 0);
//             }
//         }

//         if (tailVfLen != 0) {
//             uint32_t tailPnum = tailVfLen;
//             Reg::MaskReg p1 = Reg::UpdateMask<T>(tailPnum);
//             for (uint16_t k = 0; k <= static_cast<uint16_t>(blockCountLoop); k++) {
//                 Reg::LoadAlign(xRegTensor0, xAddr + k * dataLen + regLoop * vfLen);
//                 Reg::LoadAlign(xRegTensor1, xAddr + (static_cast<uint16_t>(blockCount) - k - 1) * dataLen + regLoop * vfLen);
//                 if constexpr (IsSame<T, half>::value) {
//                     Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16RegTensor0, xRegTensor0, p1);
//                     Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16RegTensor1, xRegTensor1, p1);
//                     Reg::And(expMaxRegTensor0, (Reg::RegTensor<uint16_t>&)xBF16RegTensor0, maxEleRegTensor, p1);
//                     Reg::And(expMaxRegTensor1, (Reg::RegTensor<uint16_t>&)xBF16RegTensor1, maxEleRegTensor, p1);
//                 } else {
//                     Reg::And(expMaxRegTensor0, (Reg::RegTensor<uint16_t>&)xRegTensor0, maxEleRegTensor, p1);
//                     Reg::And(expMaxRegTensor1, (Reg::RegTensor<uint16_t>&)xRegTensor1, maxEleRegTensor, p1);
//                 }   
//                 Reg::Max(expRegTensor, expMaxRegTensor0, expMaxRegTensor1, p1);
//                 Reg::Max(expMaxRegTensor, expRegTensor, expMaxRegTensor, p1);
//             }
//             Reg::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxRegTensor, maxEleRegTensor, p1);
//             Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxRegTensor, zeroRegTensor, p1);
//             Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMaxRegTensor, fp8MaxExpRegTensor, p1);
//             Reg::Select<uint16_t>(expMaxRegTensor, fp8MaxExpRegTensor, expMaxRegTensor, invalidDataMask);
//             Reg::Sub(expMaxRegTensor, expMaxRegTensor, fp8MaxExpRegTensor, p1);
//             Reg::ShiftRights(mxScaleRegTensor, expMaxRegTensor, SHR_NUM_FOR_BF16, p1);
//             Reg::Select<uint16_t>(mxScaleRegTensor, mxScaleRegTensor, fp8NanRegTensor, infMask);
//             Reg::Select<uint16_t>(mxScaleRegTensor, mxScaleRegTensor, zeroRegTensor, zeroMask);
//             Reg::Pack(mxScale, mxScaleRegTensor);
//             Reg::StoreUnAlign(mxScaleAddr, mxScale, u0, tailVfLen);
//             Reg::StoreUnAlignPost(mxScaleAddr, u0, 0);

//             // 求1/scale
//             Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxRegTensor, biasRegTensor, p1);
//             Reg::Sub(reversedShareExpRegTensor, biasRegTensor, expMaxRegTensor, p1);
//             Reg::Select<uint16_t>(reversedShareExpRegTensor, specialExpRegTensor,
//                 reversedShareExpRegTensor, specialDataMask);
//             Reg::Select<uint16_t>(reversedShareExpRegTensor, reversedShareExpRegTensor, nanRegTensor,
//                 infMask);
//             Reg::Select<uint16_t>(reversedShareExpRegTensor, reversedShareExpRegTensor, zeroRegTensor,
//                 zeroMask);

//             // 求data value
//             if constexpr (IsSame<T, half>::value) {
//                 Reg::Cast<float, bfloat16_t, castTraitZero>(reversedShareExpRegTensorFP32Zero,
//                     (Reg::RegTensor<bfloat16_t>&)reversedShareExpRegTensor, p1);
//                 Reg::Cast<float, bfloat16_t, castTraitOne>(reversedShareExpRegTensorFP32One,
//                     (Reg::RegTensor<bfloat16_t>&)reversedShareExpRegTensor, p1);
//             }
//             for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
//                 Reg::LoadAlign(xRegTensor, xAddr + regLoop * vfLen + j * dataLen);
//                 if constexpr (IsSame<T, half>::value) {
//                     Reg::Cast<float, T, castTraitZero>(yZero, xRegTensor, p1);
//                     Reg::Cast<float, T, castTraitOne>(yOne, xRegTensor, p1);
//                     Reg::Mul(yZero, yZero, reversedShareExpRegTensorFP32Zero, maskAll);
//                     Reg::Mul(yOne, yOne, reversedShareExpRegTensorFP32One, maskAll);
//                 } else {
//                     Reg::Mul(valueRegTensor, xRegTensor,
//                         (Reg::RegTensor<bfloat16_t>&)reversedShareExpRegTensor, p1);
//                     Reg::Cast<float, bfloat16_t, castTraitZero>(yZero, valueRegTensor, maskAll);
//                     Reg::Cast<float, bfloat16_t, castTraitOne>(yOne, valueRegTensor, maskAll);
//                 }
//                 Reg::Interleave(yZero, yOne, yZero, yOne);
//                 Reg::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
//                 Reg::Cast<U, float, castTrait32to8>(yOneFP8, yOne, maskAll);
//                 Reg::Pack(yRegTensorZero, (Reg::RegTensor<uint32_t>&)yZeroFP8);
//                 Reg::Pack(outZero, yRegTensorZero);
//                 Reg::Pack(yRegTensorOne, (Reg::RegTensor<uint32_t>&)yOneFP8);
//                 Reg::Pack(outOne, yRegTensorOne);
//                 auto addr0 = yAddr + (regLoop * vfLen + j * outDataLenAlign);
//                 Reg::StoreUnAlign(addr0, outZero, u0, tailLoopNum0);
//                 Reg::StoreUnAlignPost(addr0, u0, 0);
//                 auto addr1 = yAddr + (regLoop * vfLen + j * outDataLenAlign) + tailLoopNum0;
//                 Reg::StoreUnAlign(addr1, outOne, u0, tailLoopNum1);
//                 Reg::StoreUnAlignPost(addr1, u0, 0);
//             }
//         }
//     }
// }

// template <typename T, typename U>
// __aicore__ inline void GroupedDynamicMxQuantFP8<T, U>::ComputecuBLAS(int64_t dataLen, int64_t blockCount,
//     __ubuf__ T *xAddr, __ubuf__ uint8_t *mxScaleAddr, __ubuf__ uint8_t *yAddr)
// {
//     constexpr uint32_t vfNum16 = Ops::Base::GetVRegSize() / sizeof(T);
//     constexpr uint32_t vfNum32 = Ops::Base::GetVRegSize() / sizeof(float);
//     uint16_t regLoop = static_cast<uint16_t>(dataLen) / static_cast<uint16_t>(vfNum32);
//     uint16_t tailVfLen = static_cast<uint16_t>(dataLen) % static_cast<uint16_t>(vfNum32);
//     uint32_t singleLoopNum = dataLen <= vfNum32 ? vfNum16 : vfNum32;
//     uint32_t singleTailLoopNum = tailVfLen;
//     int64_t outDataLenAlign = (dataLen + 32 - 1) / 32 * 32;
//     float inv_dtype_max = 0;
//     int64_t blockCountLoop = blockCount / 2;
//     if constexpr (IsSame<U, fp8_e4m3fn_t>::value) {
//         inv_dtype_max = FP8_E4M3_INV_MAX;   // 1.0f / 448.0f
//     } else if constexpr (IsSame<U, fp8_e5m2_t>::value) {
//         inv_dtype_max = FP8_E5M2_INV_MAX;   // 1.0f / 57344.0f
//     }

//     __VEC_SCOPE__
//     {
//         Reg::RegTensor<T> xRegTensor;
//         Reg::RegTensor<T> xRegTensor0;
//         Reg::RegTensor<T> xRegTensor1;
//         Reg::RegTensor<uint16_t> absMaskBF16Reg;
//         Reg::RegTensor<uint16_t> fullZeroReg;
//         Reg::RegTensor<uint32_t> zeroRegTensor32;
//         Reg::RegTensor<uint32_t> manMaskFP32Reg;
//         Reg::RegTensor<uint32_t> fp8NanRegTensor32;
//         Reg::RegTensor<uint32_t> biasRegTensor32;
//         Reg::RegTensor<uint32_t> nanRegTensor32;
//         Reg::RegTensor<uint16_t> expScaleMxYZeroRegTensor;
//         Reg::RegTensor<uint16_t> expMaxRegTensor;
//         Reg::RegTensor<uint16_t> expMaxRegTensor0;
//         Reg::RegTensor<uint16_t> expMaxRegTensor1;
//         Reg::RegTensor<uint16_t> expMaxreShareExpFP16YOneRegTensor;
//         Reg::RegTensor<uint32_t> expMaxAndAddOneFP32RegTensor;
//         Reg::RegTensor<uint32_t> expAndreShareExpFP32RegTensor;
//         Reg::RegTensor<uint32_t> manAndmxScaleFP32RegTensor;
//         Reg::RegTensor<float> yZero;
//         Reg::RegTensor<float> yOne;
//         Reg::RegTensor<float> reversedShareExpRegTensorFP32Zero;
//         Reg::RegTensor<float> reversedShareExpRegTensorFP32One;
//         Reg::RegTensor<bfloat16_t> valueRegTensor;
//         Reg::RegTensor<U> yZeroFP8;
//         Reg::RegTensor<uint8_t> outZeromxScaleFp8;

//         Reg::UnalignReg u1;
//         Reg::MaskReg infMask;
//         Reg::MaskReg zeroMask;
//         Reg::MaskReg p0;
//         Reg::MaskReg p1;
//         Reg::MaskReg p2;
//         Reg::MaskReg p3;
//         Reg::MaskReg preMaskScale = Reg::CreateMask<uint32_t>();
//         Reg::MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

//         static constexpr Reg::CastTrait castTraitZero = {
//             Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
//         static constexpr Reg::CastTrait castTraitOne = {
//             Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
//         static constexpr Reg::CastTrait castTrait32to8 = {
//             Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
//         static constexpr Reg::CastTrait castTraitHalf2Bf16 = {
//             Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
//         static constexpr Reg::CastTrait castTraitHalf2Float = {
//             Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

//         Reg::Duplicate(absMaskBF16Reg, ABS_FOR_UINT16);
//         Reg::Duplicate(zeroRegTensor32, 0);
//         Reg::Duplicate(manMaskFP32Reg, MAN_FOR_FP32);
//         Reg::Duplicate(fp8NanRegTensor32, MAX_EXP_FOR_FP8_IN_FP32);
//         Reg::Duplicate(biasRegTensor32, FP32_EXP_BIAS_CUBLAS);
//         Reg::Duplicate(nanRegTensor32, NAN_CUSTOMIZATION_PACK);
//         Reg::Duplicate(fullZeroReg, 0);

//         uint32_t pnum = vfNum32;
//         p0 = Reg::UpdateMask<T>(pnum);
//         for (uint16_t i = 0; i < regLoop; i++) {
//             Reg::Duplicate(expMaxreShareExpFP16YOneRegTensor, 0);
//             for (uint16_t j = 0; j <= static_cast<uint16_t>(blockCountLoop); j++) {
//                 Reg::LoadAlign(xRegTensor0, xAddr + j * dataLen + i * vfNum32);
//                 Reg::LoadAlign(xRegTensor1, xAddr + (static_cast<uint16_t>(blockCount) - j - 1) * dataLen + i * vfNum32);
//                 Reg::And(expMaxRegTensor0, (Reg::RegTensor<uint16_t>&)xRegTensor0, absMaskBF16Reg, p0);
//                 Reg::And(expMaxRegTensor1, (Reg::RegTensor<uint16_t>&)xRegTensor1, absMaskBF16Reg, p0);
//                 Reg::Max(expMaxRegTensor, expMaxRegTensor0, expMaxRegTensor1, p0);
//                 Reg::Max(expMaxreShareExpFP16YOneRegTensor, expMaxRegTensor, expMaxreShareExpFP16YOneRegTensor, p0);
//             }
//             // 2. BF16→FP32
//             Reg::Interleave(expMaxreShareExpFP16YOneRegTensor, fullZeroReg,
//                 expMaxreShareExpFP16YOneRegTensor, fullZeroReg);
//             Reg::Cast<float, T, castTraitHalf2Float>(
//                 (Reg::RegTensor<float>&)expMaxAndAddOneFP32RegTensor,
//                 (Reg::RegTensor<T>&)expMaxreShareExpFP16YOneRegTensor, preMaskScale);
//             // 3. Inf/Zero校验
//             Reg::CompareScalar<uint32_t, CMPMODE::LT>(
//                 infMask, expMaxAndAddOneFP32RegTensor, MAX_EXP_FOR_FP32, preMaskScale);
//             Reg::Compare<uint32_t, CMPMODE::NE>(
//                 zeroMask, expMaxAndAddOneFP32RegTensor, zeroRegTensor32, preMaskScale);
//             // 4. S_fp32 = Amax / Amax(DType)
//             Reg::Muls((Reg::RegTensor<float>&)expMaxAndAddOneFP32RegTensor,
//                 (Reg::RegTensor<float>&)expMaxAndAddOneFP32RegTensor, inv_dtype_max, preMaskScale);
//             // 5. 提取 Exp 和 Man
//             Reg::ShiftRights(expAndreShareExpFP32RegTensor,
//                 expMaxAndAddOneFP32RegTensor, SHR_NUM_FOR_FP32, preMaskScale);
//             Reg::And(manAndmxScaleFP32RegTensor,
//                 expMaxAndAddOneFP32RegTensor, manMaskFP32Reg, preMaskScale);
//             // 6. 条件向上取整
//             Reg::CompareScalar<uint32_t, CMPMODE::GT>(
//                 p1, expAndreShareExpFP32RegTensor, NUMBER_ZERO, preMaskScale);
//             Reg::CompareScalar<uint32_t, CMPMODE::LT>(
//                 p2, expAndreShareExpFP32RegTensor, NUMBER_TWO_FIVE_FOUR, preMaskScale);
//             Reg::CompareScalar<uint32_t, CMPMODE::GT>(
//                 p3, manAndmxScaleFP32RegTensor, NUMBER_ZERO, preMaskScale);
//             Reg::MaskAnd(p1, p1, p2, preMaskScale);
//             Reg::MaskAnd(p1, p1, p3, preMaskScale);
//             Reg::CompareScalar<uint32_t, CMPMODE::EQ>(
//                 p2, expAndreShareExpFP32RegTensor, NUMBER_ZERO, preMaskScale);
//             Reg::CompareScalar<uint32_t, CMPMODE::GT>(
//                 p3, manAndmxScaleFP32RegTensor, NUMBER_HALF, preMaskScale);
//             Reg::MaskAnd(p2, p2, p3, preMaskScale);
//             Reg::MaskXor(p1, p1, p2, preMaskScale);
//             Reg::Adds(expMaxAndAddOneFP32RegTensor, expAndreShareExpFP32RegTensor, 1, preMaskScale);
//             Reg::Select(manAndmxScaleFP32RegTensor,
//                 expMaxAndAddOneFP32RegTensor, expAndreShareExpFP32RegTensor, p1);
//             // 7. 异常值处理
//             Reg::Select<uint32_t>(manAndmxScaleFP32RegTensor,
//                 manAndmxScaleFP32RegTensor, fp8NanRegTensor32, infMask);
//             Reg::Select<uint32_t>(manAndmxScaleFP32RegTensor,
//                 manAndmxScaleFP32RegTensor, zeroRegTensor32, zeroMask);
//             // 8. 输出 mxscale（E8M0）
//             Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
//                 expScaleMxYZeroRegTensor, manAndmxScaleFP32RegTensor);
//             Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(
//                 outZeromxScaleFp8, expScaleMxYZeroRegTensor);
//             Reg::StoreUnAlign(mxScaleAddr, outZeromxScaleFp8, u1, vfNum32);
//             Reg::StoreUnAlignPost(mxScaleAddr, u1, 0);
//             // 9. 求 1/scale
//             Reg::ShiftLefts(manAndmxScaleFP32RegTensor,
//                 manAndmxScaleFP32RegTensor, SHR_NUM_FOR_BF16, preMaskScale);
//             Reg::Sub(expAndreShareExpFP32RegTensor,
//                 biasRegTensor32, manAndmxScaleFP32RegTensor, preMaskScale);
//             Reg::Select<uint32_t>(expAndreShareExpFP32RegTensor,
//                 expAndreShareExpFP32RegTensor, nanRegTensor32, infMask);
//             Reg::Select<uint32_t>(expAndreShareExpFP32RegTensor,
//                 expAndreShareExpFP32RegTensor, zeroRegTensor32, zeroMask);
//             Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
//                 expMaxreShareExpFP16YOneRegTensor, expAndreShareExpFP32RegTensor);
//             // 10. 量化
//             if constexpr (IsSame<T, half>::value) {
//                 Reg::Cast<float, bfloat16_t, castTraitZero>(reversedShareExpRegTensorFP32Zero,
//                     (Reg::RegTensor<bfloat16_t>&)expMaxreShareExpFP16YOneRegTensor, p0);
//                 Reg::Cast<float, bfloat16_t, castTraitOne>(reversedShareExpRegTensorFP32One,
//                     (Reg::RegTensor<bfloat16_t>&)expMaxreShareExpFP16YOneRegTensor, p0);
//             }
//             for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
//                 Reg::LoadAlign(xRegTensor, xAddr + j * dataLen + i * vfNum32);
//                 if constexpr (IsSame<T, half>::value) {
//                     Reg::Cast<float, T, castTraitZero>(yZero, xRegTensor, p0);
//                     Reg::Cast<float, T, castTraitOne>(yOne, xRegTensor, p0);
//                     Reg::Mul(yZero, yZero, reversedShareExpRegTensorFP32Zero, maskAll);
//                     Reg::Mul(yOne, yOne, reversedShareExpRegTensorFP32One, maskAll);
//                 } else {
//                     Reg::Mul(valueRegTensor, xRegTensor,
//                         (Reg::RegTensor<bfloat16_t>&)expMaxreShareExpFP16YOneRegTensor, p0);
//                     Reg::Cast<float, bfloat16_t, castTraitZero>(yZero, valueRegTensor, maskAll);
//                     Reg::Cast<float, bfloat16_t, castTraitOne>(yOne, valueRegTensor, maskAll);
//                 }
//                 Reg::Interleave(yZero, yOne, yZero, yOne);
//                 Reg::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
//                 Reg::Pack(expScaleMxYZeroRegTensor, (Reg::RegTensor<uint32_t>&)yZeroFP8);
//                 Reg::Pack(outZeromxScaleFp8, expScaleMxYZeroRegTensor);
//                 auto addr = yAddr + (j * outDataLenAlign + i * vfNum32);
//                 Reg::StoreUnAlign(addr, outZeromxScaleFp8, u1, singleLoopNum);
//                 Reg::StoreUnAlignPost(addr, u1, 0);
//             }
//         }

//         if (tailVfLen != 0) {
//             uint32_t tailPnum = tailVfLen;
//             p0 = Reg::UpdateMask<T>(tailPnum);
//             Reg::Duplicate(expMaxreShareExpFP16YOneRegTensor, 0);
//             for (uint16_t k = 0; k <= static_cast<uint16_t>(blockCountLoop); k++) {
//                 Reg::LoadAlign(xRegTensor0, xAddr + k * dataLen + regLoop * vfNum32);
//                 Reg::LoadAlign(xRegTensor1, xAddr + (static_cast<uint16_t>(blockCount) - k - 1) * dataLen + regLoop * vfNum32);
//                 Reg::And(expMaxRegTensor0, (Reg::RegTensor<uint16_t>&)xRegTensor0, absMaskBF16Reg, p0);
//                 Reg::And(expMaxRegTensor1, (Reg::RegTensor<uint16_t>&)xRegTensor1, absMaskBF16Reg, p0);
//                 Reg::Max(expMaxRegTensor, expMaxRegTensor0, expMaxRegTensor1, p0);
//                 Reg::Max(expMaxreShareExpFP16YOneRegTensor, expMaxRegTensor, expMaxreShareExpFP16YOneRegTensor, p0);
//             }
//             // 2. BF16→FP32
//             Reg::Interleave(expMaxreShareExpFP16YOneRegTensor, fullZeroReg,
//                 expMaxreShareExpFP16YOneRegTensor, fullZeroReg);
//             Reg::Cast<float, T, castTraitHalf2Float>(
//                 (Reg::RegTensor<float>&)expMaxAndAddOneFP32RegTensor,
//                 (Reg::RegTensor<T>&)expMaxreShareExpFP16YOneRegTensor, preMaskScale);
//             // 3. Inf/Zero校验
//             Reg::CompareScalar<uint32_t, CMPMODE::LT>(
//                 infMask, expMaxAndAddOneFP32RegTensor, MAX_EXP_FOR_FP32, preMaskScale);
//             Reg::Compare<uint32_t, CMPMODE::NE>(
//                 zeroMask, expMaxAndAddOneFP32RegTensor, zeroRegTensor32, preMaskScale);
//             // 4. S_fp32 = Amax / Amax(DType)
//             Reg::Muls((Reg::RegTensor<float>&)expMaxAndAddOneFP32RegTensor,
//                 (Reg::RegTensor<float>&)expMaxAndAddOneFP32RegTensor, inv_dtype_max, preMaskScale);
//             // 5. 提取 Exp 和 Man
//             Reg::ShiftRights(expAndreShareExpFP32RegTensor,
//                 expMaxAndAddOneFP32RegTensor, SHR_NUM_FOR_FP32, preMaskScale);
//             Reg::And(manAndmxScaleFP32RegTensor,
//                 expMaxAndAddOneFP32RegTensor, manMaskFP32Reg, preMaskScale);
//             // 6. 条件向上取整
//             Reg::CompareScalar<uint32_t, CMPMODE::GT>(
//                 p1, expAndreShareExpFP32RegTensor, NUMBER_ZERO, preMaskScale);
//             Reg::CompareScalar<uint32_t, CMPMODE::LT>(
//                 p2, expAndreShareExpFP32RegTensor, NUMBER_TWO_FIVE_FOUR, preMaskScale);
//             Reg::CompareScalar<uint32_t, CMPMODE::GT>(
//                 p3, manAndmxScaleFP32RegTensor, NUMBER_ZERO, preMaskScale);
//             Reg::MaskAnd(p1, p1, p2, preMaskScale);
//             Reg::MaskAnd(p1, p1, p3, preMaskScale);
//             Reg::CompareScalar<uint32_t, CMPMODE::EQ>(
//                 p2, expAndreShareExpFP32RegTensor, NUMBER_ZERO, preMaskScale);
//             Reg::CompareScalar<uint32_t, CMPMODE::GT>(
//                 p3, manAndmxScaleFP32RegTensor, NUMBER_HALF, preMaskScale);
//             Reg::MaskAnd(p2, p2, p3, preMaskScale);
//             Reg::MaskXor(p1, p1, p2, preMaskScale);
//             Reg::Adds(expMaxAndAddOneFP32RegTensor, expAndreShareExpFP32RegTensor, 1, preMaskScale);
//             Reg::Select(manAndmxScaleFP32RegTensor,
//                 expMaxAndAddOneFP32RegTensor, expAndreShareExpFP32RegTensor, p1);
//             // 7. 异常值处理
//             Reg::Select<uint32_t>(manAndmxScaleFP32RegTensor,
//                 manAndmxScaleFP32RegTensor, fp8NanRegTensor32, infMask);
//             Reg::Select<uint32_t>(manAndmxScaleFP32RegTensor,
//                 manAndmxScaleFP32RegTensor, zeroRegTensor32, zeroMask);
//             // 8. 输出 mxscale（E8M0）
//             Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
//                 expScaleMxYZeroRegTensor, manAndmxScaleFP32RegTensor);
//             Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(
//                 outZeromxScaleFp8, expScaleMxYZeroRegTensor);
//             Reg::StoreUnAlign(mxScaleAddr, outZeromxScaleFp8, u1, tailVfLen);
//             Reg::StoreUnAlignPost(mxScaleAddr, u1, 0);
//             // 9. 求 1/scale
//             Reg::ShiftLefts(manAndmxScaleFP32RegTensor,
//                 manAndmxScaleFP32RegTensor, SHR_NUM_FOR_BF16, preMaskScale);
//             Reg::Sub(expAndreShareExpFP32RegTensor,
//                 biasRegTensor32, manAndmxScaleFP32RegTensor, preMaskScale);
//             Reg::Select<uint32_t>(expAndreShareExpFP32RegTensor,
//                 expAndreShareExpFP32RegTensor, nanRegTensor32, infMask);
//             Reg::Select<uint32_t>(expAndreShareExpFP32RegTensor,
//                 expAndreShareExpFP32RegTensor, zeroRegTensor32, zeroMask);
//             Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
//                 expMaxreShareExpFP16YOneRegTensor, expAndreShareExpFP32RegTensor);
//             // 10. 量化
//             if constexpr (IsSame<T, half>::value) {
//                 Reg::Cast<float, bfloat16_t, castTraitZero>(reversedShareExpRegTensorFP32Zero,
//                     (Reg::RegTensor<bfloat16_t>&)expMaxreShareExpFP16YOneRegTensor, p0);
//                 Reg::Cast<float, bfloat16_t, castTraitOne>(reversedShareExpRegTensorFP32One,
//                     (Reg::RegTensor<bfloat16_t>&)expMaxreShareExpFP16YOneRegTensor, p0);
//             }
//             for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
//                 Reg::LoadAlign(xRegTensor, xAddr + regLoop * vfNum32 + j * dataLen);
//                 if constexpr (IsSame<T, half>::value) {
//                     Reg::Cast<float, T, castTraitZero>(yZero, xRegTensor, p0);
//                     Reg::Cast<float, T, castTraitOne>(yOne, xRegTensor, p0);
//                     Reg::Mul(yZero, yZero, reversedShareExpRegTensorFP32Zero, maskAll);
//                     Reg::Mul(yOne, yOne, reversedShareExpRegTensorFP32One, maskAll);
//                 } else {
//                     Reg::Mul(valueRegTensor, xRegTensor,
//                         (Reg::RegTensor<bfloat16_t>&)expMaxreShareExpFP16YOneRegTensor, p0);
//                     Reg::Cast<float, bfloat16_t, castTraitZero>(yZero, valueRegTensor, maskAll);
//                     Reg::Cast<float, bfloat16_t, castTraitOne>(yOne, valueRegTensor, maskAll);
//                 }
//                 Reg::Interleave(yZero, yOne, yZero, yOne);
//                 Reg::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
//                 Reg::Pack(expScaleMxYZeroRegTensor, (Reg::RegTensor<uint32_t>&)yZeroFP8);
//                 Reg::Pack(outZeromxScaleFp8, expScaleMxYZeroRegTensor);
//                 auto addr = yAddr + (regLoop * vfNum32 + j * outDataLenAlign);
//                 Reg::StoreUnAlign(addr, outZeromxScaleFp8, u1, singleTailLoopNum);
//                 Reg::StoreUnAlignPost(addr, u1, 0);
//             }
//         }
//     }
// }

} // namespace GroupedDynamicMxQuant
#endif // GROUPED_DYNAMIC_MX_QUANT_DEMO_H
