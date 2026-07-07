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


template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
class GroupedDynamicMxQuantFP8 : public GroupedSplitBase::GroupedSplit<GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>> {
public:
    __aicore__ inline GroupedDynamicMxQuantFP8(const GroupedDynamicMxQuantTilingData* tilingData, TPipe* pipe) : tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessOneLoop(const int64_t curBlockRowSize, const int64_t curBlockColSize, const int64_t blockRowIdx, const int64_t blockColIdx, const int64_t groupStart, const int64_t groupIdx);

private:
    __aicore__ inline void InitTilingData();
    __aicore__ inline void Compute(int64_t dataLen, int64_t blockCount);
    __aicore__ inline void CopyIn(int64_t offset, int64_t blockCount, int64_t dataLen);
    __aicore__ inline void CopyOut(int64_t xOffset, int64_t scaleOffset, int64_t blockCount, int64_t dataLen);
    template <const int64_t padMode>
    __aicore__ inline void ComputeAll(int64_t dataLen, uint16_t loop0, uint16_t loop1, __ubuf__ T *xAddr, __ubuf__ uint8_t *mxScaleAddr, __ubuf__ uint8_t *yAddr);
    __aicore__ inline void ComputeOcpScale(int64_t dataLen, uint16_t loop0, __ubuf__ T *xAddr, Reg::RegTensor<uint8_t>& scaleReg, Reg::RegTensor<uint16_t>& reversedScaleReg);
    __aicore__ inline void ComputeCublasScale(int64_t dataLen, uint16_t loop0, __ubuf__ T *xAddr, Reg::RegTensor<uint8_t>& scaleReg, Reg::RegTensor<uint16_t>& reversedScaleReg);
    __aicore__ inline void ComputeData(int64_t dataLen, uint16_t loop0, __ubuf__ T *xAddr, __ubuf__ uint8_t *yAddr, Reg::RegTensor<uint16_t> reversedScaleReg);


private:
    TPipe *pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue_;
    TQue<QuePosition::VECOUT, DB_BUFFER> mxScaleQueue_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_;
    TBuf<TPosition::VECCALC> maxBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<int32_t> groupIndexGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;

    const GroupedDynamicMxQuantTilingData* tilingData_{};

    int64_t coreIdx_ = 0;
    int64_t rowSize_ = 0;
    int64_t colSize_ = 0;
    int64_t blockRowSize_ = 0;
    int64_t blockColSize_ = 0;
    int64_t blockRowTailSize_ = 0;
    int64_t blockRowCount_ = 0;
    int64_t groupNum_ = 0;
    int64_t totalCoreNum_ = 0;
};


template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::Init(GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR mxScale)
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

template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::InitTilingData()
{
    blockRowCount_ = tilingData_->blockRowCount;
    blockRowTailSize_ = tilingData_->blockRowTailSize;
    groupNum_ = tilingData_->groupNum;
    totalCoreNum_ = tilingData_->totalCoreNum;
    rowSize_ = tilingData_->rowSize;
    colSize_ = tilingData_->colSize;
    blockRowSize_ = tilingData_->blockRowSize;
    blockColSize_ = tilingData_->blockColSize;
}

template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::Process()
{
    // 调用grouped算子基本切分方式，传入使用的核数，当前核id，group数量，基本块的高、宽，-1轴方向的基本切分数据
    this->ProcessBase(tilingData_->usedCoreNum, coreIdx_, groupNum_, blockColSize_, blockRowSize_, blockRowTailSize_, blockRowCount_);
}

template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::ProcessOneLoop(const int64_t curBlockRowSize, const int64_t curBlockColSize, const int64_t blockRowIdx, const int64_t blockColIdx, const int64_t groupStart, const int64_t groupIdx)
{
    int64_t xOffset = (groupStart + blockColIdx * blockColSize_) * rowSize_ + blockRowIdx * blockRowSize_;
    int64_t scaleOffset = (groupStart / 64 + groupIdx + blockColIdx) * rowSize_ * NUM_TWO + blockRowIdx * blockRowSize_ * NUM_TWO;

    CopyIn(xOffset, curBlockColSize, curBlockRowSize);
    Compute(curBlockColSize, (curBlockRowSize + 31) / 32 * 32);
    CopyOut(xOffset, scaleOffset, curBlockColSize, curBlockRowSize);
}

template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::CopyIn(int64_t offset, int64_t blockCount, int64_t dataLen)
{
    DataCopyExtParams inCopyParams_ = {
        static_cast<uint16_t>(blockCount),
        static_cast<uint32_t>(dataLen * sizeof(T)),
        static_cast<uint32_t>((rowSize_ - dataLen) * sizeof(T)),
        static_cast<uint32_t>((dataLen + 31) / 32 * sizeof(T) - (dataLen * sizeof(T) + 31) / 32),
        static_cast<uint32_t>(0)
    };
    
    DataCopyPadExtParams<T> padParams_ = {false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
    LocalTensor<T> x = inQueue_.AllocTensor<T>();
    DataCopyPad(x, xGm_[offset], inCopyParams_, padParams_);
    inQueue_.EnQue(x);
}

template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::CopyOut(int64_t xOffset, int64_t scaleOffset,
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

template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::Compute(int64_t blockCount, int64_t dataLen)
{
    LocalTensor<T> x = this->inQueue_.template DeQue<T>();
    LocalTensor<uint8_t> mxScale = this->mxScaleQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> y = this->outQueue_.template AllocTensor<uint8_t>();

    auto xAddr = (__ubuf__ T *)x.GetPhyAddr();
    auto mxScaleAddr = (__ubuf__ uint8_t *)mxScale.GetPhyAddr();
    auto yAddr = (__ubuf__ uint8_t *)y.GetPhyAddr();

    uint16_t loop0 = 0;
    uint16_t loop1 = 0;

    if(blockCount <= 32) {
        loop0 = static_cast<uint16_t>(blockCount);
        loop1 = 0;
        ComputeAll<0>(dataLen, loop0, loop1, xAddr, mxScaleAddr, yAddr);
    } else {
        loop0 = static_cast<uint16_t>(BLOCK_SIZE);
        loop1 = static_cast<uint16_t>(blockCount - BLOCK_SIZE);
        ComputeAll<1>(dataLen, loop0, loop1, xAddr, mxScaleAddr, yAddr);
    }

    this->mxScaleQueue_.template EnQue(mxScale);
    this->outQueue_.template EnQue(y);
    this->inQueue_.template FreeTensor(x);
}

template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
template <const int64_t padMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::ComputeAll(int64_t dataLen, uint16_t loop0, uint16_t loop1, __ubuf__ T *xAddr, __ubuf__ uint8_t *mxScaleAddr, __ubuf__ uint8_t *yAddr)
{
    int64_t offset = dataLen * BLOCK_SIZE;
     __VEC_SCOPE__
    {
        Reg::RegTensor<uint8_t> scaleReg0;
        Reg::RegTensor<uint16_t> reversedScaleReg0;
        Reg::RegTensor<uint8_t> scaleReg1;
        Reg::RegTensor<uint16_t> reversedScaleReg1;

        Reg::MaskReg maskAll = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();

        if constexpr (scaleAlg == 0) {
            ComputeOcpScale(dataLen, loop0, xAddr, scaleReg0, reversedScaleReg0);
        } else {
            ComputeCublasScale(dataLen, loop0, xAddr, scaleReg0, reversedScaleReg0);
        }
        ComputeData(dataLen, loop0, xAddr, yAddr, reversedScaleReg0);
        if constexpr (padMode == 0) {
            Reg::Duplicate(scaleReg1, 0);
        } else {
            if constexpr (scaleAlg == 0) {
                ComputeOcpScale(dataLen, loop1, xAddr + offset, scaleReg1, reversedScaleReg1);
            } else {
                ComputeCublasScale(dataLen, loop1, xAddr + offset, scaleReg1, reversedScaleReg1);
            }
            ComputeData(dataLen, loop1, xAddr + offset, yAddr + offset, reversedScaleReg1);
        }
        Reg::StoreAlign<uint8_t, Reg::StoreDist::DIST_INTLV_B8>(mxScaleAddr, scaleReg0, scaleReg1, maskAll);
    }
}
template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::ComputeOcpScale(int64_t dataLen, uint16_t loop, __ubuf__ T *xAddr, Reg::RegTensor<uint8_t>& scaleReg, Reg::RegTensor<uint16_t>& reversedScaleReg)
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
    Reg::Select<uint16_t>(mxScaleReg, zeroReg, mxScaleReg, invalidDataMask);
    Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(scaleReg, mxScaleReg);
    Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxReg, biasReg, maskAll);
    Reg::Sub(reversedScaleReg, biasReg, expMaxReg, maskAll);
    Reg::Select<uint16_t>(reversedScaleReg, reversedScaleReg, nanReg, infMask);
    Reg::Select<uint16_t>(reversedScaleReg, zeroReg, reversedScaleReg, invalidDataMask);
    Reg::Select<uint16_t>(reversedScaleReg, specialExpReg, reversedScaleReg, specialDataMask);
}

template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::ComputeCublasScale(int64_t dataLen, uint16_t loop, __ubuf__ T *xAddr, Reg::RegTensor<uint8_t>& scaleReg, Reg::RegTensor<uint16_t>& reversedScaleReg)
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
    Reg::RegTensor<uint16_t> expMaxReg16;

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
    Reg::Select(expMax0Reg, manMax0Reg, expMax0Reg, p0);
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
    Reg::Select(expMax1Reg, manMax1Reg, expMax1Reg, p0);
    Reg::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(expMax1Reg16, expMax1Reg);

    Reg::Interleave(expMax0Reg16, expMax1Reg16, expMax0Reg16, expMax1Reg16);
    Reg::ShiftLefts(expMaxReg16, expMax0Reg16, SHR_NUM_FOR_BF16, maskAll);
    Reg::Pack<uint8_t, uint16_t, AscendC::MicroAPI::HighLowPart::LOWEST>(scaleReg, expMax0Reg16);

    AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(p0, expMaxReg16, infReg, maskAll);
    AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(p1, expMaxReg16, biasReg, maskAll);
    AscendC::MicroAPI::Sub(reversedScaleReg, biasReg, expMaxReg16, maskAll);
    AscendC::MicroAPI::Select<uint16_t>(reversedScaleReg, reversedScaleReg, nanReg, p0);
    AscendC::MicroAPI::Select<uint16_t>(reversedScaleReg, specialExpReg, reversedScaleReg, p1);
}

template <typename T, typename U, const int64_t scaleAlg, const int64_t dstTypeMax, RoundMode roundMode>
__aicore__ inline void GroupedDynamicMxQuantFP8<T, U, scaleAlg, dstTypeMax, roundMode>::ComputeData(int64_t dataLen, uint16_t loop, __ubuf__ T *xAddr, __ubuf__ uint8_t *yAddr, Reg::RegTensor<uint16_t> reversedScaleReg)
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
        Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(y0Reg, (Reg::RegTensor<uint16_t>&)y0Reg);

        Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(yAddr, y0Reg, dataLen, maskAll);
    }
}

} // namespace GroupedDynamicMxQuant
#endif // GROUPED_DYNAMIC_MX_QUANT_DEMO_H
