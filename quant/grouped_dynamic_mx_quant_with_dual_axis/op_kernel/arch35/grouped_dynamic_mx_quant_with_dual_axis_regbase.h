/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GROUPED_DYNAMIC_MX_QUANT_WITH_DUAL_AXIS_REGBASE_H
#define GROUPED_DYNAMIC_MX_QUANT_WITH_DUAL_AXIS_REGBASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "grouped_dynamic_mx_quant_with_dual_axis_tiling_key.h"
#include "grouped_dynamic_mx_quant_with_dual_axis_tilingdata.h"

namespace GroupedDynamicMxQuantWithDualAxis {
using namespace AscendC;

template <typename T>
using RegTensor = AscendC::MicroAPI::RegTensor<T>;
using MaskReg = AscendC::MicroAPI::MaskReg;

constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t DOUBLE_MX_BLOCK_SIZE = 64;
constexpr uint16_t MX_BLOCK_SIZE_U16 = 32;
constexpr uint16_t DIGIT_TWO = 2;
constexpr uint16_t SCALE2_ROW_SLOT_COUNT = 2;
constexpr int32_t INPUT_QUEUE_DEPTH = 2;
constexpr int32_t OUTPUT_QUEUE_DEPTH = 2;
constexpr int32_t SCALE2_OUTPUT_QUEUE_DEPTH = 1;
constexpr int64_t DTYPE_FLOAT8_E5M2 = 35;
constexpr int64_t DTYPE_FLOAT8_E4M3FN = 36;
constexpr uint16_t REG_VF_LEN_FP32 = 64;
constexpr uint16_t REG_VF_LEN_B8 = 256;
constexpr uint16_t REG_VF_LEN_B16 = 128;
constexpr uint16_t REG_VF_LEN_B16_DOUBLE = 256;
constexpr uint16_t ELEMENT_AFTER_REDUCE = 8;
constexpr int64_t UB_BLOCK_SIZE = 32;
constexpr uint16_t ABS_FOR_UINT16 = 0x7fff;
constexpr uint32_t MAN_FOR_FP32 = 0x007fffff;
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x00007f00;
constexpr uint32_t NAN_CUSTOMIZATION_PACK = 0x00007f81;
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr uint32_t NUMBER_ZERO = 0x00000000;
constexpr uint32_t NUMBER_TWO_FIVE_FOUR = 0x000000fe;
constexpr uint32_t NUMBER_HALF = 0x00400000;
constexpr uint16_t BF16_ONE = 0x3f80;
constexpr float FP8_E4M3_INV_MAX = 0.002232142857f;
constexpr float FP8_E5M2_INV_MAX = 0.000017438616f;

constexpr MicroAPI::CastTrait CAST_TO_FP32_ZERO = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr MicroAPI::CastTrait CAST_TO_FP32_ONE = {MicroAPI::RegLayout::ONE, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr MicroAPI::CastTrait CAST_ABS_TO_FP32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <AscendC::RoundMode castRoundMode>
constexpr MicroAPI::CastTrait CAST_FP32_TO_Y_ZERO = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, castRoundMode};
template <AscendC::RoundMode castRoundMode>
constexpr MicroAPI::CastTrait CAST_FP32_TO_Y_ONE = {MicroAPI::RegLayout::ONE, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, castRoundMode};
template <AscendC::RoundMode castRoundMode>
constexpr MicroAPI::CastTrait CAST_FP32_TO_Y_TWO = {MicroAPI::RegLayout::TWO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, castRoundMode};
template <AscendC::RoundMode castRoundMode>
constexpr MicroAPI::CastTrait CAST_FP32_TO_Y_THREE = {MicroAPI::RegLayout::THREE, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, castRoundMode};

static __aicore__ inline int64_t CeilDivInt64(int64_t value, int64_t factor)
{
    return (value + factor - 1) / factor;
}

static __aicore__ inline int64_t MinInt64(int64_t lhs, int64_t rhs)
{
    return (lhs < rhs) ? lhs : rhs;
}

static __aicore__ inline int64_t AlignB16CountToUbBlock(int64_t count)
{
    return CeilDivInt64(count * static_cast<int64_t>(sizeof(uint16_t)), UB_BLOCK_SIZE) *
        (UB_BLOCK_SIZE / static_cast<int64_t>(sizeof(uint16_t)));
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
class GroupedDynamicMxQuantWithDualAxisBase {
public:
    __aicore__ inline GroupedDynamicMxQuantWithDualAxisBase(
        const GroupedDynamicMxQuantWithDualAxisTilingData* tilingData, TPipe* pipe);

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2,
        GM_ADDR mxScale2);

    __aicore__ inline void Process();

private:
    __aicore__ inline void InitParams();

    __aicore__ inline void ProcessGroups();

    __aicore__ inline void ProcessBlock(int64_t groupId, int64_t groupStart, int64_t rowBlockIdx,
        int64_t colBlockIdx, int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd);

    __aicore__ inline void CopyIn(int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd);

    __aicore__ inline void ComputeDualAxisScaleMaxExpAndY1(
        int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd, LocalTensor<XType>& xLocal);

    __aicore__ inline void ComputeY2FromMax(
        int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd, LocalTensor<XType>& xLocal);

    __aicore__ inline float GetInvDstMaxValue();

    __aicore__ __attribute__((noinline)) void ComputeDualAxisScaleMaxExpAndY1ByReg(
        int64_t calcRow, int64_t calcCol, __ubuf__ XType* xAddr, __ubuf__ uint16_t* scale1MaxExpAddr,
        __ubuf__ uint16_t* scale2MaxExpAddr, __ubuf__ uint8_t* scale1Addr, __ubuf__ uint16_t* reciprocalAddr,
        __ubuf__ uint8_t* y1Addr);

    __aicore__ __attribute__((noinline)) void ComputeY2ScaleAndReciprocalByReg(
        uint16_t calcCol, float invDtypeMax, __ubuf__ uint16_t* scale2MaxExpAddr,
        __ubuf__ uint8_t* packedScale2Addr);

    __aicore__ inline void ComputeY2ScaleAndReciprocalForSlotByReg(
        __ubuf__ uint16_t* maxReadAddr, __ubuf__ uint16_t* reciprocalWriteAddr, float invDtypeMax,
        RegTensor<uint8_t>& outRegTensor, RegTensor<uint32_t>& zeroRegTensor32,
        RegTensor<uint32_t>& manMaskFP32RegTensor, RegTensor<uint32_t>& fp8NanRegTensor32,
        RegTensor<uint32_t>& biasRegTensor32, RegTensor<uint32_t>& nanRegTensor32,
        MaskReg& dataMask, MaskReg& scaleMask, MaskReg& reciprocalMask);

    __aicore__ __attribute__((noinline)) void ComputeY2DataByReg(
        uint16_t calcRow, uint16_t calcCol, __ubuf__ XType* xAddr, __ubuf__ uint16_t* reciprocalAddr,
        __ubuf__ uint8_t* y2Addr);

    __aicore__ __attribute__((noinline)) void ComputeY2DataFullBlockByReg(
        __ubuf__ XType* xAddr, __ubuf__ uint16_t* reciprocalAddr, __ubuf__ uint8_t* y2Addr);

    __aicore__ __attribute__((noinline)) void ComputeY2DataTailBlockByReg(
        uint16_t calcRow, uint16_t calcCol, __ubuf__ XType* xAddr, __ubuf__ uint16_t* reciprocalAddr,
        __ubuf__ uint8_t* y2Addr);

    __aicore__ inline void CopyOutScale2(
        int64_t groupId, int64_t groupStart, int64_t rowBlockIdx, int64_t colStart, int64_t calcCol);

    __aicore__ inline void CopyOutY1(int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd);

    __aicore__ inline void CopyOutY2(int64_t rowBlockIdx, int64_t colBlockIdx, int64_t rowStart, int64_t rowEnd,
        int64_t colStart, int64_t colEnd);

    __aicore__ inline void CopyOutScale1(int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd);

    const GroupedDynamicMxQuantWithDualAxisTilingData* tilingData_{nullptr};
    TPipe* pipe_{nullptr};

    GlobalTensor<XType> xGm_;
    GlobalTensor<int64_t> groupIndexGm_;
    GlobalTensor<uint8_t> y1Gm_;
    GlobalTensor<uint8_t> mxScale1Gm_;
    GlobalTensor<uint8_t> y2Gm_;
    GlobalTensor<uint8_t> mxScale2Gm_;
    TQue<QuePosition::VECIN, INPUT_QUEUE_DEPTH> inQueue_;
    TQue<QuePosition::VECOUT, OUTPUT_QUEUE_DEPTH> y1OutQueue_;
    TQue<QuePosition::VECOUT, OUTPUT_QUEUE_DEPTH> y2OutQueue_;
    TQue<QuePosition::VECOUT, OUTPUT_QUEUE_DEPTH> mxScale1OutQueue_;
    TQue<QuePosition::VECOUT, SCALE2_OUTPUT_QUEUE_DEPTH> mxScale2OutQueue_;
    TBuf<TPosition::VECCALC> mxScale1MaxExpBuf_;
    TBuf<TPosition::VECCALC> mxScale1ReciprocalBuf_;
    TBuf<TPosition::VECCALC> mxScale2MaxExpBuf_;

    int64_t blockIdx_{0};
    int64_t totalCoreNum_{1};
    int64_t usedCoreNum_{1};
    int64_t m_{0};
    int64_t n_{0};
    int64_t groupNum_{0};
    int64_t rowBlockSize_{0};
    int64_t colBlockSize_{0};
    int64_t colBlocks_{0};
    int64_t scale1ColPairs_{0};
    int64_t dstDtype_{DTYPE_FLOAT8_E4M3FN};
};

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::GroupedDynamicMxQuantWithDualAxisBase(
    const GroupedDynamicMxQuantWithDualAxisTilingData* tilingData, TPipe* pipe)
    : tilingData_(tilingData), pipe_(pipe)
{}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::Init(GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2,
    GM_ADDR mxScale2)
{
    InitParams();

    int64_t scale2UbColSize = (colBlockSize_ < REG_VF_LEN_B16_DOUBLE) ? REG_VF_LEN_B16_DOUBLE : colBlockSize_;
    pipe_->InitBuffer(inQueue_, INPUT_QUEUE_DEPTH, rowBlockSize_ * colBlockSize_ * sizeof(XType));
    pipe_->InitBuffer(y1OutQueue_, OUTPUT_QUEUE_DEPTH, rowBlockSize_ * colBlockSize_ * sizeof(uint8_t));
    pipe_->InitBuffer(y2OutQueue_, OUTPUT_QUEUE_DEPTH, rowBlockSize_ * colBlockSize_ * sizeof(uint8_t));
    pipe_->InitBuffer(
        mxScale1OutQueue_, OUTPUT_QUEUE_DEPTH, rowBlockSize_ * (colBlockSize_ / MX_BLOCK_SIZE) * sizeof(uint8_t));
    pipe_->InitBuffer(
        mxScale2OutQueue_, SCALE2_OUTPUT_QUEUE_DEPTH, SCALE2_ROW_SLOT_COUNT * scale2UbColSize * sizeof(uint8_t));
    pipe_->InitBuffer(mxScale1MaxExpBuf_, rowBlockSize_ * (colBlockSize_ / MX_BLOCK_SIZE) * sizeof(uint16_t));
    pipe_->InitBuffer(mxScale1ReciprocalBuf_,
        rowBlockSize_ * AlignB16CountToUbBlock(colBlockSize_ / MX_BLOCK_SIZE) * sizeof(uint16_t));
    pipe_->InitBuffer(mxScale2MaxExpBuf_, SCALE2_ROW_SLOT_COUNT * scale2UbColSize * sizeof(uint16_t));

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ XType*>(x));
    groupIndexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupIndex));
    y1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y1));
    mxScale1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mxScale1));
    y2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y2));
    mxScale2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mxScale2));

    xGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    groupIndexGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::Process()
{
    ProcessGroups();
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::InitParams()
{
    blockIdx_ = AscendC::GetBlockIdx();
    totalCoreNum_ = tilingData_->totalCoreNum;
    usedCoreNum_ = tilingData_->usedCoreNum;
    m_ = tilingData_->m;
    n_ = tilingData_->n;
    groupNum_ = tilingData_->groupNum;
    rowBlockSize_ = tilingData_->rowBlockSize;
    colBlockSize_ = tilingData_->colBlockSize;
    colBlocks_ = tilingData_->colBlocks;
    scale1ColPairs_ = tilingData_->scale1ColPairs;
    dstDtype_ = tilingData_->dstDtype;
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ProcessGroups()
{
    if (usedCoreNum_ <= 0 || blockIdx_ >= usedCoreNum_) {
        return;
    }

    int64_t globalBlockBase = 0;
    for (int64_t groupId = 0; groupId < groupNum_; ++groupId) {
        int64_t groupStart = (groupId > 0) ? groupIndexGm_.GetValue(groupId - 1) : 0;
        int64_t groupEnd = groupIndexGm_.GetValue(groupId);
        int64_t groupRows = groupEnd - groupStart;
        if (groupRows <= 0) {
            continue;
        }

        int64_t rowBlocks = CeilDivInt64(groupRows, rowBlockSize_);
        int64_t blockCount = rowBlocks * colBlocks_;
        int64_t firstBlockOffset =
            (blockIdx_ - (globalBlockBase % usedCoreNum_) + usedCoreNum_) % usedCoreNum_;
        for (int64_t blockOffset = firstBlockOffset; blockOffset < blockCount; blockOffset += usedCoreNum_) {
            int64_t rowBlockIdx = blockOffset / colBlocks_;
            int64_t colBlockIdx = blockOffset % colBlocks_;
            int64_t rowStart = groupStart + rowBlockIdx * rowBlockSize_;
            int64_t rowEnd = MinInt64(rowStart + rowBlockSize_, groupEnd);
            int64_t colStart = colBlockIdx * colBlockSize_;
            int64_t colEnd = MinInt64(colStart + colBlockSize_, n_);

            ProcessBlock(groupId, groupStart, rowBlockIdx, colBlockIdx, rowStart, rowEnd, colStart, colEnd);
        }
        globalBlockBase += blockCount;
    }
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ProcessBlock(int64_t groupId, int64_t groupStart, int64_t rowBlockIdx,
    int64_t colBlockIdx, int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd)
{
    CopyIn(rowStart, rowEnd, colStart, colEnd);
    LocalTensor<XType> xLocal = inQueue_.template DeQue<XType>();
    int64_t regRowEnd = rowStart + rowBlockSize_;
    ComputeDualAxisScaleMaxExpAndY1(rowStart, regRowEnd, colStart, colEnd, xLocal);
    ComputeY2FromMax(rowStart, regRowEnd, colStart, colEnd, xLocal);
    inQueue_.FreeTensor(xLocal);
    CopyOutY1(rowStart, rowEnd, colStart, colEnd);
    CopyOutY2(rowBlockIdx, colBlockIdx, rowStart, rowEnd, colStart, colEnd);
    CopyOutScale1(rowStart, rowEnd, colStart, colEnd);
    CopyOutScale2(groupId, groupStart, rowBlockIdx, colStart, colEnd - colStart);
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::CopyIn(int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd)
{
    int64_t calcRow = rowEnd - rowStart;
    int64_t calcCol = colEnd - colStart;
    LocalTensor<XType> xLocal = inQueue_.template AllocTensor<XType>();
    if (calcRow < rowBlockSize_) {
        int64_t paddingStart = calcRow * calcCol;
        int64_t paddedElementCount = (rowBlockSize_ - calcRow) * calcCol;
        Duplicate<XType>(xLocal[paddingStart], 0, static_cast<int32_t>(paddedElementCount));
    }

    DataCopyExtParams copyParams = {0, 0, 0, 0, 0};
    DataCopyPadExtParams<XType> padParams = {false, 0, 0, 0};
    copyParams.blockCount = static_cast<uint16_t>(calcRow);
    copyParams.blockLen = static_cast<uint32_t>(calcCol * static_cast<int64_t>(sizeof(XType)));
    copyParams.srcStride = static_cast<uint32_t>((n_ - calcCol) * static_cast<int64_t>(sizeof(XType)));

    int64_t gmOffset = rowStart * n_ + colStart;
    DataCopyPad(xLocal, xGm_[gmOffset], copyParams, padParams);
    inQueue_.template EnQue(xLocal);
}


template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ComputeDualAxisScaleMaxExpAndY1(
    int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd, LocalTensor<XType>& xLocal)
{
    int64_t calcRow = rowEnd - rowStart;
    int64_t calcCol = colEnd - colStart;
    LocalTensor<uint8_t> y1Local = y1OutQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> scale1Local = mxScale1OutQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint16_t> maxExpLocal = mxScale1MaxExpBuf_.template Get<uint16_t>();
    LocalTensor<uint16_t> scale2MaxExpLocal = mxScale2MaxExpBuf_.template Get<uint16_t>();
    LocalTensor<uint16_t> reciprocalLocal = mxScale1ReciprocalBuf_.template Get<uint16_t>();

    auto xAddr = reinterpret_cast<__ubuf__ XType*>(xLocal.GetPhyAddr());
    auto scale1MaxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
    auto scale2MaxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(scale2MaxExpLocal.GetPhyAddr());
    auto scale1Addr = reinterpret_cast<__ubuf__ uint8_t*>(scale1Local.GetPhyAddr());
    auto reciprocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(reciprocalLocal.GetPhyAddr());
    auto y1Addr = reinterpret_cast<__ubuf__ uint8_t*>(y1Local.GetPhyAddr());
    ComputeDualAxisScaleMaxExpAndY1ByReg(
        calcRow, calcCol, xAddr, scale1MaxExpAddr, scale2MaxExpAddr, scale1Addr, reciprocalAddr, y1Addr);

    mxScale1OutQueue_.template EnQue(scale1Local);
    y1OutQueue_.template EnQue(y1Local);
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ComputeY2FromMax(
    int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd, LocalTensor<XType>& xLocal)
{
    int64_t calcRow = rowEnd - rowStart;
    int64_t calcCol = colEnd - colStart;
    LocalTensor<uint8_t> y2Local = y2OutQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> scale2Local = mxScale2OutQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint16_t> scale2MaxExpLocal = mxScale2MaxExpBuf_.template Get<uint16_t>();

    auto xAddr = reinterpret_cast<__ubuf__ XType*>(xLocal.GetPhyAddr());
    auto scale2Addr = reinterpret_cast<__ubuf__ uint8_t*>(scale2Local.GetPhyAddr());
    auto scale2MaxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(scale2MaxExpLocal.GetPhyAddr());
    auto y2Addr = reinterpret_cast<__ubuf__ uint8_t*>(y2Local.GetPhyAddr());
    float invDtypeMax = GetInvDstMaxValue();
    uint16_t calcRows = static_cast<uint16_t>(calcRow);
    uint16_t calcCols = static_cast<uint16_t>(calcCol);
    ComputeY2ScaleAndReciprocalByReg(calcCols, invDtypeMax, scale2MaxExpAddr, scale2Addr);
    auto scale2ReciprocalAddr = scale2MaxExpAddr;
    ComputeY2DataByReg(calcRows, calcCols, xAddr, scale2ReciprocalAddr, y2Addr);

    mxScale2OutQueue_.template EnQue(scale2Local);
    y2OutQueue_.template EnQue(y2Local);
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline float GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::GetInvDstMaxValue()
{
    return (dstDtype_ == DTYPE_FLOAT8_E5M2) ? FP8_E5M2_INV_MAX : FP8_E4M3_INV_MAX;
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ __attribute__((noinline)) void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ComputeDualAxisScaleMaxExpAndY1ByReg(
    int64_t calcRow, int64_t calcCol, __ubuf__ XType* xAddr, __ubuf__ uint16_t* scale1MaxExpAddr,
    __ubuf__ uint16_t* scale2MaxExpAddr, __ubuf__ uint8_t* scale1Addr, __ubuf__ uint16_t* reciprocalAddr,
    __ubuf__ uint8_t* y1Addr)
{
    float invDtypeMax = GetInvDstMaxValue();
    uint16_t regRow = static_cast<uint16_t>(calcRow);
    uint16_t regCol = static_cast<uint16_t>(calcCol);
    uint16_t scaleCount = static_cast<uint16_t>(regCol / MX_BLOCK_SIZE);
    uint16_t totalMxBlockCount = static_cast<uint16_t>(regRow * scaleCount);
    uint16_t scaleLoopNum = static_cast<uint16_t>(CeilDivInt64(totalMxBlockCount, REG_VF_LEN_FP32));
    __VEC_SCOPE__
    {
        {
            RegTensor<XType> x0;
            RegTensor<XType> x1;
            RegTensor<uint16_t> x0Abs;
            RegTensor<uint16_t> x1Abs;
            RegTensor<uint16_t> y1MaxExp;
            RegTensor<uint16_t> scale2Slot0Part0;
            RegTensor<uint16_t> scale2Slot0Part1;
            RegTensor<uint16_t> scale2Slot1Part0;
            RegTensor<uint16_t> scale2Slot1Part1;
            RegTensor<uint16_t> absMaskRegTensor;
            MicroAPI::UnalignReg maxExpUreg;
            MaskReg mask = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
            __ubuf__ XType* xMaxCursor = xAddr;
            __ubuf__ uint16_t* scale1MaxCursor = scale1MaxExpAddr;

            MicroAPI::Duplicate(absMaskRegTensor, ABS_FOR_UINT16);
            MicroAPI::Duplicate(scale2Slot0Part0, 0);
            MicroAPI::Duplicate(scale2Slot0Part1, 0);
            MicroAPI::Duplicate(scale2Slot1Part0, 0);
            MicroAPI::Duplicate(scale2Slot1Part1, 0);

            for (uint16_t row = 0; row < MX_BLOCK_SIZE_U16; ++row) {
                MicroAPI::DataCopy<XType, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    MicroAPI::LoadDist::DIST_DINTLV_B16>(x0, x1, xMaxCursor, regCol);
                MicroAPI::And(x0Abs, (RegTensor<uint16_t>&)x0, absMaskRegTensor, mask);
                MicroAPI::And(x1Abs, (RegTensor<uint16_t>&)x1, absMaskRegTensor, mask);
                MicroAPI::Max(y1MaxExp, x0Abs, x1Abs, mask);
                MicroAPI::ReduceMaxWithDataBlock(y1MaxExp, y1MaxExp, mask);
                MicroAPI::StoreUnAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    scale1MaxCursor, y1MaxExp, maxExpUreg, scaleCount);
                MicroAPI::Max(scale2Slot0Part0, scale2Slot0Part0, x0Abs, mask);
                MicroAPI::Max(scale2Slot0Part1, scale2Slot0Part1, x1Abs, mask);
            }
            for (uint16_t row = MX_BLOCK_SIZE_U16; row < regRow; ++row) {
                MicroAPI::DataCopy<XType, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    MicroAPI::LoadDist::DIST_DINTLV_B16>(x0, x1, xMaxCursor, regCol);
                MicroAPI::And(x0Abs, (RegTensor<uint16_t>&)x0, absMaskRegTensor, mask);
                MicroAPI::And(x1Abs, (RegTensor<uint16_t>&)x1, absMaskRegTensor, mask);
                MicroAPI::Max(y1MaxExp, x0Abs, x1Abs, mask);
                MicroAPI::ReduceMaxWithDataBlock(y1MaxExp, y1MaxExp, mask);
                MicroAPI::StoreUnAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    scale1MaxCursor, y1MaxExp, maxExpUreg, scaleCount);
                MicroAPI::Max(scale2Slot1Part0, scale2Slot1Part0, x0Abs, mask);
                MicroAPI::Max(scale2Slot1Part1, scale2Slot1Part1, x1Abs, mask);
            }
            MicroAPI::StoreUnAlignPost(scale1MaxCursor, maxExpUreg, 0);
            MicroAPI::DataCopy<uint16_t, MicroAPI::StoreDist::DIST_INTLV_B16>(
                scale2MaxExpAddr, scale2Slot0Part0, scale2Slot0Part1, mask);
            MicroAPI::DataCopy<uint16_t, MicroAPI::StoreDist::DIST_INTLV_B16>(
                scale2MaxExpAddr + regCol, scale2Slot1Part0, scale2Slot1Part1, mask);
        }

        {
            RegTensor<uint16_t> max16;
            RegTensor<uint32_t> zeroRegTensor32;
            RegTensor<uint32_t> manMaskFP32RegTensor;
            RegTensor<uint32_t> fp8NanRegTensor32;
            RegTensor<uint32_t> biasRegTensor32;
            RegTensor<uint32_t> nanRegTensor32;
            RegTensor<uint16_t> scalePackedU16RegTensor;
            RegTensor<uint16_t> reciprocalRegTensor;
            RegTensor<uint32_t> scaleFp32RegTensor;
            RegTensor<uint32_t> expRegTensor;
            RegTensor<uint32_t> manRegTensor;
            RegTensor<uint8_t> outRegTensor;
            MaskReg infMask;
            MaskReg zeroMask;
            MaskReg p1;
            MaskReg p2;
            MaskReg p3;
            uint32_t dataMaskLen = REG_VF_LEN_FP32;
            uint32_t outMaskLen = REG_VF_LEN_FP32;
            uint32_t reciprocalMaskLen = REG_VF_LEN_FP32;
            MaskReg dataMask = MicroAPI::UpdateMask<float>(dataMaskLen);
            MaskReg outMask = MicroAPI::UpdateMask<uint8_t>(outMaskLen);
            MaskReg reciprocalMask = MicroAPI::UpdateMask<uint16_t>(reciprocalMaskLen);
            __ubuf__ uint16_t* scale1MaxReadCursor = scale1MaxExpAddr;
            MicroAPI::Duplicate(zeroRegTensor32, NUMBER_ZERO);
            MicroAPI::Duplicate(manMaskFP32RegTensor, MAN_FOR_FP32);
            MicroAPI::Duplicate(fp8NanRegTensor32, MAX_EXP_FOR_FP8_IN_FP32);
            MicroAPI::Duplicate(biasRegTensor32, FP32_EXP_BIAS_CUBLAS);
            MicroAPI::Duplicate(nanRegTensor32, NAN_CUSTOMIZATION_PACK);

            for (uint16_t i = 0; i < scaleLoopNum; ++i) {
                MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    MicroAPI::LoadDist::DIST_UNPACK_B16>(max16, scale1MaxReadCursor, REG_VF_LEN_FP32);
                MicroAPI::Cast<float, XType, CAST_ABS_TO_FP32>(
                    (RegTensor<float>&)scaleFp32RegTensor, (RegTensor<XType>&)max16, dataMask);
                MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(
                    infMask, scaleFp32RegTensor, MAX_EXP_FOR_FP32, dataMask);
                MicroAPI::Compare<uint32_t, CMPMODE::NE>(
                    zeroMask, scaleFp32RegTensor, zeroRegTensor32, dataMask);
                MicroAPI::Muls((RegTensor<float>&)scaleFp32RegTensor, (RegTensor<float>&)scaleFp32RegTensor,
                    invDtypeMax, dataMask);
                MicroAPI::ShiftRights(expRegTensor, scaleFp32RegTensor, SHR_NUM_FOR_FP32, dataMask);
                MicroAPI::And(manRegTensor, scaleFp32RegTensor, manMaskFP32RegTensor, dataMask);
                MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p1, expRegTensor, NUMBER_ZERO, dataMask);
                MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p2, expRegTensor, NUMBER_TWO_FIVE_FOUR, dataMask);
                MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p3, manRegTensor, NUMBER_ZERO, dataMask);
                MicroAPI::MaskAnd(p1, p1, p2, dataMask);
                MicroAPI::MaskAnd(p1, p1, p3, dataMask);
                MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(p2, expRegTensor, NUMBER_ZERO, dataMask);
                MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p3, manRegTensor, NUMBER_HALF, dataMask);
                MicroAPI::MaskAnd(p2, p2, p3, dataMask);
                MicroAPI::MaskOr(p1, p1, p2, dataMask);
                MicroAPI::Adds(scaleFp32RegTensor, expRegTensor, 1, dataMask);
                MicroAPI::Select(manRegTensor, scaleFp32RegTensor, expRegTensor, p1);
                MicroAPI::Select<uint32_t>(manRegTensor, manRegTensor, fp8NanRegTensor32, infMask);
                MicroAPI::Select<uint32_t>(manRegTensor, manRegTensor, zeroRegTensor32, zeroMask);
                MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                    scalePackedU16RegTensor, manRegTensor);
                MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(
                    outRegTensor, scalePackedU16RegTensor);
                MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_NORM>(
                    scale1Addr + i * REG_VF_LEN_FP32, outRegTensor, outMask);

                MicroAPI::ShiftLefts(manRegTensor, manRegTensor, SHR_NUM_FOR_BF16, dataMask);
                MicroAPI::Sub(expRegTensor, biasRegTensor32, manRegTensor, dataMask);
                MicroAPI::Select<uint32_t>(expRegTensor, expRegTensor, nanRegTensor32, infMask);
                MicroAPI::Select<uint32_t>(expRegTensor, expRegTensor, zeroRegTensor32, zeroMask);
                MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(reciprocalRegTensor, expRegTensor);
                MicroAPI::DataCopy<uint16_t, MicroAPI::StoreDist::DIST_NORM>(
                    reciprocalAddr + i * REG_VF_LEN_FP32, reciprocalRegTensor, reciprocalMask);
            }
        }

        {
            RegTensor<XType> x0;
            RegTensor<XType> x1;
            RegTensor<uint16_t> scaleForMulRegTensor;
            RegTensor<float> reciprocalFp32;
            RegTensor<float> xEvenFp32Layout0;
            RegTensor<float> xEvenFp32Layout1;
            RegTensor<float> xOddFp32Layout0;
            RegTensor<float> xOddFp32Layout1;
            RegTensor<YType> yEvenFp8Layout0;
            RegTensor<YType> yEvenFp8Layout2;
            RegTensor<YType> yOddFp8Layout1;
            RegTensor<YType> yOddFp8Layout3;
            MaskReg maskX = MicroAPI::CreateMask<XType>();
            MaskReg maskAllB16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
            MaskReg maskY = MicroAPI::CreateMask<YType>();
            MaskReg maskB32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
            __ubuf__ XType* xDataCursor = xAddr;
            __ubuf__ uint8_t* yCursor = y1Addr;
            uint16_t dataLoopNum =
                static_cast<uint16_t>(CeilDivInt64(totalMxBlockCount, ELEMENT_AFTER_REDUCE));
            if (scaleCount % ELEMENT_AFTER_REDUCE == 0) {
                __ubuf__ int8_t* yCursorFast = reinterpret_cast<__ubuf__ int8_t*>(y1Addr);
                for (uint16_t i = 0; i < dataLoopNum; ++i) {
                    uint16_t processedBlocks = static_cast<uint16_t>(i * ELEMENT_AFTER_REDUCE);
                    __ubuf__ uint16_t* reciprocalDataCursor = reciprocalAddr + processedBlocks;

                    MicroAPI::DataCopy<XType, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        MicroAPI::LoadDist::DIST_DINTLV_B16>(x0, x1, xDataCursor, REG_VF_LEN_B16_DOUBLE);
                    MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        MicroAPI::LoadDist::DIST_E2B_B16>(
                        scaleForMulRegTensor, reciprocalDataCursor, ELEMENT_AFTER_REDUCE);

                    if constexpr (IsSameType<XType, half>::value) {
                        MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ZERO>(
                            reciprocalFp32, (RegTensor<bfloat16_t>&)scaleForMulRegTensor, maskAllB16);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xEvenFp32Layout0, x0, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xEvenFp32Layout1, x0, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xOddFp32Layout0, x1, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xOddFp32Layout1, x1, maskX);
                        MicroAPI::Mul(xEvenFp32Layout0, xEvenFp32Layout0, reciprocalFp32, maskB32);
                        MicroAPI::Mul(xEvenFp32Layout1, xEvenFp32Layout1, reciprocalFp32, maskB32);
                        MicroAPI::Mul(xOddFp32Layout0, xOddFp32Layout0, reciprocalFp32, maskB32);
                        MicroAPI::Mul(xOddFp32Layout1, xOddFp32Layout1, reciprocalFp32, maskB32);
                    } else {
                        MicroAPI::Mul(x0, x0, (RegTensor<XType>&)scaleForMulRegTensor, maskX);
                        MicroAPI::Mul(x1, x1, (RegTensor<XType>&)scaleForMulRegTensor, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xEvenFp32Layout0, x0, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xEvenFp32Layout1, x0, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xOddFp32Layout0, x1, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xOddFp32Layout1, x1, maskX);
                    }

                    MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_ZERO<roundMode>>(
                        yEvenFp8Layout0, xEvenFp32Layout0, maskB32);
                    MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_TWO<roundMode>>(
                        yEvenFp8Layout2, xEvenFp32Layout1, maskB32);
                    MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_ONE<roundMode>>(
                        yOddFp8Layout1, xOddFp32Layout0, maskB32);
                    MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_THREE<roundMode>>(
                        yOddFp8Layout3, xOddFp32Layout1, maskB32);
                    MicroAPI::Add((RegTensor<uint8_t>&)yEvenFp8Layout0, (RegTensor<uint8_t>&)yEvenFp8Layout0,
                        (RegTensor<uint8_t>&)yEvenFp8Layout2, maskY);
                    MicroAPI::Add((RegTensor<uint8_t>&)yOddFp8Layout1, (RegTensor<uint8_t>&)yOddFp8Layout1,
                        (RegTensor<uint8_t>&)yOddFp8Layout3, maskY);
                    MicroAPI::Add((RegTensor<uint8_t>&)yEvenFp8Layout0, (RegTensor<uint8_t>&)yEvenFp8Layout0,
                        (RegTensor<uint8_t>&)yOddFp8Layout1, maskY);
                    MicroAPI::StoreAlign<int8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        MicroAPI::StoreDist::DIST_NORM_B8>(
                        yCursorFast, (RegTensor<int8_t>&)yEvenFp8Layout0, REG_VF_LEN_B16_DOUBLE, maskY);
                }
            } else {
                for (uint16_t i = 0; i < dataLoopNum; ++i) {
                    uint16_t processedBlocks = static_cast<uint16_t>(i * ELEMENT_AFTER_REDUCE);
                    uint16_t chunkBlocks = static_cast<uint16_t>(totalMxBlockCount - processedBlocks);
                    if (chunkBlocks > ELEMENT_AFTER_REDUCE) {
                        chunkBlocks = ELEMENT_AFTER_REDUCE;
                    }
                    uint16_t chunkElements = static_cast<uint16_t>(chunkBlocks * MX_BLOCK_SIZE);
                    uint32_t yMaskLen = chunkElements;
                    MaskReg yMask = MicroAPI::UpdateMask<uint8_t>(yMaskLen);
                    __ubuf__ uint16_t* reciprocalDataCursor = reciprocalAddr + processedBlocks;

                    MicroAPI::DataCopy<XType, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        MicroAPI::LoadDist::DIST_DINTLV_B16>(x0, x1, xDataCursor, chunkElements);
                    MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        MicroAPI::LoadDist::DIST_E2B_B16>(scaleForMulRegTensor, reciprocalDataCursor, chunkBlocks);

                    if constexpr (IsSameType<XType, half>::value) {
                        MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ZERO>(
                            reciprocalFp32, (RegTensor<bfloat16_t>&)scaleForMulRegTensor, maskAllB16);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xEvenFp32Layout0, x0, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xEvenFp32Layout1, x0, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xOddFp32Layout0, x1, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xOddFp32Layout1, x1, maskX);
                        MicroAPI::Mul(xEvenFp32Layout0, xEvenFp32Layout0, reciprocalFp32, maskB32);
                        MicroAPI::Mul(xEvenFp32Layout1, xEvenFp32Layout1, reciprocalFp32, maskB32);
                        MicroAPI::Mul(xOddFp32Layout0, xOddFp32Layout0, reciprocalFp32, maskB32);
                        MicroAPI::Mul(xOddFp32Layout1, xOddFp32Layout1, reciprocalFp32, maskB32);
                    } else {
                        MicroAPI::Mul(x0, x0, (RegTensor<XType>&)scaleForMulRegTensor, maskX);
                        MicroAPI::Mul(x1, x1, (RegTensor<XType>&)scaleForMulRegTensor, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xEvenFp32Layout0, x0, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xEvenFp32Layout1, x0, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xOddFp32Layout0, x1, maskX);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xOddFp32Layout1, x1, maskX);
                    }

                    MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_ZERO<roundMode>>(
                        yEvenFp8Layout0, xEvenFp32Layout0, maskB32);
                    MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_TWO<roundMode>>(
                        yEvenFp8Layout2, xEvenFp32Layout1, maskB32);
                    MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_ONE<roundMode>>(
                        yOddFp8Layout1, xOddFp32Layout0, maskB32);
                    MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_THREE<roundMode>>(
                        yOddFp8Layout3, xOddFp32Layout1, maskB32);
                    MicroAPI::Add((RegTensor<uint8_t>&)yEvenFp8Layout0, (RegTensor<uint8_t>&)yEvenFp8Layout0,
                        (RegTensor<uint8_t>&)yEvenFp8Layout2, yMask);
                    MicroAPI::Add((RegTensor<uint8_t>&)yOddFp8Layout1, (RegTensor<uint8_t>&)yOddFp8Layout1,
                        (RegTensor<uint8_t>&)yOddFp8Layout3, yMask);
                    MicroAPI::Add((RegTensor<uint8_t>&)yEvenFp8Layout0, (RegTensor<uint8_t>&)yEvenFp8Layout0,
                        (RegTensor<uint8_t>&)yOddFp8Layout1, yMask);
                    MicroAPI::DataCopy<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                        MicroAPI::StoreDist::DIST_NORM_B8>(
                        yCursor, (RegTensor<uint8_t>&)yEvenFp8Layout0, chunkElements, yMask);
                }
            }
        }
    }
}


template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ComputeY2ScaleAndReciprocalForSlotByReg(
    __ubuf__ uint16_t* maxReadAddr, __ubuf__ uint16_t* reciprocalWriteAddr, float invDtypeMax,
    RegTensor<uint8_t>& outRegTensor, RegTensor<uint32_t>& zeroRegTensor32,
    RegTensor<uint32_t>& manMaskFP32RegTensor, RegTensor<uint32_t>& fp8NanRegTensor32,
    RegTensor<uint32_t>& biasRegTensor32, RegTensor<uint32_t>& nanRegTensor32,
    MaskReg& dataMask, MaskReg& scaleMask, MaskReg& reciprocalMask)
{
    RegTensor<uint16_t> maxRegTensor;
    RegTensor<uint16_t> scalePackedU16RegTensor;
    RegTensor<uint32_t> scaleFp32RegTensor;
    RegTensor<uint32_t> expRegTensor;
    RegTensor<uint32_t> manRegTensor;
    MaskReg infMask;
    MaskReg zeroMask;
    MaskReg p1;
    MaskReg p2;
    MaskReg p3;
    // Read max exponent for one scale2 row slot.
    MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_UNPACK_B16>(
        maxRegTensor, maxReadAddr, REG_VF_LEN_FP32);
    MicroAPI::Cast<float, XType, CAST_ABS_TO_FP32>(
        (RegTensor<float>&)scaleFp32RegTensor, (RegTensor<XType>&)maxRegTensor, dataMask);
    MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(infMask, scaleFp32RegTensor, MAX_EXP_FOR_FP32, scaleMask);
    MicroAPI::Compare<uint32_t, CMPMODE::NE>(zeroMask, scaleFp32RegTensor, zeroRegTensor32, scaleMask);
    MicroAPI::Muls((RegTensor<float>&)scaleFp32RegTensor, (RegTensor<float>&)scaleFp32RegTensor, invDtypeMax,
        scaleMask);
    // Round FP32 scale up to the target E8M0 power-of-two scale.
    MicroAPI::ShiftRights(expRegTensor, scaleFp32RegTensor, SHR_NUM_FOR_FP32, scaleMask);
    MicroAPI::And(manRegTensor, scaleFp32RegTensor, manMaskFP32RegTensor, scaleMask);
    // Decide whether exponent needs to be incremented.
    MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p1, expRegTensor, NUMBER_ZERO, scaleMask);
    MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p2, expRegTensor, NUMBER_TWO_FIVE_FOUR, scaleMask);
    MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p3, manRegTensor, NUMBER_ZERO, scaleMask);
    MicroAPI::MaskAnd(p1, p1, p2, scaleMask);
    MicroAPI::MaskAnd(p1, p1, p3, scaleMask);
    MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(p2, expRegTensor, NUMBER_ZERO, scaleMask);
    MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p3, manRegTensor, NUMBER_HALF, scaleMask);
    MicroAPI::MaskAnd(p2, p2, p3, scaleMask);
    MicroAPI::MaskOr(p1, p1, p2, scaleMask);
    MicroAPI::Adds(scaleFp32RegTensor, expRegTensor, 1, scaleMask);
    MicroAPI::Select(manRegTensor, scaleFp32RegTensor, expRegTensor, p1);
    MicroAPI::Select<uint32_t>(manRegTensor, manRegTensor, fp8NanRegTensor32, infMask);
    MicroAPI::Select<uint32_t>(manRegTensor, manRegTensor, zeroRegTensor32, zeroMask);
    // Pack u32 to u16, then u16 to u8.
    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(scalePackedU16RegTensor, manRegTensor);
    MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(outRegTensor, scalePackedU16RegTensor);
    // Generate reciprocal and write it back.
    MicroAPI::ShiftLefts(manRegTensor, manRegTensor, SHR_NUM_FOR_BF16, scaleMask);
    MicroAPI::Sub(expRegTensor, biasRegTensor32, manRegTensor, scaleMask);
    MicroAPI::Select<uint32_t>(expRegTensor, expRegTensor, nanRegTensor32, infMask);
    MicroAPI::Select<uint32_t>(expRegTensor, expRegTensor, zeroRegTensor32, zeroMask);
    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(maxRegTensor, expRegTensor);
    MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
        reciprocalWriteAddr, maxRegTensor, REG_VF_LEN_FP32, reciprocalMask);
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ __attribute__((noinline)) void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ComputeY2ScaleAndReciprocalByReg(
    uint16_t calcCol, float invDtypeMax, __ubuf__ uint16_t* scale2MaxExpAddr,
    __ubuf__ uint8_t* packedScale2Addr)
{
    uint16_t colLoopCount = static_cast<uint16_t>(CeilDivInt64(static_cast<int64_t>(calcCol), REG_VF_LEN_FP32));
    __VEC_SCOPE__
    {
        RegTensor<uint32_t> zeroRegTensor32;
        RegTensor<uint32_t> manMaskFP32RegTensor;
        RegTensor<uint32_t> fp8NanRegTensor32;
        RegTensor<uint32_t> biasRegTensor32;
        RegTensor<uint32_t> nanRegTensor32;
        RegTensor<uint8_t> outRegTensor0;
        RegTensor<uint8_t> outRegTensor1;
        MaskReg dataMask = MicroAPI::CreateMask<XType, MicroAPI::MaskPattern::ALL>();
        MaskReg scaleMask = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MaskReg interleaveMask = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
        MaskReg reciprocalMask = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::VL64>();

        MicroAPI::Duplicate(zeroRegTensor32, NUMBER_ZERO);
        MicroAPI::Duplicate(manMaskFP32RegTensor, MAN_FOR_FP32);
        MicroAPI::Duplicate(fp8NanRegTensor32, MAX_EXP_FOR_FP8_IN_FP32);
        MicroAPI::Duplicate(biasRegTensor32, FP32_EXP_BIAS_CUBLAS);
        MicroAPI::Duplicate(nanRegTensor32, NAN_CUSTOMIZATION_PACK);

        for (uint16_t colBlockIdx = 0; colBlockIdx < colLoopCount; ++colBlockIdx) {
            uint16_t colOffset = static_cast<uint16_t>(colBlockIdx * REG_VF_LEN_FP32);
            __ubuf__ uint16_t* maxReadAddr0 = scale2MaxExpAddr + colOffset;
            __ubuf__ uint16_t* reciprocalWriteAddr0 = scale2MaxExpAddr + colOffset;
            __ubuf__ uint16_t* maxReadAddr1 = scale2MaxExpAddr + calcCol + colOffset;
            __ubuf__ uint16_t* reciprocalWriteAddr1 = scale2MaxExpAddr + calcCol + colOffset;

            ComputeY2ScaleAndReciprocalForSlotByReg(maxReadAddr0, reciprocalWriteAddr0, invDtypeMax,
                outRegTensor0, zeroRegTensor32, manMaskFP32RegTensor, fp8NanRegTensor32, biasRegTensor32,
                nanRegTensor32, dataMask, scaleMask, reciprocalMask);

            // Process slot1 with the same scale conversion path as slot0.
            ComputeY2ScaleAndReciprocalForSlotByReg(maxReadAddr1, reciprocalWriteAddr1, invDtypeMax,
                outRegTensor1, zeroRegTensor32, manMaskFP32RegTensor, fp8NanRegTensor32, biasRegTensor32,
                nanRegTensor32, dataMask, scaleMask, reciprocalMask);

            // Store the two scale2 slots interleaved.
            MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_INTLV_B8>(
                packedScale2Addr + SCALE2_ROW_SLOT_COUNT * colOffset, outRegTensor0, outRegTensor1, interleaveMask);
        }
    }
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ __attribute__((noinline)) void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ComputeY2DataByReg(
    uint16_t calcRow, uint16_t calcCol, __ubuf__ XType* xAddr, __ubuf__ uint16_t* reciprocalAddr,
    __ubuf__ uint8_t* y2Addr)
{
    if (calcRow == rowBlockSize_ && calcCol == static_cast<uint16_t>(colBlockSize_)) {
        ComputeY2DataFullBlockByReg(xAddr, reciprocalAddr, y2Addr);
        return;
    }
    ComputeY2DataTailBlockByReg(calcRow, calcCol, xAddr, reciprocalAddr, y2Addr);
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ __attribute__((noinline)) void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ComputeY2DataFullBlockByReg(
    __ubuf__ XType* xAddr, __ubuf__ uint16_t* reciprocalAddr, __ubuf__ uint8_t* y2Addr)
{
    __VEC_SCOPE__
    {
        RegTensor<XType> xEven;
        RegTensor<XType> xOdd;
        RegTensor<uint16_t> reciprocalEven;
        RegTensor<uint16_t> reciprocalOdd;
        RegTensor<float> reciprocalEvenFp32Layout0;
        RegTensor<float> reciprocalEvenFp32Layout1;
        RegTensor<float> reciprocalOddFp32Layout0;
        RegTensor<float> reciprocalOddFp32Layout1;
        RegTensor<float> xEvenFp32Layout0;
        RegTensor<float> xEvenFp32Layout1;
        RegTensor<float> xOddFp32Layout0;
        RegTensor<float> xOddFp32Layout1;
        RegTensor<YType> yEvenFp8Layout0;
        RegTensor<YType> yEvenFp8Layout2;
        RegTensor<YType> yOddFp8Layout1;
        RegTensor<YType> yOddFp8Layout3;
        MaskReg maskX = MicroAPI::CreateMask<XType>();
        MaskReg maskAllB16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
        MaskReg maskY = MicroAPI::CreateMask<YType>();
        MaskReg maskAllB8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
        MaskReg maskB32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        for (uint16_t scaleSlot = 0; scaleSlot < SCALE2_ROW_SLOT_COUNT; ++scaleSlot) {
            uint16_t localRowStart = static_cast<uint16_t>(scaleSlot * MX_BLOCK_SIZE);
            uint16_t localRowEnd = static_cast<uint16_t>(localRowStart + static_cast<uint16_t>(MX_BLOCK_SIZE));
            __ubuf__ uint16_t* reciprocalCursor = reciprocalAddr + scaleSlot * REG_VF_LEN_B16_DOUBLE;
            MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                MicroAPI::LoadDist::DIST_DINTLV_B16>(
                reciprocalEven, reciprocalOdd, reciprocalCursor, REG_VF_LEN_B16_DOUBLE);
            if constexpr (IsSameType<XType, half>::value) {
                MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ZERO>(
                    reciprocalEvenFp32Layout0, (RegTensor<bfloat16_t>&)reciprocalEven, maskAllB16);
                MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ONE>(
                    reciprocalEvenFp32Layout1, (RegTensor<bfloat16_t>&)reciprocalEven, maskAllB16);
                MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ZERO>(
                    reciprocalOddFp32Layout0, (RegTensor<bfloat16_t>&)reciprocalOdd, maskAllB16);
                MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ONE>(
                    reciprocalOddFp32Layout1, (RegTensor<bfloat16_t>&)reciprocalOdd, maskAllB16);
            }
            for (uint16_t localRow = localRowStart; localRow < localRowEnd; ++localRow) {
                __ubuf__ XType* xCursor = xAddr + localRow * REG_VF_LEN_B16_DOUBLE;
                MicroAPI::DataCopy<XType, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    MicroAPI::LoadDist::DIST_DINTLV_B16>(
                    xEven, xOdd, xCursor, REG_VF_LEN_B16_DOUBLE);
                if constexpr (IsSameType<XType, half>::value) {
                    MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xEvenFp32Layout0, xEven, maskX);
                    MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xEvenFp32Layout1, xEven, maskX);
                    MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xOddFp32Layout0, xOdd, maskX);
                    MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xOddFp32Layout1, xOdd, maskX);
                    MicroAPI::Mul(xEvenFp32Layout0, xEvenFp32Layout0, reciprocalEvenFp32Layout0, maskB32);
                    MicroAPI::Mul(xEvenFp32Layout1, xEvenFp32Layout1, reciprocalEvenFp32Layout1, maskB32);
                    MicroAPI::Mul(xOddFp32Layout0, xOddFp32Layout0, reciprocalOddFp32Layout0, maskB32);
                    MicroAPI::Mul(xOddFp32Layout1, xOddFp32Layout1, reciprocalOddFp32Layout1, maskB32);
                } else {
                    MicroAPI::Mul(xEven, xEven, (RegTensor<XType>&)reciprocalEven, maskX);
                    MicroAPI::Mul(xOdd, xOdd, (RegTensor<XType>&)reciprocalOdd, maskX);
                    MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xEvenFp32Layout0, xEven, maskX);
                    MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xEvenFp32Layout1, xEven, maskX);
                    MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(xOddFp32Layout0, xOdd, maskX);
                    MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(xOddFp32Layout1, xOdd, maskX);
                }

                MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_ZERO<roundMode>>(yEvenFp8Layout0, xEvenFp32Layout0, maskB32);
                MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_TWO<roundMode>>(yEvenFp8Layout2, xEvenFp32Layout1, maskB32);
                MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_ONE<roundMode>>(yOddFp8Layout1, xOddFp32Layout0, maskB32);
                MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_THREE<roundMode>>(yOddFp8Layout3, xOddFp32Layout1, maskB32);
                MicroAPI::Add((RegTensor<uint8_t>&)yEvenFp8Layout0, (RegTensor<uint8_t>&)yEvenFp8Layout0,
                    (RegTensor<uint8_t>&)yEvenFp8Layout2, maskY);
                MicroAPI::Add((RegTensor<uint8_t>&)yOddFp8Layout1, (RegTensor<uint8_t>&)yOddFp8Layout1,
                    (RegTensor<uint8_t>&)yOddFp8Layout3, maskY);
                MicroAPI::Add((RegTensor<uint8_t>&)yEvenFp8Layout0, (RegTensor<uint8_t>&)yEvenFp8Layout0,
                    (RegTensor<uint8_t>&)yOddFp8Layout1, maskY);
                __ubuf__ int8_t* yCursor =
                    reinterpret_cast<__ubuf__ int8_t*>(y2Addr + localRow * REG_VF_LEN_B16_DOUBLE);
                MicroAPI::StoreAlign<int8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    yCursor, (RegTensor<int8_t>&)yEvenFp8Layout0, REG_VF_LEN_B16_DOUBLE, maskY);
            }
        }
    }
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ __attribute__((noinline)) void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::ComputeY2DataTailBlockByReg(
    uint16_t calcRow, uint16_t calcCol, __ubuf__ XType* xAddr, __ubuf__ uint16_t* reciprocalAddr,
    __ubuf__ uint8_t* y2Addr)
{
    uint16_t colLoopCount =
        static_cast<uint16_t>(CeilDivInt64(static_cast<int64_t>(calcCol), REG_VF_LEN_FP32));
    __VEC_SCOPE__
    {
        RegTensor<XType> xRegTensor;
        RegTensor<uint16_t> reciprocalRegTensor;
        RegTensor<bfloat16_t> valueRegTensor;
        RegTensor<float> yZero;
        RegTensor<float> yOne;
        RegTensor<float> yInterleaveZero;
        RegTensor<float> yInterleaveOne;
        RegTensor<float> reciprocalZero;
        RegTensor<float> reciprocalOne;
        RegTensor<YType> yZeroFP8;
        RegTensor<uint16_t> yRegTensor;
        RegTensor<uint8_t> outRegTensor;
        MaskReg maskAll = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
        for (uint16_t scaleSlot = 0; scaleSlot < SCALE2_ROW_SLOT_COUNT; ++scaleSlot) {
            uint16_t localRowStart = static_cast<uint16_t>(scaleSlot * MX_BLOCK_SIZE);
            uint16_t localRowEnd = static_cast<uint16_t>(
                MinInt64(static_cast<int64_t>(localRowStart) + MX_BLOCK_SIZE, calcRow));
            for (uint16_t colBlockIdx = 0; colBlockIdx < colLoopCount; ++colBlockIdx) {
                uint16_t colOffset = static_cast<uint16_t>(colBlockIdx * REG_VF_LEN_FP32);
                uint16_t loopLen = static_cast<uint16_t>(
                    MinInt64(REG_VF_LEN_FP32, static_cast<int64_t>(calcCol - colOffset)));
                uint32_t dataLoopLen = loopLen;
                uint32_t outLoopLen = loopLen;
                MaskReg dataMask = MicroAPI::UpdateMask<XType>(dataLoopLen);
                MaskReg outMask = MicroAPI::UpdateMask<uint8_t>(outLoopLen);
                MicroAPI::DataCopy<uint16_t, MicroAPI::LoadDist::DIST_NORM>(
                    reciprocalRegTensor, reciprocalAddr + scaleSlot * calcCol + colOffset);
                if constexpr (IsSameType<XType, half>::value) {
                    MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ZERO>(
                        reciprocalZero, (RegTensor<bfloat16_t>&)reciprocalRegTensor, dataMask);
                    MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ONE>(
                        reciprocalOne, (RegTensor<bfloat16_t>&)reciprocalRegTensor, dataMask);
                }
                for (uint16_t localRow = localRowStart; localRow < localRowEnd; ++localRow) {
                    MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_NORM>(
                        xRegTensor, xAddr + localRow * calcCol + colOffset);
                    if constexpr (IsSameType<XType, half>::value) {
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ZERO>(yZero, xRegTensor, dataMask);
                        MicroAPI::Cast<float, XType, CAST_TO_FP32_ONE>(yOne, xRegTensor, dataMask);
                        MicroAPI::Mul(yZero, yZero, reciprocalZero, maskAll);
                        MicroAPI::Mul(yOne, yOne, reciprocalOne, maskAll);
                    } else {
                        MicroAPI::Mul(valueRegTensor, xRegTensor,
                            (RegTensor<bfloat16_t>&)reciprocalRegTensor, dataMask);
                        MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ZERO>(yZero, valueRegTensor, maskAll);
                        MicroAPI::Cast<float, bfloat16_t, CAST_TO_FP32_ONE>(yOne, valueRegTensor, maskAll);
                    }
                    MicroAPI::Interleave(yInterleaveZero, yInterleaveOne, yZero, yOne);
                    MicroAPI::Cast<YType, float, CAST_FP32_TO_Y_ZERO<roundMode>>(
                        yZeroFP8, yInterleaveZero, maskAll);
                    MicroAPI::Pack(yRegTensor, (RegTensor<uint32_t>&)yZeroFP8);
                    MicroAPI::Pack(outRegTensor, yRegTensor);
                    MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_NORM>(
                        y2Addr + localRow * calcCol + colOffset, outRegTensor, outMask);
                }
            }
        }
    }
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::CopyOutScale2(
    int64_t groupId, int64_t groupStart, int64_t rowBlockIdx, int64_t colStart, int64_t calcCol)
{
    LocalTensor<uint8_t> scale2Local = mxScale2OutQueue_.template DeQue<uint8_t>();
    DataCopyExtParams copyParams = {0, 0, 0, 0, 0};
    copyParams.blockCount = 1;
    copyParams.blockLen =
        static_cast<uint32_t>(calcCol * SCALE2_ROW_SLOT_COUNT * static_cast<int64_t>(sizeof(uint8_t)));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    int64_t scale2Offset =
        ((groupStart / DOUBLE_MX_BLOCK_SIZE + groupId + rowBlockIdx) * n_ + colStart) * SCALE2_ROW_SLOT_COUNT;
    DataCopyPad(mxScale2Gm_[scale2Offset], scale2Local, copyParams);
    mxScale2OutQueue_.FreeTensor(scale2Local);
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::CopyOutY1(int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd)
{
    int64_t calcRow = rowEnd - rowStart;
    int64_t calcCol = colEnd - colStart;

    LocalTensor<uint8_t> y1OutLocal = y1OutQueue_.template DeQue<uint8_t>();
    DataCopyExtParams copyParams = {0, 0, 0, 0, 0};
    copyParams.blockCount = static_cast<uint16_t>(calcRow);
    copyParams.blockLen = static_cast<uint32_t>(calcCol * static_cast<int64_t>(sizeof(uint8_t)));
    copyParams.srcStride = 0;
    copyParams.dstStride = static_cast<uint32_t>((n_ - calcCol) * static_cast<int64_t>(sizeof(uint8_t)));

    int64_t yOffset = rowStart * n_ + colStart;
    DataCopyPad(y1Gm_[yOffset], y1OutLocal, copyParams);

    y1OutQueue_.FreeTensor(y1OutLocal);
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::CopyOutY2(int64_t rowBlockIdx, int64_t colBlockIdx, int64_t rowStart, int64_t rowEnd,
    int64_t colStart, int64_t colEnd)
{
    int64_t calcRow = rowEnd - rowStart;
    int64_t calcCol = colEnd - colStart;

    LocalTensor<uint8_t> y2OutLocal = y2OutQueue_.template DeQue<uint8_t>();
    DataCopyExtParams copyParams = {0, 0, 0, 0, 0};
    copyParams.blockCount = static_cast<uint16_t>(calcRow);
    copyParams.blockLen = static_cast<uint32_t>(calcCol * static_cast<int64_t>(sizeof(uint8_t)));
    copyParams.srcStride = 0;
    copyParams.dstStride = static_cast<uint32_t>((n_ - calcCol) * static_cast<int64_t>(sizeof(uint8_t)));

    int64_t yOffset = rowStart * n_ + colStart;
    DataCopyPad(y2Gm_[yOffset], y2OutLocal, copyParams);

    y2OutQueue_.FreeTensor(y2OutLocal);
}

template <typename XType, typename YType, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void GroupedDynamicMxQuantWithDualAxisBase<XType, YType, roundMode, scaleAlg>::CopyOutScale1(int64_t rowStart, int64_t rowEnd, int64_t colStart, int64_t colEnd)
{
    int64_t calcRow = rowEnd - rowStart;
    int64_t calcCol = colEnd - colStart;
    int64_t scaleCount = calcCol / MX_BLOCK_SIZE;
    LocalTensor<uint8_t> scale1Local = mxScale1OutQueue_.template DeQue<uint8_t>();

    DataCopyExtParams copyParams = {0, 0, 0, 0, 0};
    copyParams.blockCount = static_cast<uint16_t>(calcRow);
    copyParams.blockLen = static_cast<uint32_t>(scaleCount * static_cast<int64_t>(sizeof(uint8_t)));
    copyParams.srcStride = 0;
    copyParams.dstStride =
        static_cast<uint32_t>(
            (scale1ColPairs_ * DIGIT_TWO - scaleCount) * static_cast<int64_t>(sizeof(uint8_t)));

    int64_t scale1Offset =
        rowStart * scale1ColPairs_ * DIGIT_TWO + (colStart / DOUBLE_MX_BLOCK_SIZE) * DIGIT_TWO;
    DataCopyPad<uint8_t, PaddingMode::Compact>(mxScale1Gm_[scale1Offset], scale1Local, copyParams);
    mxScale1OutQueue_.FreeTensor(scale1Local);
}
} // namespace GroupedDynamicMxQuantWithDualAxis

#endif // GROUPED_DYNAMIC_MX_QUANT_WITH_DUAL_AXIS_REGBASE_H
