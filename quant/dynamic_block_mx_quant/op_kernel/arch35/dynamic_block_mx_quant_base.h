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
 * \file dynamic_block_mx_quant_base.h
 * \brief
 */

#ifndef DYNAMIC_BLOCK_MX_QUANT_BASE_H
#define DYNAMIC_BLOCK_MX_QUANT_BASE_H
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "dynamic_block_mx_quant_tilingdata.h"

namespace DynamicBlockMxQuant {
#define FLOAT_OVERFLOW_MODE_CTRL 60
using namespace AscendC;

constexpr int64_t DB_BUFFER = 2;
constexpr int64_t DIGIT_TWO = 2;
constexpr uint16_t BLOCK_BYTE_32 = 32;
constexpr uint16_t INF_FOR_BF16 = 0x7f80;          // 0111 1111 1000 0000
constexpr uint16_t INF_FOR_FP16 = 0x7c00;          // 0111 1100 0000 0000
constexpr uint16_t NAN_FOR_FP8_E8M0 = 0x00ff;      // 0000 0000 1111 1111
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;         // 0111 1111 0000 0000
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;     // 0111 1111 1000 0001
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040; // 0000 0000 0100 0000
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400; // elem_emax右移7位(BF16E8M7) 0 00001000 0000000
constexpr uint16_t FP8_E5M2_MAX_EXP = 0x0780; // 0 00001111 0000000
constexpr uint32_t FP8_E5M2_MAX = 0x37924925; // 1/57344的float32表示 57334是E5M2所能表示的最大值
constexpr uint32_t FP8_E4M3_MAX = 0x3b124925; // 1/448的float32表示 448是E4M3所能表示的最大值
constexpr uint16_t SPECIAL_VALUE_E2M1 = 0x00ff;
constexpr uint16_t SPECIAL_VALUE_E1M2 = 0x007f;
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr int32_t NEG_ZERO = 0x80000000;

constexpr float FOUR = 4.0;
constexpr float ONE_FOURTH = 0.25;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr int32_t FP32_BIAS = 127;
constexpr int32_t FP32_BIAS_NEG = -127;

template <typename T, typename U, AscendC::RoundMode roundMode>
class DynamicBlockMxQuantBase {
public:
    __aicore__ inline DynamicBlockMxQuantBase(const DynamicBlockMxQuantTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitParams();
    __aicore__ inline void CopyIn(
        int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum, int64_t baseXGmOffset,
        int64_t nowRowBlock);
    __aicore__ inline void CopyOut(
        int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum, int64_t baseXGmOffset,
        int64_t baseScale1Offset, int64_t baseScale2Offset, int64_t nowRowBlock);
    __aicore__ inline void Compute(
        int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum, int64_t nowRowBlock);
    __aicore__ inline void ComputeVF(
        int64_t rowNum, int64_t colNum, __ubuf__ T* xAddr, __ubuf__ uint8_t* scaleOutAddr,
        __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* yOutAddr);
    __aicore__ inline void ComputeY1ToFP4(
        uint16_t vfLoop, uint16_t vfNum, uint32_t outputNum, __ubuf__ T* xAddr,
        __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* yOutAddr);
    __aicore__ inline void ComputeY1ToFP8(
        uint16_t vfLoop, uint16_t vfNum, uint32_t outputNum, __ubuf__ T* xAddr,
        __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* yOutAddr);
    __aicore__ inline void ComputeFP4FromHalf(MicroAPI::RegTensor<float>& Reg);

protected:
    static constexpr MicroAPI::CastTrait castTraitHalf2BF16 = {
        MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_TRUNC};
    static constexpr MicroAPI::CastTrait castTraitXdtypetoFp32Zero = {
        MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::UNKNOWN};

    static constexpr MicroAPI::CastTrait castTraitFp32toYdtype = {
        MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, roundMode};

    static constexpr MicroAPI::CastTrait castTraitFp32toBF16 = {
        MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
    static constexpr MicroAPI::CastTrait castTraitBF16toFp4 = {
        MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, roundMode};

private:
    // tiling data
    const DynamicBlockMxQuantTilingData* tilingData_;
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue_;
    GlobalTensor<T> xGm_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_;
    GlobalTensor<uint8_t> yGm_;
    TQue<QuePosition::VECOUT, DB_BUFFER> scaleQueue_;
    GlobalTensor<float> scaleGm_;
    TBuf<TPosition::VECCALC> mxScaleReciprocalBuf_;

    GlobalTensor<uint8_t> mxScale1Gm_;
    GlobalTensor<uint8_t> mxScale2Gm_;

    int64_t blockIdx_ = 0;
    uint16_t maxValue_ = 0x7fff;
    uint16_t infValue_ = 0;
    float fp8MaxValue_ = 0;
    int64_t ubBlockSize_ = platform::GetUbBlockSize();
    // dType
    uint32_t invDtypeMax_ = 0;
    uint16_t dtypeYMaxExp_ = 0;
    uint16_t fp4SpecialValue_ = 0;

    int64_t totalCoreNum_ = 0;
    int64_t ubSize_ = 0;
    int64_t blockSizeRow_ = 0;
    int64_t blockSizeCol_ = 0;
    int64_t batchNum_ = 0;
    int64_t rowNum_ = 0;
    int64_t colNum_ = 0;
    int64_t singleBatchRowBlockLoopNum_ = 0;
    int64_t rowBlockLoopNum_ = 0;
    int64_t colBlockLoopNum_ = 0;
    int64_t rowUbBlockLoopNum_ = 0;
    int64_t colUbBlockLoopNum_ = 0;
    int64_t rowUbFactor_ = 0;
    int64_t colUbFactor_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t rowTileNum_ = 0;
    int64_t colTileNum_ = 0;
    int64_t normalCoreRowTileNum_ = 0;
    int64_t normalCoreColTileNum_ = 0;
    int64_t tailCoreRowTileNum_ = 0;
    int64_t tailCoreColTileNum_ = 0;
    int64_t rowNormalCoreNum_ = 0;
    int64_t colNormalCoreNum_ = 0;
    int64_t rowTailCoreNum_ = 0;
    int64_t colTailCoreNum_ = 0;

    int32_t rowCoreIdx_ = 0;
    int32_t colCoreIdx_ = 0;

    bool isRowTailCore_ = false;
    bool isColTailCore_ = false;

    int32_t rowCoreTileNum_ = 0;
    int32_t colCoreTileNum_ = 0;
    int32_t rowUbLoop_ = 0;
    int32_t colUbLoop_ = 0;
    int32_t coreRowNum_ = 0;
    int32_t coreColNum_ = 0;

    // 所在block
    int64_t preRowBlockNum_ = 0;
    // 所在batch
    int64_t preBatch_ = 0;
    int64_t preSingleBatchBlock_ = 0;
    // 行尾块行数
    int64_t tailBlockSizeRow_ = 0;
};

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2)
{
#if (__NPU_ARCH__ == 3101)
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    InitParams();

    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    pipe_->InitBuffer(inQueue_, DB_BUFFER, rowUbFactor_ * colUbFactor_ * sizeof(T));
    pipe_->InitBuffer(outQueue_, DB_BUFFER, rowUbFactor_ * colUbFactor_);
    pipe_->InitBuffer(scaleQueue_, DB_BUFFER, colUbBlockLoopNum_ * rowUbBlockLoopNum_ * blockSizeCol_);
    pipe_->InitBuffer(mxScaleReciprocalBuf_, colUbBlockLoopNum_ * rowUbBlockLoopNum_ * blockSizeCol_ * sizeof(T));

    // 计算核在行列的位置，是否是尾核
    rowCoreIdx_ = blockIdx_ / colTileNum_;
    colCoreIdx_ = blockIdx_ % colTileNum_;
    isRowTailCore_ = (rowCoreIdx_ >= rowNormalCoreNum_);
    isColTailCore_ = (colCoreIdx_ >= colNormalCoreNum_);

    int64_t xRowGmOffset = 0;
    int64_t xColGmOffset = 0;
    int64_t xGmOffset = 0;
    int64_t scale1GmRowOffset = 0;
    int64_t scale1GmColOffset = 0;
    int64_t scale1GmOffset = 0;
    int64_t scale2GmRowOffset = 0;
    int64_t scale2GmColOffset = 0;
    int64_t scale2GmOffset = 0;

    tailBlockSizeRow_ = rowNum_ % blockSizeRow_;
    if (tailBlockSizeRow_ == 0) {
        tailBlockSizeRow_ = blockSizeRow_;
    }

    if (isRowTailCore_) {
        rowCoreTileNum_ = tailCoreRowTileNum_;
        rowUbBlockLoopNum_ = rowUbBlockLoopNum_ > rowCoreTileNum_ ? rowCoreTileNum_ : rowUbBlockLoopNum_;
        rowUbLoop_ = Ceil(tailCoreRowTileNum_, rowUbBlockLoopNum_);
        // 算前面有多少block行，来计算patch
        preRowBlockNum_ =
            rowNormalCoreNum_ * normalCoreRowTileNum_ + (rowCoreIdx_ - rowNormalCoreNum_) * tailCoreRowTileNum_;
    } else {
        rowCoreTileNum_ = normalCoreRowTileNum_;
        rowUbLoop_ = Ceil(rowCoreTileNum_, rowUbBlockLoopNum_);
        preRowBlockNum_ = rowCoreIdx_ * normalCoreRowTileNum_;
    }

    // 计算当前核前面有多少个batch，当前核的自己batch数，多出来的block数
    preBatch_ = preRowBlockNum_ / singleBatchRowBlockLoopNum_;
    preSingleBatchBlock_ = preRowBlockNum_ % singleBatchRowBlockLoopNum_;
    xRowGmOffset = preBatch_ * rowNum_ * colNum_ + preSingleBatchBlock_ * blockSizeRow_ * colNum_;

    scale1GmRowOffset =
        preBatch_ * rowNum_ * colBlockLoopNum_ + preSingleBatchBlock_ * blockSizeRow_ * colBlockLoopNum_;
    scale2GmRowOffset = preRowBlockNum_ * colNum_;

    int64_t endRowBlockNum_ = preRowBlockNum_ + rowCoreTileNum_;
    int64_t endBath = endRowBlockNum_ / singleBatchRowBlockLoopNum_;
    int64_t endSingleBatchBlock = endRowBlockNum_ % singleBatchRowBlockLoopNum_;
    // 首尾做差得到当前核处理的行数
    coreRowNum_ = (endBath - preBatch_) * rowNum_ + (endSingleBatchBlock - preSingleBatchBlock_) * blockSizeRow_;

    if (isColTailCore_) {
        colCoreTileNum_ = tailCoreColTileNum_;
        colUbBlockLoopNum_ = colUbBlockLoopNum_ > colCoreTileNum_ ? colCoreTileNum_ : colUbBlockLoopNum_;
        colUbLoop_ = Ceil(colCoreTileNum_, colUbBlockLoopNum_);
        xColGmOffset = colNormalCoreNum_ * normalCoreColTileNum_ * blockSizeCol_ +
                       (colCoreIdx_ - colNormalCoreNum_) * tailCoreColTileNum_ * blockSizeCol_;
        scale1GmColOffset =
            colNormalCoreNum_ * normalCoreColTileNum_ + (colCoreIdx_ - colNormalCoreNum_) * tailCoreColTileNum_;
        scale2GmColOffset = colNormalCoreNum_ * normalCoreColTileNum_ * blockSizeCol_ +
                            (colCoreIdx_ - colNormalCoreNum_) * tailCoreColTileNum_ * blockSizeCol_;

        coreColNum_ = colCoreIdx_ + 1 == colTileNum_ ?
                          colNum_ - (colNormalCoreNum_ * normalCoreColTileNum_ +
                                     (colCoreIdx_ - colNormalCoreNum_) * tailCoreColTileNum_) *
                                        blockSizeCol_ :
                          tailCoreColTileNum_ * blockSizeCol_;
    } else {
        colCoreTileNum_ = normalCoreColTileNum_;
        colUbLoop_ = Ceil(colCoreTileNum_, colUbBlockLoopNum_);
        xColGmOffset = colCoreIdx_ * normalCoreColTileNum_ * blockSizeCol_;

        scale1GmColOffset = colCoreIdx_ * normalCoreColTileNum_;
        scale2GmColOffset = colCoreIdx_ * normalCoreColTileNum_ * blockSizeCol_;

        coreColNum_ = colCoreIdx_ + 1 == colTileNum_ ? colNum_ - colCoreIdx_ * normalCoreColTileNum_ * blockSizeCol_ :
                                                       normalCoreColTileNum_ * blockSizeCol_;
    }
    xGmOffset = xRowGmOffset + xColGmOffset;
    scale1GmOffset = scale1GmRowOffset + scale1GmColOffset;
    scale2GmOffset = scale2GmRowOffset + scale2GmColOffset;

    xGm_.SetGlobalBuffer((__gm__ T*)x + xGmOffset);
    if constexpr (IsSameType<U, fp4x2_e2m1_t>::value || IsSameType<U, fp4x2_e1m2_t>::value) {
        yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + xGmOffset / 2);
    } else {
        yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + xGmOffset);
    }
    mxScale1Gm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale1 + scale1GmOffset);
    mxScale2Gm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale2 + scale2GmOffset);
}

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::InitParams()
{
    blockIdx_ = GetBlockIdx();
    totalCoreNum_ = tilingData_->totalCoreNum;
    ubSize_ = tilingData_->ubSize;
    blockSizeRow_ = tilingData_->blockSizeRow;
    blockSizeCol_ = tilingData_->blockSizeCol;
    batchNum_ = tilingData_->batchNum;
    rowNum_ = tilingData_->rowNum;
    colNum_ = tilingData_->colNum;
    singleBatchRowBlockLoopNum_ = tilingData_->singleBatchRowBlockLoopNum;
    rowBlockLoopNum_ = tilingData_->rowBlockLoopNum;
    colBlockLoopNum_ = tilingData_->colBlockLoopNum;
    rowUbBlockLoopNum_ = tilingData_->rowUbBlockLoopNum;
    colUbBlockLoopNum_ = tilingData_->colUbBlockLoopNum;
    rowUbFactor_ = tilingData_->rowUbFactor;
    colUbFactor_ = tilingData_->colUbFactor;
    usedCoreNum_ = tilingData_->usedCoreNum;
    rowTileNum_ = tilingData_->rowTileNum;
    colTileNum_ = tilingData_->colTileNum;
    normalCoreRowTileNum_ = tilingData_->normalCoreRowTileNum;
    normalCoreColTileNum_ = tilingData_->normalCoreColTileNum;
    tailCoreRowTileNum_ = tilingData_->tailCoreRowTileNum;
    tailCoreColTileNum_ = tilingData_->tailCoreColTileNum;
    rowNormalCoreNum_ = tilingData_->rowNormalCoreNum;
    colNormalCoreNum_ = tilingData_->colNormalCoreNum;
    rowTailCoreNum_ = tilingData_->rowTailCoreNum;
    colTailCoreNum_ = tilingData_->colTailCoreNum;

    if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
        dtypeYMaxExp_ = FP8_E4M3_MAX_EXP;
        invDtypeMax_ = FP8_E4M3_MAX;
    } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
        dtypeYMaxExp_ = FP8_E5M2_MAX_EXP;
        invDtypeMax_ = FP8_E5M2_MAX;
    } else if constexpr (IsSameType<U, fp4x2_e2m1_t>::value) {
        dtypeYMaxExp_ = FP4_E2M1_BF16_MAX_EXP;
        fp4SpecialValue_ = SPECIAL_VALUE_E2M1;
    } else {
        dtypeYMaxExp_ = 0;
        fp4SpecialValue_ = SPECIAL_VALUE_E1M2;
    }
}

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    for (int32_t rowUbLoopIdx = 0; rowUbLoopIdx < rowUbLoop_; rowUbLoopIdx++) {
        // 行block数
        int32_t blockRow =
            rowUbLoopIdx == rowUbLoop_ - 1 ? rowCoreTileNum_ - rowUbLoopIdx * rowUbBlockLoopNum_ : rowUbBlockLoopNum_;
        int64_t nowRowBlockNum = preRowBlockNum_ + rowUbLoopIdx * rowUbBlockLoopNum_;
        int64_t nowBatch = nowRowBlockNum / singleBatchRowBlockLoopNum_;
        int64_t nowSingleBatchBlock = nowRowBlockNum % singleBatchRowBlockLoopNum_;

        int64_t endRowBlockNum = nowRowBlockNum + blockRow;
        int64_t endBatch = endRowBlockNum / singleBatchRowBlockLoopNum_;
        int64_t endSingleBatchBlock = endRowBlockNum % singleBatchRowBlockLoopNum_;

        int32_t blockRowNum =
            (endBatch - nowBatch) * rowNum_ + (endSingleBatchBlock - nowSingleBatchBlock) * blockSizeRow_;
        for (int32_t colUbLoopIdx = 0; colUbLoopIdx < colUbLoop_; colUbLoopIdx++) {
            int32_t blockCol = colUbLoopIdx == colUbLoop_ - 1 ? colCoreTileNum_ - colUbLoopIdx * colUbBlockLoopNum_ :
                                                                colUbBlockLoopNum_;
            int64_t baseXGmOffset =
                ((nowBatch - preBatch_) * rowNum_ + (nowSingleBatchBlock - preSingleBatchBlock_) * blockSizeRow_) *
                    colNum_ +
                colUbLoopIdx * colUbBlockLoopNum_ * blockSizeCol_;
            int32_t blockColNum = colUbLoopIdx == colUbLoop_ - 1 ?
                                      coreColNum_ - colUbLoopIdx * colUbBlockLoopNum_ * blockSizeCol_ :
                                      colUbBlockLoopNum_ * blockSizeCol_;

            int64_t baseScaleOffset =
                rowUbLoopIdx * rowUbBlockLoopNum_ * colBlockLoopNum_ + colUbLoopIdx * colUbBlockLoopNum_;

            int64_t baseScale1Offset =
                ((nowBatch - preBatch_) * rowNum_ + (nowSingleBatchBlock - preSingleBatchBlock_) * blockSizeRow_) *
                    colBlockLoopNum_ +
                colUbLoopIdx * colUbBlockLoopNum_;

            int64_t baseScale2Offset =
                rowUbLoopIdx * rowUbBlockLoopNum_ * colNum_ + colUbLoopIdx * colUbBlockLoopNum_ * blockSizeCol_;

            CopyIn(blockRow, blockCol, blockRowNum, blockColNum, baseXGmOffset, nowSingleBatchBlock);
            Compute(blockRow, blockCol, blockRowNum, blockColNum, nowSingleBatchBlock);
            CopyOut(
                blockRow, blockCol, blockRowNum, blockColNum, baseXGmOffset, baseScale1Offset, baseScale2Offset,
                nowSingleBatchBlock);
        }
    }
}

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::CopyIn(
    int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum, int64_t baseXGmOffset,
    int64_t nowRowBlock)
{
    LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();

    int64_t gmOffset = 0;
    int64_t gmRowOffset = 0;
    int64_t ubOffset = 0;
    int32_t rowBlockSize = 0;
    uint16_t inputColAlign = BLOCK_BYTE_32 / sizeof(T);
    for (int32_t rowIdx = 0; rowIdx < blockRow; rowIdx++) {
        int64_t tmpBlock = nowRowBlock + rowIdx;
        if (tmpBlock % singleBatchRowBlockLoopNum_ == singleBatchRowBlockLoopNum_ - 1) {
            rowBlockSize = tailBlockSizeRow_;
        } else {
            rowBlockSize = blockSizeRow_;
        }
        for (int32_t colIdx = 0; colIdx < blockCol; colIdx++) {
            gmOffset = baseXGmOffset + gmRowOffset + colIdx * blockSizeCol_;

            int32_t colBlockSize = colIdx == blockCol - 1 ? blockColNum - colIdx * blockSizeCol_ : blockSizeCol_;
            DataCopyExtParams copyParams = {
                static_cast<uint16_t>(rowBlockSize), static_cast<uint32_t>(colBlockSize * sizeof(T)),
                static_cast<uint32_t>((colNum_ - colBlockSize) * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad<T, PaddingMode::Compact>(inLocal[ubOffset], xGm_[gmOffset], copyParams, padParams);
            int64_t blockTotalNum = rowBlockSize * colBlockSize;
            ubOffset = ubOffset + (blockTotalNum + inputColAlign - 1) / inputColAlign * inputColAlign;
        }
        gmRowOffset = gmRowOffset + rowBlockSize * colNum_;
    }
    inQueue_.EnQue(inLocal);
}

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::ComputeVF(
    int64_t rowNum, int64_t colNum, __ubuf__ T* xAddr, __ubuf__ uint8_t* scaleOutAddr,
    __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* yOutAddr)
{
    constexpr uint32_t vfLen = platform::GetVRegSize() / sizeof(T);     // 寄存器单次能处理的长度
    constexpr uint32_t vfNum = platform::GetVRegSize() / sizeof(float); // cast到FP32后单个寄存器中的元素个数
    uint32_t xTotalNum = rowNum * colNum;
    uint16_t inputVfLoop = (xTotalNum + vfLen - 1) / vfLen;
    uint16_t vfLoop = (xTotalNum + vfNum - 1) / vfNum;
    uint32_t inputNum = xTotalNum;
    uint32_t outputNum = xTotalNum;
    uint32_t scaleNum = 1;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> xReg;
        MicroAPI::RegTensor<uint16_t> xTmpFP16;
        MicroAPI::RegTensor<bfloat16_t> xTmpBF16;
        MicroAPI::RegTensor<uint16_t> expMaskBF16;
        MicroAPI::RegTensor<uint16_t> expMaskFP16;
        MicroAPI::RegTensor<uint16_t> xTmpExpBF16;
        MicroAPI::RegTensor<uint16_t> mxScaleB16;
        MicroAPI::RegTensor<uint8_t> mxScaleB8;
        MicroAPI::RegTensor<uint16_t> reversedShareExp;
        MicroAPI::RegTensor<uint16_t> yMaxExp;
        MicroAPI::RegTensor<uint16_t> nanE8M0;
        MicroAPI::RegTensor<uint16_t> biasE8M0;
        MicroAPI::RegTensor<uint16_t> zero;
        MicroAPI::RegTensor<uint16_t> nanBF16;
        MicroAPI::RegTensor<uint16_t> specialExp;
        MicroAPI::RegTensor<uint16_t> expMaxRegTensor;

        MicroAPI::MaskReg preg0;
        MicroAPI::MaskReg infNanDataMask;
        MicroAPI::MaskReg maskAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskAll32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskVL32 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::VL32>();
        MicroAPI::MaskReg infMask;
        MicroAPI::MaskReg zeroMask;
        MicroAPI::MaskReg invalidDataMask;

        MicroAPI::Duplicate(expMaskBF16, INF_FOR_BF16);
        MicroAPI::Duplicate(expMaskFP16, INF_FOR_FP16);
        MicroAPI::Duplicate(yMaxExp, dtypeYMaxExp_);
        MicroAPI::Duplicate(nanE8M0, NAN_FOR_FP8_E8M0);
        MicroAPI::Duplicate(biasE8M0, BF16_EXP_BIAS);
        MicroAPI::Duplicate(zero, 0);
        MicroAPI::Duplicate(nanBF16, NAN_CUSTOMIZATION);
        MicroAPI::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);
        MicroAPI::Duplicate(expMaxRegTensor, 0);

        // comput Max(x)
        for (uint16_t i = 0; i < inputVfLoop; i++) {
            preg0 = MicroAPI::UpdateMask<T>(inputNum);
            MicroAPI::DataCopy(xReg, xAddr + i * vfLen);

            if constexpr (IsSameType<T, half>::value) {
                // 提取指数位
                MicroAPI::And(xTmpFP16, (MicroAPI::RegTensor<uint16_t>&)xReg, expMaskFP16, preg0);
                // 比较INF/NAN数据
                MicroAPI::Compare<uint16_t, CMPMODE::NE>(infNanDataMask, xTmpFP16, expMaskFP16, preg0);
                // 原始数据转成bf16
                MicroAPI::Cast<bfloat16_t, T, castTraitHalf2BF16>(xTmpBF16, xReg, preg0);
                // 提取指数位
                MicroAPI::And(xTmpExpBF16, (MicroAPI::RegTensor<uint16_t>&)xTmpBF16, expMaskBF16, preg0);
                // 选择数据，INF/NAN数据时设成BF的INF/NAN
                MicroAPI::Select<uint16_t>(xTmpExpBF16, xTmpExpBF16, expMaskBF16, infNanDataMask);
            } else {
                // 提取指数位
                MicroAPI::And(xTmpExpBF16, (MicroAPI::RegTensor<uint16_t>&)xReg, expMaskBF16, preg0);
            }

            MicroAPI::Max<uint16_t, MicroAPI::MaskMergeMode::MERGING>(
                expMaxRegTensor, expMaxRegTensor, (MicroAPI::RegTensor<uint16_t>&)xTmpExpBF16, preg0);
        }

        // comput2 scale
        MicroAPI::ReduceMax<uint16_t>(expMaxRegTensor, expMaxRegTensor, maskAll16);
        MicroAPI::Duplicate(expMaxRegTensor, expMaxRegTensor, maskAll16);

        // inf/nan值单独处理，结果为E8M0的nan
        MicroAPI::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxRegTensor, expMaskBF16, maskAll16);
        // 0值单独处理，结果为0
        MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxRegTensor, zero, maskAll16);
        // 指数位不足被量化类型的ele_max时，为subnormal场景，结果为0
        MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMaxRegTensor, yMaxExp, maskAll16);
        MicroAPI::Select<uint16_t>(expMaxRegTensor, yMaxExp, expMaxRegTensor, invalidDataMask);
        // 指数位减去expMax，按照BF16的格式处理，例：E5M2的expMax为15，即需要减去0 00001111 0000000
        MicroAPI::Sub(expMaxRegTensor, expMaxRegTensor, yMaxExp, maskAll16);
        // 右移7位，BF16的指数位移到了末8位
        MicroAPI::ShiftRights(mxScaleB16, expMaxRegTensor, SHR_NUM_FOR_BF16, maskAll16);
        MicroAPI::Select<uint16_t>(mxScaleB16, mxScaleB16, nanE8M0, infMask);
        MicroAPI::Select<uint16_t>(mxScaleB16, mxScaleB16, zero, zeroMask);
        MicroAPI::Pack<uint8_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(mxScaleB8, mxScaleB16);
        MicroAPI::DataCopy<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(scaleOutAddr, mxScaleB8, 32, maskVL32);

        // compute  1/scale
        // 只有在E1M2时，yMaxExp=0，xTmp0ExpBF16可能会等于biasE8M0
        MicroAPI::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, expMaxRegTensor, biasE8M0, maskAll16);
        MicroAPI::Sub(reversedShareExp, biasE8M0, expMaxRegTensor, maskAll16);
        MicroAPI::Select<uint16_t>(reversedShareExp, reversedShareExp, nanBF16, infMask);
        MicroAPI::Select<uint16_t>(reversedShareExp, reversedShareExp, zero, zeroMask);
        MicroAPI::Select<uint16_t>(reversedShareExp, specialExp, reversedShareExp, invalidDataMask);

        // 一个block搬运一个1/scale出去，计算的时候再broadcast
        MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(
            mxScaleReciprocalAddr, reversedShareExp, maskAll16);
        // compute y
        if constexpr (IsSameType<U, fp4x2_e2m1_t>::value || IsSameType<U, fp4x2_e1m2_t>::value) {
            // 算Y1是交织处理
            ComputeY1ToFP4(vfLoop, vfNum, outputNum, xAddr, mxScaleReciprocalAddr, yOutAddr);

        } else {
            ComputeY1ToFP8(vfLoop, vfNum, outputNum, xAddr, mxScaleReciprocalAddr, yOutAddr);
        }
    }
}

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::ComputeY1ToFP4(
    uint16_t vfLoop, uint16_t vfNum, uint32_t outputNum, __ubuf__ T* xAddr, __ubuf__ uint16_t* mxScaleReciprocalAddr,
    __ubuf__ uint8_t* yOutAddr)
{
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<bfloat16_t> x0BF16;
        MicroAPI::RegTensor<U> yZeroFP4;
        MicroAPI::RegTensor<T> yReg1;
        MicroAPI::RegTensor<float> yReg2;
        MicroAPI::RegTensor<uint16_t> scaleForMulFP16;
        MicroAPI::RegTensor<float> scaleForMulFP32;

        MicroAPI::MaskReg yMaskReg;
        MicroAPI::MaskReg maskFp4;
        MicroAPI::MaskReg tmpMaskFp4;

        MicroAPI::MaskReg maskNone = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALLF>();
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskVLhalf = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::VL64>();

        MicroAPI::DataCopy<uint16_t, MicroAPI::LoadDist::DIST_BRC_B16>(scaleForMulFP16, mxScaleReciprocalAddr);
        MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32Zero>(
            scaleForMulFP32, (MicroAPI::RegTensor<bfloat16_t>&)scaleForMulFP16, maskAll);

        if constexpr (IsSameType<T, half>::value) {
            // compute y
            for (uint16_t i = 0; i < vfLoop; i++) {
                yMaskReg = MicroAPI::UpdateMask<float>(outputNum);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(yReg1, xAddr + i * vfNum);
                MicroAPI::Cast<float, T, castTraitXdtypetoFp32Zero>(yReg2, yReg1, yMaskReg);
                MicroAPI::Mul(yReg2, yReg2, scaleForMulFP32, yMaskReg);
                ComputeFP4FromHalf(yReg2);

                MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                    (MicroAPI::RegTensor<bfloat16_t>&)x0BF16, yReg2, yMaskReg);
                MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                    (MicroAPI::RegTensor<uint16_t>&)x0BF16, (MicroAPI::RegTensor<uint32_t>&)x0BF16);

                MicroAPI::Cast<U, bfloat16_t, castTraitBF16toFp4>(
                    yZeroFP4, (MicroAPI::RegTensor<bfloat16_t>&)x0BF16, maskVLhalf);
                // 两个fp4转一个fp8，用mask 0交织，取yMask的前一半数求fp的mask
                MicroAPI::MaskDeInterleave<float>(maskFp4, tmpMaskFp4, yMaskReg, maskNone);
                // 64个pf4作为32个unit8搬出
                MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    yOutAddr + i * vfNum / 2, (MicroAPI::RegTensor<uint8_t>&)yZeroFP4, maskFp4);
            }
        } else {
            // compute y
            for (uint16_t i = 0; i < vfLoop; i++) {
                yMaskReg = MicroAPI::UpdateMask<float>(outputNum);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_NORM>(yReg1, xAddr + i * vfNum);
                MicroAPI::Mul(yReg1, yReg1, (MicroAPI::RegTensor<T>&)scaleForMulFP16, maskVLhalf);
                MicroAPI::Cast<U, bfloat16_t, castTraitBF16toFp4>(
                    yZeroFP4, (MicroAPI::RegTensor<bfloat16_t>&)yReg1, maskVLhalf);
                // 两个fp4转一个fp8，用mask 0交织，取yMask的前一半数求fp的mask
                MicroAPI::MaskDeInterleave<float>(maskFp4, tmpMaskFp4, yMaskReg, maskNone);
                // 64个pf4作为32个unit8搬出
                MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    yOutAddr + i * vfNum / 2, (MicroAPI::RegTensor<uint8_t>&)yZeroFP4, maskFp4);
            }
        }
    }
    return;
}

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::ComputeY1ToFP8(
    uint16_t vfLoop, uint16_t vfNum, uint32_t outputNum, __ubuf__ T* xAddr, __ubuf__ uint16_t* mxScaleReciprocalAddr,
    __ubuf__ uint8_t* yOutAddr)
{
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<bfloat16_t> x0BF16;
        MicroAPI::RegTensor<U> yZeroFP4;
        MicroAPI::RegTensor<T> yReg1;
        MicroAPI::RegTensor<float> yReg2;
        MicroAPI::RegTensor<U> yRegFP8;
        MicroAPI::RegTensor<uint16_t> scaleForMulFP16;
        MicroAPI::RegTensor<float> scaleForMulFP32;

        MicroAPI::MaskReg yMaskReg;
        MicroAPI::MaskReg maskFp4;
        MicroAPI::MaskReg tmpMaskFp4;
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();

        MicroAPI::DataCopy<uint16_t, MicroAPI::LoadDist::DIST_BRC_B16>(scaleForMulFP16, mxScaleReciprocalAddr);
        MicroAPI::Cast<float, bfloat16_t, castTraitXdtypetoFp32Zero>(
            scaleForMulFP32, (MicroAPI::RegTensor<bfloat16_t>&)scaleForMulFP16, maskAll);
        if constexpr (IsSameType<T, half>::value) {
            for (uint16_t i = 0; i < vfLoop; i++) {
                yMaskReg = MicroAPI::UpdateMask<float>(outputNum);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(yReg1, xAddr + i * vfNum);
                MicroAPI::Cast<float, T, castTraitXdtypetoFp32Zero>(yReg2, yReg1, yMaskReg);
                MicroAPI::Mul(yReg2, yReg2, scaleForMulFP32, yMaskReg);
                MicroAPI::Cast<U, float, castTraitFp32toYdtype>(yRegFP8, yReg2, yMaskReg);
                MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    yOutAddr + i * vfNum, (MicroAPI::RegTensor<uint8_t>&)yRegFP8, yMaskReg);
            }
        } else {
            for (uint16_t i = 0; i < vfLoop; i++) {
                yMaskReg = MicroAPI::UpdateMask<float>(outputNum);
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(yReg1, xAddr + i * vfNum);

                MicroAPI::Mul(yReg1, yReg1, (MicroAPI::RegTensor<T>&)scaleForMulFP16, maskAll);
                MicroAPI::Cast<float, T, castTraitXdtypetoFp32Zero>(yReg2, yReg1, yMaskReg);
                MicroAPI::Cast<U, float, castTraitFp32toYdtype>(yRegFP8, yReg2, yMaskReg);
                MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_PACK4_B32>(
                    yOutAddr + i * vfNum, (MicroAPI::RegTensor<uint8_t>&)yRegFP8, yMaskReg);
            }
        }
    }
    return;
}

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::ComputeFP4FromHalf(MicroAPI::RegTensor<float>& Reg)
{
    MicroAPI::MaskReg pregAll32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg zeroMask;
    MicroAPI::MaskReg specialMask;
    MicroAPI::MaskReg negInfMask;

    MicroAPI::RegTensor<int32_t> negZero;
    MicroAPI::RegTensor<int32_t> maxExpFP32;
    MicroAPI::RegTensor<int32_t> exp0FP32;
    MicroAPI::RegTensor<int32_t> exp1FP32;

    MicroAPI::Duplicate(negZero, NEG_ZERO);

    MicroAPI::Compare<int32_t, CMPMODE::EQ>(negInfMask, (MicroAPI::RegTensor<int32_t>&)Reg, negZero, pregAll32);
    if constexpr (IsSameType<U, fp4x2_e1m2_t>::value) {
        MicroAPI::Muls(Reg, Reg, FOUR, pregAll32);
        MicroAPI::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
        MicroAPI::Truncate<float, roundMode>(Reg, Reg, pregAll32);
        MicroAPI::Muls(Reg, Reg, ONE_FOURTH, pregAll32);
    } else {
        // fp4x2_e2m1
        MicroAPI::Duplicate(maxExpFP32, MAX_EXP_FOR_FP32);
        MicroAPI::And(exp0FP32, (MicroAPI::RegTensor<int32_t>&)Reg, maxExpFP32, pregAll32);
        MicroAPI::ShiftRights(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        MicroAPI::Adds(exp0FP32, exp0FP32, FP32_BIAS_NEG, pregAll32);
        MicroAPI::Maxs(exp0FP32, exp0FP32, 0, pregAll32);
        MicroAPI::Adds(exp0FP32, exp0FP32, NEG_ONE, pregAll32);
        MicroAPI::Muls(exp1FP32, exp0FP32, NEG_ONE, pregAll32);
        MicroAPI::Adds(exp1FP32, exp1FP32, FP32_BIAS, pregAll32);
        MicroAPI::ShiftLefts(exp1FP32, exp1FP32, SHR_NUM_FOR_FP32, pregAll32);

        MicroAPI::Mul(Reg, Reg, (MicroAPI::RegTensor<float>&)exp1FP32, pregAll32);
        MicroAPI::Adds(exp0FP32, exp0FP32, FP32_BIAS, pregAll32);
        MicroAPI::ShiftLefts(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        MicroAPI::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
        MicroAPI::Truncate<float, roundMode>(Reg, Reg, pregAll32);
        MicroAPI::Mul(Reg, Reg, (MicroAPI::RegTensor<float>&)exp0FP32, pregAll32);
    }
    MicroAPI::CompareScalar<float, CMPMODE::EQ>(zeroMask, Reg, 0, pregAll32);
    MicroAPI::MaskAnd(zeroMask, specialMask, zeroMask, pregAll32);
    MicroAPI::MaskOr(zeroMask, negInfMask, zeroMask, pregAll32);
    MicroAPI::Select<int32_t>(
        (MicroAPI::RegTensor<int32_t>&)Reg, negZero, (MicroAPI::RegTensor<int32_t>&)Reg, zeroMask);
}

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::Compute(
    int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum, int64_t nowRowBlock)
{
    LocalTensor<T> inLocal = inQueue_.DeQue<T>();
    __local_mem__ T* xLocalAddr = (__local_mem__ T*)inLocal.GetPhyAddr();

    LocalTensor<uint8_t> scaleLocal = scaleQueue_.AllocTensor<uint8_t>();
    __local_mem__ uint8_t* scaleLocalAddr = (__local_mem__ uint8_t*)scaleLocal.GetPhyAddr();

    LocalTensor<uint8_t> outLocal = outQueue_.AllocTensor<uint8_t>();
    __local_mem__ uint8_t* outLocalAddr = (__local_mem__ uint8_t*)outLocal.GetPhyAddr();

    LocalTensor<uint16_t> mxScaleReciprocalLocal = mxScaleReciprocalBuf_.Get<uint16_t>();
    auto mxScaleReciprocalAddr = (__local_mem__ uint16_t*)mxScaleReciprocalLocal.GetPhyAddr();

    int64_t ubOffset = 0;
    int64_t yOffset = 0;
    int32_t inputColAlign = BLOCK_BYTE_32 / sizeof(T);
    int32_t outputColAlign = BLOCK_BYTE_32 / sizeof(uint8_t);

    for (int32_t rowIdx = 0; rowIdx < blockRow; rowIdx++) {
        int64_t tmpBlock = nowRowBlock + rowIdx;
        // 当前block的行数
        int32_t rowBlockSize = 0;
        if (tmpBlock % singleBatchRowBlockLoopNum_ == singleBatchRowBlockLoopNum_ - 1) {
            rowBlockSize = tailBlockSizeRow_;
        } else {
            rowBlockSize = blockSizeRow_;
        }
        for (int32_t colIdx = 0; colIdx < blockCol; colIdx++) {
            int32_t colBlockSize = colIdx == blockCol - 1 ? blockColNum - colIdx * blockSizeCol_ : blockSizeCol_;
            // scale统一搬出32个fp8的相同scale，1/scale搬出一个bf16,统一32字节对齐
            int64_t scaleOffset = (rowIdx * blockCol + colIdx) * 32;
            int64_t scaleReciprocalOffset = (rowIdx * blockCol + colIdx) * 16;
            ComputeVF(
                rowBlockSize, colBlockSize, xLocalAddr + ubOffset, scaleLocalAddr + scaleOffset,
                mxScaleReciprocalAddr + scaleReciprocalOffset, outLocalAddr + yOffset);
            int64_t xTotalNum = rowBlockSize * colBlockSize;
            ubOffset = ubOffset + (xTotalNum + inputColAlign - 1) / inputColAlign * inputColAlign;
            if constexpr ((IsSameType<U, fp8_e4m3fn_t>::value) || (IsSameType<U, fp8_e5m2_t>::value)) {
                yOffset = yOffset + (xTotalNum + outputColAlign - 1) / outputColAlign * outputColAlign;
            } else {
                // 两个fp4合成一个fp8输出，所以要/2
                yOffset = yOffset + (xTotalNum / 2 + outputColAlign - 1) / outputColAlign * outputColAlign;
            }
        }
    }

    inQueue_.FreeTensor(inLocal);
    outQueue_.EnQue(outLocal);
    scaleQueue_.EnQue(scaleLocal);
}

template <typename T, typename U, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode>::CopyOut(
    int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum, int64_t baseXGmOffset,
    int64_t baseScale1Offset, int64_t baseScale2Offset, int64_t nowRowBlock)
{
    LocalTensor<uint8_t> outLocal = outQueue_.DeQue<uint8_t>();
    LocalTensor<uint8_t> scaleLocal = scaleQueue_.DeQue<uint8_t>();
    int32_t outputColAlign = BLOCK_BYTE_32 / sizeof(uint8_t);
    // yGm偏移地址
    int64_t outGmOffset = 0;
    // yUb偏移地址
    int64_t outUbOffset = 0;
    // scaleGm偏移地址
    int64_t scale1GmOffset = 0;
    int64_t scale2GmOffset = 0;
    // scaleUb偏移地址
    int64_t scale1UbOffset = 0;
    int64_t scale2UbOffset = 0;
    int32_t rowBlockSize = 0;
    int64_t outGmRowOffset = 0;
    int64_t outScale1GmRowOffset = 0;
    uint32_t outBlockLen = 0;
    uint32_t dstStride = 0;
    int64_t yOffset = 0;
    for (int32_t rowIdx = 0; rowIdx < blockRow; rowIdx++) {
        int64_t tmpBlock = nowRowBlock + rowIdx;
        if (tmpBlock % singleBatchRowBlockLoopNum_ == singleBatchRowBlockLoopNum_ - 1) {
            rowBlockSize = tailBlockSizeRow_;
        } else {
            rowBlockSize = blockSizeRow_;
        }
        for (int32_t colIdx = 0; colIdx < blockCol; colIdx++) {
            outGmOffset = baseXGmOffset + outGmRowOffset + colIdx * blockSizeCol_;
            scale1UbOffset = (rowIdx * blockCol + colIdx) * 32;
            scale2UbOffset = (rowIdx * blockCol + colIdx) * 32;
            scale1GmOffset = baseScale1Offset + outScale1GmRowOffset + colIdx;
            scale2GmOffset = baseScale2Offset + (rowIdx * colNum_ + colIdx * blockSizeCol_);

            int32_t colBlockSize = colIdx == blockCol - 1 ? blockColNum - colIdx * blockSizeCol_ : blockSizeCol_;

            if constexpr (IsSameType<U, fp4x2_e2m1_t>::value || IsSameType<U, fp4x2_e1m2_t>::value) {
                outBlockLen = colBlockSize / DIGIT_TWO * sizeof(uint8_t);
                dstStride = (colNum_ - colBlockSize) / DIGIT_TWO * sizeof(uint8_t);
                yOffset = outGmOffset / DIGIT_TWO;
            } else {
                outBlockLen = colBlockSize * sizeof(uint8_t);
                dstStride = (colNum_ - colBlockSize) * sizeof(uint8_t);
                yOffset = outGmOffset;
            }

            DataCopyExtParams outCopyParams = {
                static_cast<uint16_t>(rowBlockSize), static_cast<uint32_t>(outBlockLen), 0,
                static_cast<uint32_t>(dstStride), 0};
            DataCopyExtParams scale1CopyParams = {1, static_cast<uint32_t>(1), 0, 0, 0};

            DataCopyExtParams scale2CopyParams = {1, static_cast<uint32_t>(colBlockSize), 0, 0, 0};

            DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[yOffset], outLocal[outUbOffset], outCopyParams);

            for (int32_t i = 0; i < rowBlockSize; i++) {
                int64_t tempScale1Offset = scale1GmOffset + i * colBlockLoopNum_;
                DataCopyPad(mxScale1Gm_[tempScale1Offset], scaleLocal[scale1UbOffset], scale1CopyParams);
            }
            DataCopyPad(mxScale2Gm_[scale2GmOffset], scaleLocal[scale2UbOffset], scale2CopyParams);
            if constexpr ((IsSameType<U, fp8_e4m3fn_t>::value) || (IsSameType<U, fp8_e5m2_t>::value)) {
                outUbOffset =
                    outUbOffset + (rowBlockSize * colBlockSize + outputColAlign - 1) / outputColAlign * outputColAlign;
            } else {
                // 两个fp4合成一个fp8输出，所以要/2
                outUbOffset = outUbOffset +
                              (rowBlockSize * colBlockSize / 2 + outputColAlign - 1) / outputColAlign * outputColAlign;
            }
        }

        outGmRowOffset = outGmRowOffset + rowBlockSize * colNum_;
        outScale1GmRowOffset = outScale1GmRowOffset + rowBlockSize * colBlockLoopNum_;
    }

    outQueue_.FreeTensor(outLocal);
    scaleQueue_.FreeTensor(scaleLocal);
}

} // namespace DynamicBlockMxQuant
#endif // DYNAMIC_BLOCK_MX_QUANT_BASE_H