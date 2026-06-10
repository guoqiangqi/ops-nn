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
 * \file mx_to_block_mx_quant.h
 * \brief MxToBlockMxQuant kernel class: converts MX-format (FP4+mxscale) to Block-MX (FP8+scale1+scale2).
 * \tparam T  Input dtype: fp4x2_e2m1_t, fp4x2_e1m2_t
 * \tparam U  Output dtype: fp8_e5m2_t, fp8_e4m3fn_t
 * \tparam rowMode  Template param: 0=row aligned to 64, 1=not aligned (has tail rows)
 */

#ifndef MX_TO_BLOCK_MX_QUANT_H
#define MX_TO_BLOCK_MX_QUANT_H

#include "mx_to_block_mx_quant_common.h"

namespace MxToBlockMxQuantNs {
using namespace AscendC;

template <typename T, typename U, uint64_t rowMode>
class MxToBlockMxQuant {
public:
    __aicore__ inline MxToBlockMxQuant() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR mxScale, GM_ADDR y,
                                GM_ADDR scale1, GM_ADDR scale2,
                                const MxToBlockMxQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const MxToBlockMxQuantTilingData* tilingData);
    __aicore__ inline void GetGmParams();
    __aicore__ inline void GetUbParams();

    __aicore__ inline void CopyIn(int64_t rowLoopIdx, int64_t colLoopIdx,
                                  int64_t ubFactorRowNum, int64_t ubFactorColNum);
    __aicore__ inline void Compute(int64_t ubFactorRowNum, int64_t ubFactorColNum);
    __aicore__ inline void CopyOut(int64_t rowLoopIdx, int64_t colLoopIdx,
                                   int64_t ubFactorRowNum, int64_t ubFactorColNum);

private:
    TPipe pipe_;
    // Input queues
    TQue<QuePosition::VECIN, DB_BUFFER> inQueueX_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueueMxScale_;
    // Output queues
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueueY_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueueScale1_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueueScale2_;
    // Temporary compute buffer
    TBuf<QuePosition::VECCALC> tmpBuffer_;

    // Global memory tensors
    GlobalTensor<uint8_t> xGm_;
    GlobalTensor<uint8_t> mxScaleGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> scale1Gm_;
    GlobalTensor<uint8_t> scale2Gm_;

    // Tiling parameters
    int64_t totalCoreNum_{0};
    int64_t usedCoreNum_{0};
    int64_t rowTileNum_{0};
    int64_t colTileNum_{0};
    int64_t rowNum_{1};
    int64_t colNum_{1};
    int64_t colNormalBlockNum_{0};
    int64_t colTailLen_{0};
    int64_t rowNormalBlockNum_{0};
    int64_t rowTailLen_{0};
    int64_t maxUbBlockNum_{0};
    int64_t dstType_{0};

    // Core-level parameters
    int64_t coreIdx_{0};
    int64_t coreColIdx_{0};
    int64_t coreRowIdx_{0};
    int64_t xGmOffset_{0};
    int64_t mxScaleGmOffset_{0};
    int64_t yGmOffset_{0};
    int64_t scale1GmOffset_{0};
    int64_t scale2GmOffset_{0};

    // UB factor parameters
    int64_t ubFactorColBlockNum_{0};
    int64_t ubFactorColNum_{0};
    int64_t ubFactorRowNum_{0};
    int64_t ubFactorColLoopNum_{0};
    int64_t ubFactorRowLoopNum_{0};
    int64_t ubFactorColNormalBlockNum_{0};
    int64_t ubFactorColTailBlockNum_{0};
    int64_t ubFactorColNormalLen_{0};
    int64_t ubFactorColTailLen_{0};
    int64_t ubFactorRowNormalNum_{0};
    int64_t ubFactorRowTailNum_{0};
};

// ============================================================================
// Init
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::Init(
    GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
    const MxToBlockMxQuantTilingData* tilingData)
{
    ParseTilingData(tilingData);
    GetGmParams();
    GetUbParams();

    // Buffer sizes per UB block (in bytes)
    // x: SPLIT_M * SPLIT_N * sizeof(FP4) = 64 * 512 * 0.5 = 16384 bytes per block
    // y: SPLIT_M * SPLIT_N * sizeof(FP8) = 64 * 512 * 1 = 32768 bytes per block
    // mxscale: SPLIT_M * MXSCALE_NUM_ALIGN32 * sizeof(FP8_E8M0) = 64 * 32 * 1 = 2048 bytes per block
    // scale1: Ceil(SPLIT_M, 32) * SPLIT_N * sizeof(FP8_E8M0) = 2 * 512 * 1 = 1024 bytes per block
    // scale2: SPLIT_M * MXSCALE_NUM_ALIGN32 * sizeof(FP8_E8M0) = 64 * 32 * 1 = 2048 bytes per block
    // tmpBuffer: SCALE_TMP_SIZE * sizeof(uint16_t) = 256 * 2 = 512 bytes per block

    int64_t xBufSize = maxUbBlockNum_ * SPLIT_M * SPLIT_N / DIGIT_TWO;  // FP4 is 0.5 byte
    int64_t mxScaleBufSize = maxUbBlockNum_ * SPLIT_M * MXSCALE_NUM_ALIGN32;
    int64_t yBufSize = maxUbBlockNum_ * SPLIT_M * SPLIT_N;
    int64_t scale1BufSize = maxUbBlockNum_ * (SPLIT_M / BLOCK_SIZE) * SPLIT_N;
    int64_t scale2BufSize = maxUbBlockNum_ * SPLIT_M * MXSCALE_NUM_ALIGN32;
    int64_t tmpBufSize = maxUbBlockNum_ * SCALE_TMP_SIZE * sizeof(uint16_t);

    pipe_.InitBuffer(inQueueX_, DB_BUFFER, xBufSize);
    pipe_.InitBuffer(inQueueMxScale_, DB_BUFFER, mxScaleBufSize);
    pipe_.InitBuffer(outQueueY_, DB_BUFFER, yBufSize);
    pipe_.InitBuffer(outQueueScale1_, DB_BUFFER, scale1BufSize);
    pipe_.InitBuffer(outQueueScale2_, DB_BUFFER, scale2BufSize);
    pipe_.InitBuffer(tmpBuffer_, tmpBufSize);

    // Set global memory addresses with core offsets
    xGm_.SetGlobalBuffer((__gm__ uint8_t*)x + xGmOffset_);
    mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale + mxScaleGmOffset_);
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + yGmOffset_);
    scale1Gm_.SetGlobalBuffer((__gm__ uint8_t*)scale1 + scale1GmOffset_);
    scale2Gm_.SetGlobalBuffer((__gm__ uint8_t*)scale2 + scale2GmOffset_);
}

// ============================================================================
// ParseTilingData
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::ParseTilingData(
    const MxToBlockMxQuantTilingData* tilingData)
{
    totalCoreNum_ = tilingData->totalCoreNum;
    usedCoreNum_ = tilingData->usedCoreNum;
    rowTileNum_ = tilingData->rowTileNum;
    colTileNum_ = tilingData->colTileNum;
    rowNum_ = tilingData->rowNum;
    colNum_ = tilingData->colNum;
    colNormalBlockNum_ = tilingData->colNormalBlockNum;
    colTailLen_ = tilingData->colTailLen;
    rowNormalBlockNum_ = tilingData->rowNormalBlockNum;
    rowTailLen_ = tilingData->rowTailLen;
    maxUbBlockNum_ = tilingData->maxUbBlockNum;
    dstType_ = tilingData->dstType;
}

// ============================================================================
// GetGmParams
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::GetGmParams()
{
    coreIdx_ = GetBlockIdx();
    coreColIdx_ = coreIdx_ % colTileNum_;
    coreRowIdx_ = coreIdx_ / colTileNum_;

    // x offset: FP4 packed (0.5 byte per element)
    xGmOffset_ = (coreRowIdx_ * rowNormalBlockNum_ * SPLIT_M * colNum_ +
                  coreColIdx_ * colNormalBlockNum_ * SPLIT_N) / DIGIT_TWO;

    // mxscale offset
    int64_t mxScaleColNum = ((colNum_ / BLOCK_SIZE + DIGIT_TWO - 1) / DIGIT_TWO) * DIGIT_TWO;
    mxScaleGmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * SPLIT_M * mxScaleColNum +
                       coreColIdx_ * colNormalBlockNum_ * DIGIT_SIXTEEN;

    // y offset: FP8 (1 byte per element)
    yGmOffset_ = coreRowIdx_ * rowNormalBlockNum_ * SPLIT_M * colNum_ +
                 coreColIdx_ * colNormalBlockNum_ * SPLIT_N;

    // scale1 and scale2 offsets (computed based on output shape layout)
    scale1GmOffset_ = 0; // TODO: compute based on output layout
    scale2GmOffset_ = 0; // TODO: compute based on output layout
}

// ============================================================================
// GetUbParams
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::GetUbParams()
{
    // Column factor: number of SPLIT_N (512) blocks assigned to this core
    if (coreColIdx_ == colTileNum_ - 1) {
        ubFactorColNum_ = colTailLen_;
        ubFactorColBlockNum_ = (colTailLen_ + SPLIT_N - 1) / SPLIT_N;
    } else {
        ubFactorColBlockNum_ = colNormalBlockNum_;
        ubFactorColNum_ = ubFactorColBlockNum_ * SPLIT_N;
    }

    // Row factor: number of SPLIT_M (64) rows assigned to this core
    if (coreRowIdx_ == rowTileNum_ - 1) {
        ubFactorRowNum_ = rowTailLen_;
    } else {
        ubFactorRowNum_ = rowNormalBlockNum_ * SPLIT_M;
    }

    // Intra-core loop counts based on maxUbBlockNum_
    ubFactorColLoopNum_ = (ubFactorColBlockNum_ + maxUbBlockNum_ - 1) / maxUbBlockNum_;
    ubFactorColNormalBlockNum_ = (ubFactorColBlockNum_ + ubFactorColLoopNum_ - 1) / ubFactorColLoopNum_;
    ubFactorColTailBlockNum_ = ubFactorColBlockNum_ -
                               (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalBlockNum_;
    ubFactorColNormalLen_ = ubFactorColNormalBlockNum_ * SPLIT_N;
    ubFactorColTailLen_ = ubFactorColNum_ -
                          (ubFactorColLoopNum_ - DIGIT_ONE) * ubFactorColNormalLen_;

    ubFactorRowNormalNum_ = SPLIT_M; // process one SPLIT_M row block at a time
    ubFactorRowLoopNum_ = (ubFactorRowNum_ + ubFactorRowNormalNum_ - 1) / ubFactorRowNormalNum_;
    ubFactorRowTailNum_ = ubFactorRowNum_ -
                          (ubFactorRowLoopNum_ - DIGIT_ONE) * ubFactorRowNormalNum_;
}

// ============================================================================
// Process
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::Process()
{
    if (coreIdx_ >= usedCoreNum_) {
        return;
    }

    for (int64_t rowLoopIdx = 0; rowLoopIdx < ubFactorRowLoopNum_; rowLoopIdx++) {
        int64_t curRowNum = (rowLoopIdx < ubFactorRowLoopNum_ - 1) ?
                            ubFactorRowNormalNum_ : ubFactorRowTailNum_;
        for (int64_t colLoopIdx = 0; colLoopIdx < ubFactorColLoopNum_; colLoopIdx++) {
            int64_t curColNum = (colLoopIdx < ubFactorColLoopNum_ - 1) ?
                                ubFactorColNormalLen_ : ubFactorColTailLen_;
            CopyIn(rowLoopIdx, colLoopIdx, curRowNum, curColNum);
            Compute(curRowNum, curColNum);
            CopyOut(rowLoopIdx, colLoopIdx, curRowNum, curColNum);
        }
    }
}

// ============================================================================
// CopyIn (stub - implementation to be filled)
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::CopyIn(
    int64_t rowLoopIdx, int64_t colLoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum)
{
    // TODO: implement data copy from GM to UB
    // - Copy x (FP4 packed) from xGm_ to inQueueX_
    // - Copy mxscale (FP8_E8M0) from mxScaleGm_ to inQueueMxScale_
}

// ============================================================================
// Compute (stub - implementation to be filled)
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::Compute(
    int64_t ubFactorRowNum, int64_t ubFactorColNum)
{
    // TODO: implement quantization computation
    // - Dequant FP4 x with mxscale to intermediate value
    // - Requant to FP8 (E5M2 or E4M3FN) with block-level scaling
    // - Produce y, scale1, scale2
}

// ============================================================================
// CopyOut (stub - implementation to be filled)
// ============================================================================
template <typename T, typename U, uint64_t rowMode>
__aicore__ inline void MxToBlockMxQuant<T, U, rowMode>::CopyOut(
    int64_t rowLoopIdx, int64_t colLoopIdx, int64_t ubFactorRowNum, int64_t ubFactorColNum)
{
    // TODO: implement data copy from UB to GM
    // - Copy y (FP8) from outQueueY_ to yGm_
    // - Copy scale1 (FP8_E8M0) from outQueueScale1_ to scale1Gm_
    // - Copy scale2 (FP8_E8M0) from outQueueScale2_ to scale2Gm_
}

} // namespace MxToBlockMxQuantNs

// Expose kernel class at global scope for the entry file
template <typename T, typename U, uint64_t rowMode>
using MxToBlockMxQuant = MxToBlockMxQuantNs::MxToBlockMxQuant<T, U, rowMode>;

#endif // MX_TO_BLOCK_MX_QUANT_H
