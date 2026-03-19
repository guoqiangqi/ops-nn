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
 * \file swiglu_mx_quant_regbase.h
 * \brief Kernel main class for SwigluMxQuant operator (regbase paradigm).
 *
 * Architecture: SwiGLU VF + MxQuant Compute (ComputeMaxExp/ComputeScale/ComputeData).
 * SwiGLU result is stored as BF16 in swigluBuffer_, then MxQuant reads from it.
 * Buffer layout:
 *   inQueue_:          gate+up input (2x size for mode 0, or full 2H for mode 1)
 *   outQueue_:         quantized fp4/fp8 output
 *   mxScaleQueue_:     e8m0 scale output
 *   swigluBuffer_:     SwiGLU BF16 intermediate result (VECCALC)
 *   maxExpBuffer_:     ComputeMaxExp work buffer (VECCALC)
 *   maxhalfScaleBuffer_: halfScale work buffer (VECCALC)
 *   outBuffer_:        DeletePadData work buffer (VECCALC)
 *
 * Reference: DynamicMxQuantTailAxis for FP4, DynamicMxQuantTailAxisFP8 for FP8.
 */

#ifndef SWIGLU_MX_QUANT_REGBASE_H
#define SWIGLU_MX_QUANT_REGBASE_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "swiglu_mx_quant_common.h"
#include "swiglu_mx_quant_swiglu_vf.h"
#include "swiglu_mx_quant_compute.h"
#include "swiglu_mx_quant_post.h"

namespace SwigluMxQuantNs {
using namespace AscendC;

template <typename T, typename U>
class SwigluMxQuantRegbase {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale,
                                 GM_ADDR workspace,
                                 const SwigluMxQuantTilingData* tilingData,
                                 GM_ADDR groupIndex = nullptr);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
                                   int64_t usedFactorDim0, int64_t usedFactorDim1,
                                   int64_t isContainPad);
    __aicore__ inline void CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
                                    int64_t usedFactorDim0, int64_t usedFactorDim1,
                                    int64_t isContainPad);
    template <RoundMode toBf16Mode, RoundMode roundMode>
    __aicore__ inline void Compute(int64_t realUbFactorDim0, int64_t realUbFactorDim1,
                                    int64_t isContainPad);

    __aicore__ inline void ParseTilingData(const SwigluMxQuantTilingData* td);
    __aicore__ inline void ProcessWithGroupIndex();

    // Pipeline objects
    TPipe pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_;
    TQue<QuePosition::VECOUT, DB_BUFFER> mxScaleQueue_;
    TBuf<QuePosition::VECCALC> swigluBuffer_;
    TBuf<QuePosition::VECCALC> maxExpBuffer_;
    TBuf<QuePosition::VECCALC> maxhalfScaleBuffer_;
    TBuf<QuePosition::VECCALC> outBuffer_;

    // GM Tensors
    GlobalTensor<T> xGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;
    GlobalTensor<uint8_t> workspaceGm_;
    GlobalTensor<int32_t> groupIndexGm_;

    // Tiling parameters
    int64_t totalCoreNum_;
    int64_t usedCoreNum_;
    int64_t activateDim_;
    int64_t axis_;
    int64_t dstType_;
    int64_t roundMode_;
    int64_t blockSize_;
    int64_t scaleAlg_;
    int64_t inputHalfDim_;
    int64_t inputFullDim_;
    int64_t preAxisSize_;
    int64_t postAxisSize_;
    int64_t ubFactorRow_;
    int64_t ubFactorCol_;
    int64_t tailUbFactorRow_;
    int64_t tailUbFactorCol_;
    int64_t blockFactor_;
    int64_t tailBlockFactor_;
    int64_t basicBlockRows_;
    int64_t basicBlockCols_;
    int64_t numBasicBlocksRow_;
    int64_t numBasicBlocksCol_;
    int64_t isPad_;
    int64_t tailBlockSize_;
    int64_t tailBasicBlockRows_;
    int64_t tailBasicBlockCols_;
    int64_t blockSizeNumInAxis_;
    int64_t mxScaleSize_;
    int64_t isSplitDim1_;
    int64_t cutNumberForDim1_;
    int64_t dim1EachCoreForSplitDim1_;
    int64_t isTailAxis_;
    int64_t blockIdx_;
    float maxDtypeValue_;
    uint16_t f4Emax_;

    // Derived layout params
    int64_t inputRowBytes_;
    int64_t outputDataRowBytes_;
    int64_t outputScaleRowBytes_;
    int64_t coreDim0RowCount_;
    bool isTailBlock_;
    int64_t currentBlockFactorDim0_;
    int64_t tailDim0StartCoreIdx_;

    // Hardware constants (computed once in Init)
    uint32_t vlForHalfNumber_;     // VECTOR_REG_WIDTH / sizeof(bfloat16_t)
    uint32_t vlForFloat32Number_;  // VECTOR_REG_WIDTH / sizeof(float)
    uint16_t elementAfterReduce_;  // VECTOR_REG_WIDTH / UB_BLOCK_SIZE
    int64_t oneBlockCount_;        // UB_BLOCK_SIZE / sizeof(bfloat16_t)
    int64_t UBBlockSize_;

    // SwiGLU mode params
    int64_t activateLeft_;
    int64_t swigluMode_;
    float clampLimit_;
    float gluAlpha_;
    float gluBias_;

    // Group index support
    int64_t groupSize_;
    int64_t groupMode_;
    int64_t hasGroupIndex_;
    GM_ADDR groupIndexAddr_;

    // cuBLAS dtypeMax bits
    uint32_t dtypeMaxBits_;
};

// ============================================================
// ParseTilingData
// ============================================================
template <typename T, typename U>
__aicore__ inline void SwigluMxQuantRegbase<T, U>::ParseTilingData(
    const SwigluMxQuantTilingData* td)
{
    totalCoreNum_ = td->totalCoreNum;
    usedCoreNum_ = td->usedCoreNum;
    blockFactor_ = td->blockFactor;
    tailBlockFactor_ = td->tailBlockFactor;
    basicBlockRows_ = td->basicBlockRows;
    basicBlockCols_ = td->basicBlockCols;
    numBasicBlocksRow_ = td->numBasicBlocksRow;
    numBasicBlocksCol_ = td->numBasicBlocksCol;
    ubFactorRow_ = td->ubFactorRow;
    ubFactorCol_ = td->ubFactorCol;
    tailUbFactorRow_ = td->tailUbFactorRow;
    tailUbFactorCol_ = td->tailUbFactorCol;
    activateDim_ = td->activateDim;
    axis_ = td->axis;
    dstType_ = td->dstType;
    roundMode_ = td->roundMode;
    scaleAlg_ = td->scaleAlg;
    blockSize_ = td->blockSize;
    inputHalfDim_ = td->inputHalfDim;
    inputFullDim_ = td->inputFullDim;
    preAxisSize_ = td->preAxisSize;
    postAxisSize_ = td->postAxisSize;
    blockSizeNumInAxis_ = td->blockSizeNumInAxis;
    isPad_ = td->isPad;
    tailBlockSize_ = td->tailBlockSize;
    tailBasicBlockRows_ = td->tailBasicBlockRows;
    tailBasicBlockCols_ = td->tailBasicBlockCols;
    mxScaleSize_ = td->mxScaleSize;
    isSplitDim1_ = td->isSplitDim1;
    cutNumberForDim1_ = td->cutNumberForDim1;
    dim1EachCoreForSplitDim1_ = td->dim1EachCoreForSplitDim1;
    isTailAxis_ = td->isTailAxis;
    maxDtypeValue_ = td->maxDtypeValue;
    activateLeft_ = td->activateLeft;
    swigluMode_ = td->swigluMode;
    clampLimit_ = td->clampLimit;
    gluAlpha_ = td->gluAlpha;
    gluBias_ = td->gluBias;
    groupSize_ = td->groupSize;
    groupMode_ = td->groupMode;
    hasGroupIndex_ = td->hasGroupIndex;
}

// ============================================================
// Init
// ============================================================
template <typename T, typename U>
__aicore__ inline void SwigluMxQuantRegbase<T, U>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR mxScale,
    GM_ADDR workspace,
    const SwigluMxQuantTilingData* tilingData,
    GM_ADDR groupIndex)
{
    blockIdx_ = GetBlockIdx();
    ParseTilingData(tilingData);
    groupIndexAddr_ = groupIndex;

    // Set f4Emax based on dstType
    if (dstType_ == DST_TYPE_FP4_E2M1) {
        f4Emax_ = FP4_E2M1_BF16_MAX_EXP;
    } else if (dstType_ == DST_TYPE_FP4_E1M2) {
        f4Emax_ = FP4_E1M2_MAX_EXP;
    } else if (dstType_ == DST_TYPE_FP8_E4M3FN) {
        f4Emax_ = FP8_E4M3_MAX_EXP;
    } else {
        f4Emax_ = FP8_E5M2_MAX_EXP;
    }

    // cuBLAS inv_dtype_max
    dtypeMaxBits_ = (dstType_ == DST_TYPE_FP8_E4M3FN) ? FP8_E4M3_MAX : FP8_E5M2_MAX;

    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    // Hardware constants
    UBBlockSize_ = Ops::Base::GetUbBlockSize();
    vlForHalfNumber_ = Ops::Base::GetVRegSize() / sizeof(bfloat16_t);
    vlForFloat32Number_ = Ops::Base::GetVRegSize() / sizeof(float);
    elementAfterReduce_ = static_cast<uint16_t>(Ops::Base::GetVRegSize() / UBBlockSize_);
    oneBlockCount_ = UBBlockSize_ / sizeof(bfloat16_t);

    // Derived layout params
    inputRowBytes_ = inputFullDim_ * static_cast<int64_t>(sizeof(T));
    constexpr bool isFp4 = IsSame<U, int4b_t>::value;
    outputDataRowBytes_ = isFp4 ? (inputHalfDim_ / DIGIT_TWO) : inputHalfDim_;
    outputScaleRowBytes_ = blockSizeNumInAxis_;
    coreDim0RowCount_ = ubFactorRow_ * blockFactor_;

    // GM setup
    xGm_.SetGlobalBuffer((__gm__ T*)(x) +
        blockIdx_ * coreDim0RowCount_ * (inputRowBytes_ / static_cast<int64_t>(sizeof(T))));
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y) +
        blockIdx_ * coreDim0RowCount_ * outputDataRowBytes_);
    mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale) +
        blockIdx_ * coreDim0RowCount_ * outputScaleRowBytes_);
    workspaceGm_.SetGlobalBuffer((__gm__ uint8_t*)(workspace) +
        blockIdx_ * coreDim0RowCount_ * outputScaleRowBytes_);

    if (hasGroupIndex_ && groupIndexAddr_ != nullptr) {
        groupIndexGm_.SetGlobalBuffer((__gm__ int32_t*)(groupIndexAddr_));
    }

    isTailBlock_ = (blockIdx_ == usedCoreNum_ - 1);
    currentBlockFactorDim0_ = blockFactor_;
    tailDim0StartCoreIdx_ = usedCoreNum_;

    // Buffer sizing
    int64_t elemsPerUbLoad = ubFactorRow_ * ubFactorCol_ * blockSize_;
    int64_t totalScales = ubFactorRow_ * ubFactorCol_;

    // inQueue: gate + up (2x for mode 0)
    int64_t inputBufSize = elemsPerUbLoad * static_cast<int64_t>(sizeof(T));
    inputBufSize = (inputBufSize + UBBlockSize_ - 1) / UBBlockSize_ * UBBlockSize_;
    pipe_.InitBuffer(inQueue_, DB_BUFFER, 2 * inputBufSize);

    // outQueue: FP4 = elems/2, FP8 = elems
    int64_t outputBufSize;
    if constexpr (isFp4) {
        outputBufSize = elemsPerUbLoad / DIGIT_TWO;
        outputBufSize = (outputBufSize + vlForHalfNumber_ - 1) / vlForHalfNumber_ * vlForHalfNumber_;
    } else {
        outputBufSize = elemsPerUbLoad;
        outputBufSize = (outputBufSize + UBBlockSize_ - 1) / UBBlockSize_ * UBBlockSize_;
    }
    pipe_.InitBuffer(outQueue_, DB_BUFFER, outputBufSize);

    // mxScaleQueue: totalScales scale values, aligned to UBBlockSize
    int64_t scaleBufSize = (totalScales + UBBlockSize_ - 1) / UBBlockSize_ * UBBlockSize_;
    pipe_.InitBuffer(mxScaleQueue_, DB_BUFFER, scaleBufSize);

    // swigluBuffer: BF16 intermediate result
    int64_t swigluBufSize = elemsPerUbLoad * static_cast<int64_t>(sizeof(bfloat16_t));
    swigluBufSize = (swigluBufSize + UBBlockSize_ - 1) / UBBlockSize_ * UBBlockSize_;
    pipe_.InitBuffer(swigluBuffer_, swigluBufSize);

    // maxExpBuffer: for ComputeMaxExp output
    int64_t maxExpBufSize = (totalScales * static_cast<int64_t>(sizeof(bfloat16_t)) + UBBlockSize_ - 1) /
                            UBBlockSize_ * UBBlockSize_;
    pipe_.InitBuffer(maxExpBuffer_, maxExpBufSize);

    // maxhalfScaleBuffer: for ComputeScale halfScale output
    int64_t halfScaleBufSize = (totalScales * static_cast<int64_t>(sizeof(bfloat16_t)) + UBBlockSize_ - 1) /
                               UBBlockSize_ * UBBlockSize_;
    pipe_.InitBuffer(maxhalfScaleBuffer_, halfScaleBufSize);

    // outBuffer: for DeletePadData (same size as outQueue)
    pipe_.InitBuffer(outBuffer_, outputBufSize);
}

// ============================================================
// Process
// ============================================================
template <typename T, typename U>
__aicore__ inline void SwigluMxQuantRegbase<T, U>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    if (hasGroupIndex_) {
        ProcessWithGroupIndex();
        return;
    }

    int64_t loopDim0 = isTailBlock_ ? tailBlockFactor_ : blockFactor_;
    int64_t blockFactorDim1 = (blockSizeNumInAxis_ + ubFactorCol_ - 1) / ubFactorCol_;
    int64_t tailUbDim1 = blockSizeNumInAxis_ - (blockFactorDim1 - 1) * ubFactorCol_;

    for (int64_t dim0Idx = 0; dim0Idx < loopDim0; dim0Idx++) {
        int64_t usedDim0;
        if (dim0Idx == loopDim0 - 1 && isTailBlock_) {
            usedDim0 = tailUbFactorRow_;
        } else {
            usedDim0 = ubFactorRow_;
        }
        if (usedDim0 <= 0) {
            continue;
        }

        for (int64_t dim1Idx = 0; dim1Idx < blockFactorDim1 - 1; dim1Idx++) {
            CopyIn(dim0Idx, dim1Idx, usedDim0, ubFactorCol_, 0);
            if (roundMode_ == MODE_RINT) {
                Compute<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(usedDim0, ubFactorCol_, 0);
            } else if (roundMode_ == MODE_ROUND) {
                Compute<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(usedDim0, ubFactorCol_, 0);
            } else if (roundMode_ == MODE_FLOOR) {
                Compute<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(usedDim0, ubFactorCol_, 0);
            }
            CopyOut(dim0Idx, dim1Idx, usedDim0, ubFactorCol_, 0);
        }

        int64_t lastDim1Idx = blockFactorDim1 - 1;
        CopyIn(dim0Idx, lastDim1Idx, usedDim0, tailUbDim1, isPad_);
        if (roundMode_ == MODE_RINT) {
            Compute<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(usedDim0, tailUbDim1, isPad_);
        } else if (roundMode_ == MODE_ROUND) {
            Compute<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(usedDim0, tailUbDim1, isPad_);
        } else if (roundMode_ == MODE_FLOOR) {
            Compute<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(usedDim0, tailUbDim1, isPad_);
        }
        CopyOut(dim0Idx, lastDim1Idx, usedDim0, tailUbDim1, isPad_);
    }
}

// ============================================================
// ProcessWithGroupIndex
// ============================================================
template <typename T, typename U>
__aicore__ inline void SwigluMxQuantRegbase<T, U>::ProcessWithGroupIndex()
{
    int64_t blockFactorDim1 = (blockSizeNumInAxis_ + ubFactorCol_ - 1) / ubFactorCol_;
    int64_t tailUbDim1 = blockSizeNumInAxis_ - (blockFactorDim1 - 1) * ubFactorCol_;

    int64_t groupRowStart = 0;
    int64_t scaleRowOffset = 0;

    for (int64_t gIdx = 0; gIdx < groupSize_; gIdx++) {
        int64_t groupRowEnd;
        if (groupMode_ == 0) {
            int64_t groupRowCount = static_cast<int64_t>(groupIndexGm_.GetValue(gIdx));
            groupRowEnd = groupRowStart + groupRowCount;
        } else {
            groupRowEnd = static_cast<int64_t>(groupIndexGm_.GetValue(gIdx));
        }

        int64_t groupRows = groupRowEnd - groupRowStart;
        if (groupRows <= 0) {
            groupRowStart = groupRowEnd;
            continue;
        }

        int64_t groupBatches = (groupRows + ubFactorRow_ - 1) / ubFactorRow_;

        for (int64_t batchIdx = 0; batchIdx < groupBatches; batchIdx++) {
            int64_t batchRowStart = groupRowStart + batchIdx * ubFactorRow_;
            int64_t usedDim0 = ubFactorRow_;
            if (batchIdx == groupBatches - 1) {
                int64_t remainRows = groupRows - batchIdx * ubFactorRow_;
                if (remainRows < ubFactorRow_) {
                    usedDim0 = remainRows;
                }
            }
            if (usedDim0 <= 0) {
                continue;
            }

            for (int64_t dim1Idx = 0; dim1Idx < blockFactorDim1; dim1Idx++) {
                int64_t usedDim1 = (dim1Idx == blockFactorDim1 - 1) ? tailUbDim1 : ubFactorCol_;
                int64_t containPad = (dim1Idx == blockFactorDim1 - 1) ? isPad_ : 0;

                // === CopyIn with absolute offsets ===
                {
                    LocalTensor<T> inLocal = inQueue_.template AllocTensor<T>();

                    int64_t gateColStart = dim1Idx * ubFactorCol_ * blockSize_;
                    int64_t gmGateOffset = batchRowStart * inputFullDim_ + gateColStart;
                    int64_t gmUpOffset = gmGateOffset + inputHalfDim_;

                    int64_t blockLen = usedDim1 * blockSize_ * static_cast<int64_t>(sizeof(T));
                    int64_t tailDataCount = (usedDim1 - 1) * blockSize_ + tailBlockSize_;

                    DataCopyExtParams gateParams = {0, 0, 0, 0, 0};
                    DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};

                    gateParams.blockCount = static_cast<uint16_t>(usedDim0);
                    if (containPad == 1) {
                        gateParams.blockLen = static_cast<uint32_t>(tailDataCount * static_cast<int64_t>(sizeof(T)));
                        padParams.isPad = true;
                        padParams.leftPadding = 0;
                        if (tailBlockSize_ > oneBlockCount_) {
                            padParams.rightPadding = static_cast<uint16_t>(oneBlockCount_ - (tailBlockSize_ - oneBlockCount_));
                        } else {
                            padParams.rightPadding = static_cast<uint16_t>(oneBlockCount_);
                        }
                        padParams.paddingValue = static_cast<T>(0);
                    } else {
                        gateParams.blockLen = static_cast<uint32_t>(blockLen);
                    }

                    int64_t srcStrideBytes = inputRowBytes_ - gateParams.blockLen;
                    gateParams.srcStride = static_cast<uint32_t>(srcStrideBytes);
                    gateParams.dstStride = 0;

                    if (swigluMode_ == 0) {
                        DataCopyPad<T, PaddingMode::Compact>(inLocal, xGm_[gmGateOffset], gateParams, padParams);
                        int64_t gateElemsPerRow = usedDim1 * blockSize_;
                        int64_t halfElems = usedDim0 * gateElemsPerRow;
                        int64_t halfBytes = halfElems * static_cast<int64_t>(sizeof(T));
                        halfBytes = (halfBytes + UBBlockSize_ - 1) / UBBlockSize_ * UBBlockSize_;
                        int64_t halfElemsAligned = halfBytes / static_cast<int64_t>(sizeof(T));
                        DataCopyPad<T, PaddingMode::Compact>(inLocal[halfElemsAligned], xGm_[gmUpOffset], gateParams, padParams);
                    } else {
                        int64_t fullBlockLen = usedDim1 * blockSize_ * DIGIT_TWO * static_cast<int64_t>(sizeof(T));
                        DataCopyExtParams fullParams = {0, 0, 0, 0, 0};
                        DataCopyPadExtParams<T> fullPadParams = {false, 0, 0, static_cast<T>(0)};
                        fullParams.blockCount = static_cast<uint16_t>(usedDim0);
                        fullParams.blockLen = static_cast<uint32_t>(fullBlockLen);
                        fullParams.srcStride = static_cast<uint32_t>(inputRowBytes_ - fullBlockLen);
                        fullParams.dstStride = 0;
                        int64_t gmFullOffset = batchRowStart * inputFullDim_ +
                                               dim1Idx * ubFactorCol_ * blockSize_ * DIGIT_TWO;
                        DataCopyPad<T, PaddingMode::Compact>(inLocal, xGm_[gmFullOffset], fullParams, fullPadParams);
                    }

                    inQueue_.EnQue(inLocal);
                }

                // === Compute ===
                if (roundMode_ == MODE_RINT) {
                    Compute<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(usedDim0, usedDim1, containPad);
                } else if (roundMode_ == MODE_ROUND) {
                    Compute<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(usedDim0, usedDim1, containPad);
                } else if (roundMode_ == MODE_FLOOR) {
                    Compute<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(usedDim0, usedDim1, containPad);
                }

                // === CopyOut with absolute offsets ===
                {
                    LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.template DeQue<uint8_t>();
                    int64_t scaleColStart = dim1Idx * ubFactorCol_;
                    int64_t scaleGmOffset = (scaleRowOffset + batchIdx * ubFactorRow_) * outputScaleRowBytes_ + scaleColStart;

                    bool isOddScale = (blockSizeNumInAxis_ % DIGIT_TWO != 0);
                    auto& scaleGm = isOddScale ? workspaceGm_ : mxScaleGm_;

                    constexpr int64_t MIN_BLK = 32;
                    int64_t totalScaleBytes = usedDim0 * usedDim1;

                    if (usedDim1 == outputScaleRowBytes_ && totalScaleBytes >= MIN_BLK) {
                        DataCopyExtParams scaleCopyParams = {0, 0, 0, 0, 0};
                        scaleCopyParams.blockCount = 1;
                        scaleCopyParams.blockLen = static_cast<uint32_t>(totalScaleBytes);
                        scaleCopyParams.srcStride = 0;
                        scaleCopyParams.dstStride = 0;
                        DataCopyPad<uint8_t, PaddingMode::Compact>(scaleGm[scaleGmOffset], mxScaleLocal, scaleCopyParams);
                    } else {
                        int64_t copyLen = (usedDim1 < MIN_BLK) ? MIN_BLK : usedDim1;
                        for (int64_t row = 0; row < usedDim0; row++) {
                            int64_t ubOff = row * usedDim1;
                            int64_t gmOff = scaleGmOffset + row * outputScaleRowBytes_;
                            DataCopyExtParams scaleCopyParams = {0, 0, 0, 0, 0};
                            scaleCopyParams.blockCount = 1;
                            scaleCopyParams.blockLen = static_cast<uint32_t>(copyLen);
                            scaleCopyParams.srcStride = 0;
                            scaleCopyParams.dstStride = 0;
                            DataCopyPad<uint8_t, PaddingMode::Compact>(scaleGm[gmOff], mxScaleLocal[ubOff], scaleCopyParams);
                        }
                    }
                    mxScaleQueue_.FreeTensor(mxScaleLocal);

                    LocalTensor<uint8_t> outLocal = outQueue_.template DeQue<uint8_t>();
                    int64_t dataColStart = dim1Idx * ubFactorCol_ * blockSize_;
                    int64_t dataBlockLen;
                    if (containPad == 1) {
                        int64_t tailDataCount = (usedDim1 - 1) * blockSize_ + tailBlockSize_;
                        dataBlockLen = (IsSame<U, int4b_t>::value) ? tailDataCount / DIGIT_TWO : tailDataCount;
                    } else {
                        int64_t fullDataCount = usedDim1 * blockSize_;
                        dataBlockLen = (IsSame<U, int4b_t>::value) ? fullDataCount / DIGIT_TWO : fullDataCount;
                    }

                    int64_t dataGmOffset;
                    if (IsSame<U, int4b_t>::value) {
                        dataGmOffset = batchRowStart * outputDataRowBytes_ + dataColStart / DIGIT_TWO;
                    } else {
                        dataGmOffset = batchRowStart * outputDataRowBytes_ + dataColStart;
                    }

                    DataCopyExtParams dataCopyParams = {0, 0, 0, 0, 0};
                    dataCopyParams.blockCount = static_cast<uint16_t>(usedDim0);
                    dataCopyParams.blockLen = static_cast<uint32_t>(dataBlockLen);
                    dataCopyParams.srcStride = 0;
                    dataCopyParams.dstStride = static_cast<uint32_t>(outputDataRowBytes_ - dataBlockLen);
                    DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[dataGmOffset], outLocal, dataCopyParams);
                    outQueue_.FreeTensor(outLocal);
                }
            }
        }

        scaleRowOffset += groupRows;
        groupRowStart = groupRowEnd;
    }
}

// ============================================================
// CopyIn
// ============================================================
template <typename T, typename U>
__aicore__ inline void SwigluMxQuantRegbase<T, U>::CopyIn(
    int64_t dim0LoopIdx, int64_t dim1LoopIdx,
    int64_t usedFactorDim0, int64_t usedFactorDim1,
    int64_t isContainPad)
{
    LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();

    int64_t gateColStart = dim1LoopIdx * ubFactorCol_ * blockSize_;
    int64_t gateRowStart = dim0LoopIdx * ubFactorRow_;
    int64_t gmGateOffset = gateRowStart * inputFullDim_ + gateColStart;
    int64_t gmUpOffset = gmGateOffset + inputHalfDim_;

    int64_t blockLen = usedFactorDim1 * blockSize_ * static_cast<int64_t>(sizeof(T));
    int64_t tailDataCount = (usedFactorDim1 - 1) * blockSize_ + tailBlockSize_;

    DataCopyExtParams gateParams = {0, 0, 0, 0, 0};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};

    gateParams.blockCount = static_cast<uint16_t>(usedFactorDim0);
    if (isContainPad == 1) {
        gateParams.blockLen = static_cast<uint32_t>(tailDataCount * static_cast<int64_t>(sizeof(T)));
        padParams.isPad = true;
        padParams.leftPadding = 0;
        if (tailBlockSize_ > oneBlockCount_) {
            padParams.rightPadding = static_cast<uint16_t>(oneBlockCount_ - (tailBlockSize_ - oneBlockCount_));
        } else {
            padParams.rightPadding = static_cast<uint16_t>(oneBlockCount_);
        }
        padParams.paddingValue = static_cast<T>(0);
    } else {
        gateParams.blockLen = static_cast<uint32_t>(blockLen);
    }

    int64_t srcStrideBytes = inputRowBytes_ - gateParams.blockLen;
    gateParams.srcStride = static_cast<uint32_t>(srcStrideBytes);
    gateParams.dstStride = 0;

    if (swigluMode_ == 0) {
        DataCopyPad<T, PaddingMode::Compact>(inLocal, xGm_[gmGateOffset], gateParams, padParams);
        int64_t gateElemsPerRow = usedFactorDim1 * blockSize_;
        int64_t halfElems = usedFactorDim0 * gateElemsPerRow;
        int64_t halfBytes = halfElems * static_cast<int64_t>(sizeof(T));
        halfBytes = (halfBytes + UBBlockSize_ - 1) / UBBlockSize_ * UBBlockSize_;
        int64_t halfElemsAligned = halfBytes / static_cast<int64_t>(sizeof(T));
        DataCopyPad<T, PaddingMode::Compact>(inLocal[halfElemsAligned], xGm_[gmUpOffset], gateParams, padParams);
    } else {
        int64_t fullBlockLen = usedFactorDim1 * blockSize_ * DIGIT_TWO * static_cast<int64_t>(sizeof(T));
        DataCopyExtParams fullParams = {0, 0, 0, 0, 0};
        DataCopyPadExtParams<T> fullPadParams = {false, 0, 0, static_cast<T>(0)};
        fullParams.blockCount = static_cast<uint16_t>(usedFactorDim0);
        fullParams.blockLen = static_cast<uint32_t>(fullBlockLen);
        fullParams.srcStride = static_cast<uint32_t>(inputRowBytes_ - fullBlockLen);
        fullParams.dstStride = 0;
        int64_t gmFullOffset = dim0LoopIdx * ubFactorRow_ * inputFullDim_ +
                               dim1LoopIdx * ubFactorCol_ * blockSize_ * DIGIT_TWO;
        DataCopyPad<T, PaddingMode::Compact>(inLocal, xGm_[gmFullOffset], fullParams, fullPadParams);
    }

    inQueue_.EnQue(inLocal);
}

// ============================================================
// CopyOut
// ============================================================
template <typename T, typename U>
__aicore__ inline void SwigluMxQuantRegbase<T, U>::CopyOut(
    int64_t dim0LoopIdx, int64_t dim1LoopIdx,
    int64_t usedFactorDim0, int64_t usedFactorDim1,
    int64_t isContainPad)
{
    LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.DeQue<uint8_t>();

    int64_t scaleRowStart = dim0LoopIdx * ubFactorRow_;
    int64_t scaleColStart = dim1LoopIdx * ubFactorCol_;
    int64_t scaleGmOffset = scaleRowStart * outputScaleRowBytes_ + scaleColStart;

    bool isOddScale = (blockSizeNumInAxis_ % DIGIT_TWO != 0);
                    auto& scaleGm = isOddScale ? workspaceGm_ : mxScaleGm_;

    int64_t totalScaleBytes = usedFactorDim0 * usedFactorDim1;
    constexpr int64_t MIN_BLOCK_LEN = 32;

    if (usedFactorDim1 == outputScaleRowBytes_ && totalScaleBytes >= MIN_BLOCK_LEN) {
        DataCopyExtParams scaleCopyParams = {0, 0, 0, 0, 0};
        scaleCopyParams.blockCount = 1;
        scaleCopyParams.blockLen = static_cast<uint32_t>(totalScaleBytes);
        scaleCopyParams.srcStride = 0;
        scaleCopyParams.dstStride = 0;
        DataCopyPad<uint8_t, PaddingMode::Compact>(scaleGm[scaleGmOffset], mxScaleLocal, scaleCopyParams);
    } else {
        int64_t copyLen = (usedFactorDim1 < MIN_BLOCK_LEN) ? MIN_BLOCK_LEN : usedFactorDim1;
        for (int64_t row = 0; row < usedFactorDim0; row++) {
            int64_t ubOffset = row * usedFactorDim1;
            int64_t gmOff = scaleGmOffset + row * outputScaleRowBytes_;
            DataCopyExtParams scaleCopyParams = {0, 0, 0, 0, 0};
            scaleCopyParams.blockCount = 1;
            scaleCopyParams.blockLen = static_cast<uint32_t>(copyLen);
            scaleCopyParams.srcStride = 0;
            scaleCopyParams.dstStride = 0;
            DataCopyPad<uint8_t, PaddingMode::Compact>(scaleGm[gmOff], mxScaleLocal[ubOffset], scaleCopyParams);
        }
    }
    mxScaleQueue_.FreeTensor(mxScaleLocal);

    LocalTensor<uint8_t> outLocal = outQueue_.DeQue<uint8_t>();

    int64_t dataRowStart = dim0LoopIdx * ubFactorRow_;
    int64_t dataColStart = dim1LoopIdx * ubFactorCol_ * blockSize_;

    int64_t dataBlockLen;
    if (isContainPad == 1) {
        int64_t tailDataCount = (usedFactorDim1 - 1) * blockSize_ + tailBlockSize_;
        dataBlockLen = (IsSame<U, int4b_t>::value) ? tailDataCount / DIGIT_TWO : tailDataCount;
    } else {
        int64_t fullDataCount = usedFactorDim1 * blockSize_;
        dataBlockLen = (IsSame<U, int4b_t>::value) ? fullDataCount / DIGIT_TWO : fullDataCount;
    }

    int64_t dataGmOffset;
    if (IsSame<U, int4b_t>::value) {
        dataGmOffset = dataRowStart * outputDataRowBytes_ + dataColStart / DIGIT_TWO;
    } else {
        dataGmOffset = dataRowStart * outputDataRowBytes_ + dataColStart;
    }

    DataCopyExtParams dataCopyParams = {0, 0, 0, 0, 0};
    dataCopyParams.blockCount = static_cast<uint16_t>(usedFactorDim0);
    dataCopyParams.blockLen = static_cast<uint32_t>(dataBlockLen);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = static_cast<uint32_t>(outputDataRowBytes_ - dataBlockLen);
    DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[dataGmOffset], outLocal, dataCopyParams);
    outQueue_.FreeTensor(outLocal);
}

// ============================================================
// Compute (dispatches SwiGLU VF + MxQuant Compute)
// ============================================================
template <typename T, typename U>
template <RoundMode toBf16Mode, RoundMode roundMode>
__aicore__ inline void SwigluMxQuantRegbase<T, U>::Compute(
    int64_t realUbFactorDim0, int64_t realUbFactorDim1,
    int64_t isContainPad)
{
    LocalTensor<T> inLocal = inQueue_.DeQue<T>();
    LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
    LocalTensor<uint16_t> halfScaleLocal = maxhalfScaleBuffer_.Get<uint16_t>();
    LocalTensor<bfloat16_t> swigluLocal = swigluBuffer_.Get<bfloat16_t>();

    uint32_t totalScaleInUB = static_cast<uint32_t>(realUbFactorDim0 * realUbFactorDim1);
    uint32_t totalCountInUB = static_cast<uint32_t>(realUbFactorDim0 * realUbFactorDim1 * blockSize_);

    uint16_t loopNum = static_cast<uint16_t>(
        (totalCountInUB + vlForHalfNumber_ * DIGIT_TWO - 1) / (vlForHalfNumber_ * DIGIT_TWO));
    uint16_t loopNumScale = static_cast<uint16_t>(
        (totalScaleInUB + vlForHalfNumber_ - 1) / vlForHalfNumber_);
    uint16_t loopNumScale4NV = static_cast<uint16_t>(
        (totalScaleInUB + vlForFloat32Number_ - 1) / vlForFloat32Number_);

    // Gate/up addresses in inLocal
    int64_t totalElems = realUbFactorDim0 * realUbFactorDim1 * blockSize_;
    int64_t gateElemsPerRow = realUbFactorDim1 * blockSize_;
    int64_t halfElems = realUbFactorDim0 * gateElemsPerRow;
    int64_t halfBytes = halfElems * static_cast<int64_t>(sizeof(T));
    halfBytes = (halfBytes + UBBlockSize_ - 1) / UBBlockSize_ * UBBlockSize_;
    int64_t halfElemsAligned = halfBytes / static_cast<int64_t>(sizeof(T));

    auto gateAddr = (__ubuf__ T*)inLocal.GetPhyAddr();
    auto upAddr = (__ubuf__ T*)(inLocal.GetPhyAddr() + halfElemsAligned * sizeof(T));
    auto swigluAddr = (__ubuf__ bfloat16_t*)swigluLocal.GetPhyAddr();
    auto maxExpAddr = (__ubuf__ uint16_t*)maxExpLocal.GetPhyAddr();
    auto halfScaleAddr = (__ubuf__ uint16_t*)halfScaleLocal.GetPhyAddr();

    LocalTensor<uint16_t> mxScaleLocal = mxScaleQueue_.AllocTensor<uint16_t>();
    auto mxScaleAddr = (__ubuf__ uint16_t*)mxScaleLocal.GetPhyAddr();

    LocalTensor<int8_t> outLocal = outQueue_.AllocTensor<int8_t>();
    auto outLocalAddr = (__ubuf__ int8_t*)outLocal.GetPhyAddr();

    // VF1: SwiGLU activation
    constexpr bool isFloat16 = IsSame<T, half>::value;
    constexpr bool isBfloat16 = IsSame<T, bfloat16_t>::value;

    if (swigluMode_ == 0) {
        auto actualGate = (activateLeft_ == 0) ? gateAddr : upAddr;
        auto actualUp = (activateLeft_ == 0) ? upAddr : gateAddr;
        SwigluVF<T, isFloat16, isBfloat16>(
            actualGate, actualUp, swigluAddr, static_cast<uint32_t>(totalElems));
    } else {
        SwigluVFMode1<T, isFloat16, isBfloat16>(
            gateAddr, swigluAddr, static_cast<uint32_t>(totalElems),
            clampLimit_, gluAlpha_, gluBias_);
    }

    // MxQuant: ComputeMaxExp + ComputeScale + ComputeData
    if (scaleAlg_ == 0) {
        ComputeMaxExpOCP(swigluAddr, maxExpAddr, totalCountInUB, loopNum,
                         vlForHalfNumber_, elementAfterReduce_);
        maxExpAddr = (__ubuf__ uint16_t*)maxExpLocal.GetPhyAddr();
        ComputeScaleOCP(maxExpAddr, mxScaleAddr, halfScaleAddr,
                        totalScaleInUB, loopNumScale, vlForHalfNumber_, f4Emax_);
    } else {
        ComputeMaxExpcuBLAS(swigluAddr, maxExpAddr, totalCountInUB, loopNum,
                            vlForHalfNumber_, elementAfterReduce_);
        maxExpAddr = (__ubuf__ uint16_t*)maxExpLocal.GetPhyAddr();
        ComputeScalecuBLAS(maxExpAddr, mxScaleAddr, halfScaleAddr,
                           totalScaleInUB, loopNumScale4NV, vlForFloat32Number_, dtypeMaxBits_);
    }

    // Reset pointers after POST_MODE_UPDATE
    auto srcAddrForData = (__ubuf__ bfloat16_t*)swigluLocal.GetPhyAddr();
    halfScaleAddr = (__ubuf__ uint16_t*)halfScaleLocal.GetPhyAddr();

    constexpr bool isFp4 = IsSame<U, int4b_t>::value;

    if (isContainPad == 1) {
        // Write to outBuffer, then DeletePadData to outLocal
        LocalTensor<int8_t> outBufferLocal = outBuffer_.Get<int8_t>();
        auto outBufferAddr = (__ubuf__ int8_t*)outBufferLocal.GetPhyAddr();

        if constexpr (isFp4) {
            ComputeDataFP4<toBf16Mode, roundMode>(
                srcAddrForData, halfScaleAddr, outBufferAddr,
                totalCountInUB, loopNum, vlForHalfNumber_, elementAfterReduce_, dstType_);

            uint32_t inputUpdateStride = static_cast<uint32_t>(realUbFactorDim1 * blockSize_ / DIGIT_TWO);
            uint32_t outputUpdateStride = static_cast<uint32_t>(
                ((realUbFactorDim1 - 1) * blockSize_ + tailBlockSize_) / DIGIT_TWO);
            auto outBufferAddrReset = (__ubuf__ int8_t*)outBufferLocal.GetPhyAddr();
            DeletePadData(outLocalAddr, outBufferAddrReset,
                          static_cast<uint16_t>(realUbFactorDim0), inputUpdateStride, outputUpdateStride);
        } else {
            ComputeDataFP8<toBf16Mode, roundMode>(
                srcAddrForData, halfScaleAddr, outBufferAddr,
                totalCountInUB, loopNum, vlForHalfNumber_, elementAfterReduce_, dstType_);

            uint32_t inputUpdateStride = static_cast<uint32_t>(realUbFactorDim1 * blockSize_);
            uint32_t outputUpdateStride = static_cast<uint32_t>(
                (realUbFactorDim1 - 1) * blockSize_ + tailBlockSize_);
            auto outBufferAddrReset = (__ubuf__ int8_t*)outBufferLocal.GetPhyAddr();
            DeletePadData(outLocalAddr, outBufferAddrReset,
                          static_cast<uint16_t>(realUbFactorDim0), inputUpdateStride, outputUpdateStride);
        }
    } else {
        if constexpr (isFp4) {
            ComputeDataFP4<toBf16Mode, roundMode>(
                srcAddrForData, halfScaleAddr, outLocalAddr,
                totalCountInUB, loopNum, vlForHalfNumber_, elementAfterReduce_, dstType_);
        } else {
            ComputeDataFP8<toBf16Mode, roundMode>(
                srcAddrForData, halfScaleAddr, outLocalAddr,
                totalCountInUB, loopNum, vlForHalfNumber_, elementAfterReduce_, dstType_);
        }
    }

    inQueue_.FreeTensor(inLocal);
    outQueue_.EnQue(outLocal);
    mxScaleQueue_.EnQue(mxScaleLocal);
}

}  // namespace SwigluMxQuantNs

#endif  // SWIGLU_MX_QUANT_REGBASE_H
