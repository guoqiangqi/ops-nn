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
 * \brief Kernel main class for SwigluMxQuant operator (regbase paradigm, dual VF architecture).
 *
 * Data layout for tail axis (activate_dim=-1, axis=-1):
 *   Input x:  [preAxisSize, inputFullDim]  (T = half or bfloat16_t)
 *             Each row: [gate_0..gate_{H-1}, up_0..up_{H-1}] where H = inputHalfDim
 *   Output y: [preAxisSize, inputHalfDim]  (packed fp4 or fp8)
 *   mxScale:  [preAxisSize, blockSizeNumInAxis] → post-processed to final shape
 *
 * For tail axis, following DynamicMxQuantTailAxis reference pattern:
 *   dim0 = rows (preAxisSize direction)
 *   dim1 = MX blocks within a row (blockSizeNumInAxis direction)
 *   Each core processes ubFactorRow rows, with blockFactor outer loop iterations.
 *   Each UB load covers ubFactorRow rows x ubFactorCol MX blocks (each MX block = 32 elements).
 */

#ifndef SWIGLU_MX_QUANT_REGBASE_H
#define SWIGLU_MX_QUANT_REGBASE_H

#include "swiglu_mx_quant_common.h"
#include "swiglu_mx_quant_swiglu_vf.h"
#include "swiglu_mx_quant_mxquant_vf.h"
#include "swiglu_mx_quant_mxquant_tailaxis_vf.h"
#include "swiglu_mx_quant_fp8.h"
#include "swiglu_mx_quant_post.h"

namespace SwigluMxQuantNs {
using namespace AscendC;

constexpr int64_t DIGIT_TWO_K = 2;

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

    // GM Tensors
    GlobalTensor<T> xGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;
    GlobalTensor<uint8_t> workspaceGm_;
    GlobalTensor<int32_t> groupIndexGm_;

    // Tiling parameters (parsed from TilingData)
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

    // Derived layout params (for tail-axis path)
    int64_t inputRowBytes_;        // bytes per input row (inputFullDim * sizeof(T))
    int64_t outputDataRowBytes_;   // bytes per output row (inputHalfDim / 2 for FP4, inputHalfDim for FP8)
    int64_t outputScaleRowBytes_;  // scale bytes per output row (blockSizeNumInAxis)
    int64_t coreDim0RowCount_;     // total rows this core processes
    bool isTailBlock_;
    int64_t currentBlockFactorDim0_;
    int64_t tailDim0StartCoreIdx_;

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

    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    // ======== Tail-axis path (activate_dim=-1, axis=-1) ========
    // Following DynamicMxQuantTailAxis pattern.
    //
    // For tail-axis with activate_dim=-1:
    //   Input layout: [preAxisSize, inputFullDim] where each row = [gate(H), up(H)]
    //   SwiGLU output per row: H elements (inputHalfDim)
    //   MX blocks per row: blockSizeNumInAxis = ceil(H / 32)
    //   Output y per row: H/2 bytes (FP4) or H bytes (FP8)
    //   Output scale per row: blockSizeNumInAxis bytes
    //
    // dim0 = rows direction (preAxisSize)
    // dim1 = MX blocks per row (blockSizeNumInAxis)
    //
    // Multi-core: each core processes ubFactorRow rows per loop, blockFactor loops.
    // dim1 loop: ubFactorCol MX blocks per iteration.

    inputRowBytes_ = inputFullDim_ * static_cast<int64_t>(sizeof(T));
    outputDataRowBytes_ = (IsSame<U, int4b_t>::value) ?
        inputHalfDim_ / DIGIT_TWO_K : inputHalfDim_;
    outputScaleRowBytes_ = blockSizeNumInAxis_;

    coreDim0RowCount_ = ubFactorRow_ * blockFactor_;

    constexpr int64_t UB_BLOCK_SIZE = 32;

    // GM setup: each core starts at its row slice
    xGm_.SetGlobalBuffer((__gm__ T*)(x) +
        blockIdx_ * coreDim0RowCount_ * (inputRowBytes_ / static_cast<int64_t>(sizeof(T))));
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y) +
        blockIdx_ * coreDim0RowCount_ * outputDataRowBytes_);
    mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale) +
        blockIdx_ * coreDim0RowCount_ * outputScaleRowBytes_);
    workspaceGm_.SetGlobalBuffer((__gm__ uint8_t*)(workspace) +
        blockIdx_ * coreDim0RowCount_ * outputScaleRowBytes_);

    // Setup group_index GM if present
    if (hasGroupIndex_ && groupIndexAddr_ != nullptr) {
        groupIndexGm_.SetGlobalBuffer((__gm__ int32_t*)(groupIndexAddr_));
    }

    // Determine tail core handling (following DynamicMxQuantTailAxis pattern)
    // blockFactor = ceil(totalRows / (usedCoreNum * ubFactorRow)) iterations per core
    // tailBlockFactor = iterations for the last core (may be fewer)
    isTailBlock_ = (blockIdx_ == usedCoreNum_ - 1);
    currentBlockFactorDim0_ = blockFactor_;
    tailDim0StartCoreIdx_ = usedCoreNum_;  // simplified: tail handling via isTailBlock_

    // Buffer sizing for tail-axis path:
    // Each UB load processes ubFactorRow rows x ubFactorCol MX blocks
    // Elements per UB load = ubFactorRow * ubFactorCol * blockSize
    int64_t elemsPerUbLoad = ubFactorRow_ * ubFactorCol_ * blockSize_;

    // Input buffer: gate + up for ubFactorRow rows.
    // For activate_dim=-1: we load gate and up as separate halves.
    // Gate: ubFactorRow rows x (ubFactorCol * blockSize) elements
    // Up: same size.  Total input = 2 * elemsPerUbLoad * sizeof(T)
    int64_t inputBufSize = elemsPerUbLoad * static_cast<int64_t>(sizeof(T));
    inputBufSize = (inputBufSize + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;

    // We store gate in first half, up in second half of inQueue
    pipe_.InitBuffer(inQueue_, DB_BUFFER, 2 * inputBufSize);

    // Output buffer: FP4 = elemsPerUbLoad / 2, FP8 = elemsPerUbLoad
    int64_t outputBufSize;
    if (IsSame<U, int4b_t>::value) {
        outputBufSize = elemsPerUbLoad / DIGIT_TWO_K;
    } else {
        outputBufSize = elemsPerUbLoad;
    }
    outputBufSize = (outputBufSize + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
    pipe_.InitBuffer(outQueue_, DB_BUFFER, outputBufSize);

    // Scale buffer: ubFactorRow * ubFactorCol scale values.
    // MxQuantTailAxisVF writes scale via DIST_PACK_B16 which uses __ubuf__ uint16_t* pointer
    // with POST_MODE_UPDATE stepping by uint16_t elements. The reference (DynamicMxQuantTailAxis)
    // allocates mxScaleQueue_ as uint16_t and uses AllocTensor<uint16_t>.
    // We follow the same pattern: InitBuffer size is in BYTES, but the actual UB allocation
    // for DIST_PACK_B16 needs 2 bytes per scale (uint16_t pointer stepping).
    int64_t scaleCount = ubFactorRow_ * ubFactorCol_;
    int64_t scaleBufSize = scaleCount;
    scaleBufSize = (scaleBufSize + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
    pipe_.InitBuffer(mxScaleQueue_, DB_BUFFER, scaleBufSize);

    // SwiGLU intermediate buffer: BF16, elemsPerUbLoad elements
    // For tail-axis path, MxQuantTailAxisVF reads VL_BF16*2=256 bf16 elements per loop
    // via DIST_DINTLV_B16 (which reads 512 bytes). The BF16 data area must be padded
    // to at least loopNum * VL_BF16 * 2 * sizeof(bf16) to avoid out-of-bounds UB reads.
    constexpr int64_t VL2 = 256;  // VL_BF16 * 2 elements per DIST_DINTLV_B16 load
    int64_t bf16BufSize;
    if (isTailAxis_) {
        int64_t maxLoopNum = (elemsPerUbLoad + VL2 - 1) / VL2;
        // Pad BF16 data area to cover full register-width loads
        int64_t paddedBf16Elems = maxLoopNum * VL2;
        bf16BufSize = paddedBf16Elems * static_cast<int64_t>(sizeof(bfloat16_t));
        bf16BufSize = (bf16BufSize + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
        // Work buffers for MxQuantTailAxisVF: halfScaleBuf + maxExpBuf
        // Both need to be large enough for full-width vector reads:
        //   OCP path: DataCopy<uint16_t> reads VL_BF16 (128) uint16_t per iteration
        //   cuBLAS path: DIST_UNPACK_B16 reads VL_FP32 (64) uint16_t per iteration
        // totalScales = maxLoopNum * 8 (8 scale values per ComputeMaxExp loop)
        // Each buffer must cover ceil(totalScales / VL_BF16) * VL_BF16 uint16_t values
        // to avoid out-of-bounds reads from vector-width loads.
        constexpr int64_t VL_BF16_K = 128;  // VECTOR_REG_WIDTH / sizeof(bfloat16_t)
        int64_t totalScales = maxLoopNum * 8;
        int64_t scaleBufElems = ((totalScales + VL_BF16_K - 1) / VL_BF16_K) * VL_BF16_K;
        int64_t oneScaleBufBytes = scaleBufElems * static_cast<int64_t>(sizeof(uint16_t));
        oneScaleBufBytes = (oneScaleBufBytes + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
        // Two separate buffers: halfScaleBuf and maxExpBuf (following reference pattern
        // of maxExpBuffer_ + maxhalfScaleBuffer_ to avoid data corruption in cuBLAS path
        // where DIST_UNPACK_B16 reads from maxExp while halfScale is written to separate buf)
        bf16BufSize += oneScaleBufBytes * 2;
    } else {
        bf16BufSize = elemsPerUbLoad * static_cast<int64_t>(sizeof(bfloat16_t));
        bf16BufSize = (bf16BufSize + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
    }
    pipe_.InitBuffer(swigluBuffer_, bf16BufSize);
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

    // Following DynamicMxQuantTailAxis::ProcessDim1NotSplit pattern.
    // Outer loop: dim0 (rows), inner loop: dim1 (MX blocks per row).
    //
    // For the test case [4, 256] with 4 cores:
    //   Each core: blockFactor=1 iterations, ubFactorRow=1 rows per iteration
    //   ubFactorCol = blockSizeNumInAxis = 4 (all MX blocks in one go)
    //   blockFactorDim1 = 1 (single dim1 iteration)
    //
    // dim0 loop: blockFactor iterations (or tailBlockFactor for last core)
    // dim1 loop: numBasicBlocksCol / ubFactorCol iterations (ceil)

    int64_t loopDim0 = isTailBlock_ ? tailBlockFactor_ : blockFactor_;
    int64_t blockFactorDim1 = (blockSizeNumInAxis_ + ubFactorCol_ - 1) / ubFactorCol_;
    int64_t tailUbDim1 = blockSizeNumInAxis_ - (blockFactorDim1 - 1) * ubFactorCol_;

    for (int64_t dim0Idx = 0; dim0Idx < loopDim0; dim0Idx++) {
        // Determine actual row count for this dim0 iteration
        int64_t usedDim0;
        if (dim0Idx == loopDim0 - 1 && isTailBlock_) {
            usedDim0 = tailUbFactorRow_;
        } else {
            usedDim0 = ubFactorRow_;
        }
        if (usedDim0 <= 0) {
            continue;
        }

        // Non-tail dim1 iterations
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

        // Last dim1 iteration (may have pad)
        int64_t lastDim1Idx = blockFactorDim1 - 1;
        int64_t lastUbDim1 = tailUbDim1;
        int64_t containPad = isPad_;

        CopyIn(dim0Idx, lastDim1Idx, usedDim0, lastUbDim1, containPad);
        if (roundMode_ == MODE_RINT) {
            Compute<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(usedDim0, lastUbDim1, containPad);
        } else if (roundMode_ == MODE_ROUND) {
            Compute<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(usedDim0, lastUbDim1, containPad);
        } else if (roundMode_ == MODE_FLOOR) {
            Compute<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(usedDim0, lastUbDim1, containPad);
        }
        CopyOut(dim0Idx, lastDim1Idx, usedDim0, lastUbDim1, containPad);
    }
}

// ============================================================
// ProcessWithGroupIndex
// ============================================================
template <typename T, typename U>
__aicore__ inline void SwigluMxQuantRegbase<T, U>::ProcessWithGroupIndex()
{
    // With group_index, we iterate over groups. Each group defines a contiguous
    // range of rows that share MX scale computation independently.
    //
    // group_mode=0 (count): group_index[i] = number of rows in group i
    // group_mode=1 (cumsum): group_index[i] = cumulative end position of group i
    //
    // For each group, we process its rows using the same CopyIn/Compute/CopyOut
    // pipeline, but with adjusted GM offsets to ensure each group's MX scales
    // are computed independently.
    //
    // GM layout:
    //   xGm_: starts at row 0 (single core, blockIdx_=0)
    //   yGm_: starts at row 0
    //   workspaceGm_/mxScaleGm_: scale output, row-major

    int64_t blockFactorDim1 = (blockSizeNumInAxis_ + ubFactorCol_ - 1) / ubFactorCol_;
    int64_t tailUbDim1 = blockSizeNumInAxis_ - (blockFactorDim1 - 1) * ubFactorCol_;

    int64_t groupRowStart = 0;
    int64_t scaleRowOffset = 0;  // tracks cumulative scale row position across groups

    for (int64_t gIdx = 0; gIdx < groupSize_; gIdx++) {
        // Determine row range for this group
        int64_t groupRowEnd;
        if (groupMode_ == 0) {
            // count mode: group_index[i] = count of rows in group i
            int64_t groupRowCount = static_cast<int64_t>(groupIndexGm_.GetValue(gIdx));
            groupRowEnd = groupRowStart + groupRowCount;
        } else {
            // cumsum mode: group_index[i] = cumulative end position
            groupRowEnd = static_cast<int64_t>(groupIndexGm_.GetValue(gIdx));
        }

        int64_t groupRows = groupRowEnd - groupRowStart;
        if (groupRows <= 0) {
            groupRowStart = groupRowEnd;
            continue;
        }

        // Process this group's rows in UB-sized batches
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

            // We reuse CopyIn/Compute/CopyOut but need to adjust the GM offsets.
            // CopyIn uses: dim0LoopIdx * ubFactorRow_ as row offset from xGm_ base.
            // Since xGm_ base is row 0 (single core), we compute a virtual dim0LoopIdx
            // such that dim0LoopIdx * ubFactorRow_ = batchRowStart.
            // Instead, we temporarily adjust xGm_, yGm_, workspaceGm_ base pointers
            // for this group's processing.

            // For simplicity and correctness, directly compute GM offsets inline.
            // Process dim1 loop for this batch of rows.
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
                        int64_t oneBlockCount = 32 / static_cast<int64_t>(sizeof(T));
                        if (tailBlockSize_ > oneBlockCount) {
                            padParams.rightPadding = static_cast<uint16_t>(oneBlockCount - (tailBlockSize_ - oneBlockCount));
                        } else {
                            padParams.rightPadding = static_cast<uint16_t>(oneBlockCount);
                        }
                        padParams.paddingValue = static_cast<T>(0);
                    } else {
                        gateParams.blockLen = static_cast<uint32_t>(blockLen);
                    }

                    int64_t srcStrideBytes = inputRowBytes_ - gateParams.blockLen;
                    gateParams.srcStride = static_cast<uint32_t>(srcStrideBytes);
                    gateParams.dstStride = 0;

                    if (swigluMode_ == 0) {
                        // Mode 0: load gate and up as separate halves
                        DataCopyPad<T, PaddingMode::Compact>(inLocal, xGm_[gmGateOffset], gateParams, padParams);

                        int64_t gateElemsPerRow = usedDim1 * blockSize_;
                        int64_t halfElems = usedDim0 * gateElemsPerRow;
                        constexpr int64_t UB_BLOCK_SIZE2 = 32;
                        int64_t halfBytes = halfElems * static_cast<int64_t>(sizeof(T));
                        halfBytes = (halfBytes + UB_BLOCK_SIZE2 - 1) / UB_BLOCK_SIZE2 * UB_BLOCK_SIZE2;
                        int64_t halfElemsAligned = halfBytes / static_cast<int64_t>(sizeof(T));

                        DataCopyPad<T, PaddingMode::Compact>(inLocal[halfElemsAligned], xGm_[gmUpOffset], gateParams, padParams);
                    } else {
                        // Mode 1: load full 2H interleaved elements contiguously
                        int64_t fullBlockLen = usedDim1 * blockSize_ * DIGIT_TWO_K * static_cast<int64_t>(sizeof(T));
                        DataCopyExtParams fullParams = {0, 0, 0, 0, 0};
                        DataCopyPadExtParams<T> fullPadParams = {false, 0, 0, static_cast<T>(0)};
                        fullParams.blockCount = static_cast<uint16_t>(usedDim0);
                        fullParams.blockLen = static_cast<uint32_t>(fullBlockLen);
                        int64_t fullSrcStride = inputRowBytes_ - fullBlockLen;
                        fullParams.srcStride = static_cast<uint32_t>(fullSrcStride);
                        fullParams.dstStride = 0;

                        int64_t gmFullOffset = batchRowStart * inputFullDim_ +
                                               dim1Idx * ubFactorCol_ * blockSize_ * DIGIT_TWO_K;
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
                    // Scale output
                    LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.template DeQue<uint8_t>();

                    int64_t scaleColStart = dim1Idx * ubFactorCol_;
                    int64_t scaleGmOffset = (scaleRowOffset + batchIdx * ubFactorRow_) * outputScaleRowBytes_ + scaleColStart;

                    bool isOddScaleG = (blockSizeNumInAxis_ % DIGIT_TWO_K != 0);
                    auto& scaleGmG = isOddScaleG ? workspaceGm_ : mxScaleGm_;

                    constexpr int64_t MIN_BLK = 32;
                    int64_t totalScaleBytesG = usedDim0 * usedDim1;

                    if (usedDim1 == outputScaleRowBytes_ && totalScaleBytesG >= MIN_BLK) {
                        DataCopyExtParams scaleCopyParams = {0, 0, 0, 0, 0};
                        scaleCopyParams.blockCount = 1;
                        scaleCopyParams.blockLen = static_cast<uint32_t>(totalScaleBytesG);
                        scaleCopyParams.srcStride = 0;
                        scaleCopyParams.dstStride = 0;
                        DataCopyPad<uint8_t, PaddingMode::Compact>(
                            scaleGmG[scaleGmOffset], mxScaleLocal, scaleCopyParams);
                    } else {
                        int64_t copyLenG = (usedDim1 < MIN_BLK) ? MIN_BLK : usedDim1;
                        for (int64_t row = 0; row < usedDim0; row++) {
                            int64_t ubOff = row * usedDim1;
                            int64_t gmOff = scaleGmOffset + row * outputScaleRowBytes_;
                            DataCopyExtParams scaleCopyParams = {0, 0, 0, 0, 0};
                            scaleCopyParams.blockCount = 1;
                            scaleCopyParams.blockLen = static_cast<uint32_t>(copyLenG);
                            scaleCopyParams.srcStride = 0;
                            scaleCopyParams.dstStride = 0;
                            DataCopyPad<uint8_t, PaddingMode::Compact>(
                                scaleGmG[gmOff], mxScaleLocal[ubOff], scaleCopyParams);
                        }
                    }
                    mxScaleQueue_.FreeTensor(mxScaleLocal);

                    // Data output
                    LocalTensor<uint8_t> outLocal = outQueue_.template DeQue<uint8_t>();

                    int64_t dataColStart = dim1Idx * ubFactorCol_ * blockSize_;
                    int64_t dataBlockLen;
                    if (containPad == 1) {
                        int64_t tailDataCount = (usedDim1 - 1) * blockSize_ + tailBlockSize_;
                        dataBlockLen = (IsSame<U, int4b_t>::value) ? tailDataCount / DIGIT_TWO_K : tailDataCount;
                    } else {
                        int64_t fullDataCount = usedDim1 * blockSize_;
                        dataBlockLen = (IsSame<U, int4b_t>::value) ? fullDataCount / DIGIT_TWO_K : fullDataCount;
                    }

                    int64_t dataGmOffset;
                    if (IsSame<U, int4b_t>::value) {
                        dataGmOffset = batchRowStart * outputDataRowBytes_ + dataColStart / DIGIT_TWO_K;
                    } else {
                        dataGmOffset = batchRowStart * outputDataRowBytes_ + dataColStart;
                    }

                    DataCopyExtParams dataCopyParams = {0, 0, 0, 0, 0};
                    dataCopyParams.blockCount = static_cast<uint16_t>(usedDim0);
                    dataCopyParams.blockLen = static_cast<uint32_t>(dataBlockLen);
                    dataCopyParams.srcStride = 0;
                    dataCopyParams.dstStride = static_cast<uint32_t>(outputDataRowBytes_ - dataBlockLen);

                    DataCopyPad<uint8_t, PaddingMode::Compact>(
                        yGm_[dataGmOffset], outLocal, dataCopyParams);
                    outQueue_.FreeTensor(outLocal);
                }
            }  // dim1 loop
        }  // batch loop

        // Advance scale row offset: each group's rows produce their own scale rows,
        // and there is an implicit group boundary in the scale output
        scaleRowOffset += groupRows;
        groupRowStart = groupRowEnd;
    }  // group loop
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

    // For tail-axis with activate_dim=-1:
    //   Input layout: [preAxisSize, inputFullDim] where each row = [gate(H), up(H)]
    //   Gate starts at column 0, Up starts at column H = inputHalfDim
    //
    //   We load gate data for usedFactorDim0 rows, usedFactorDim1 MX blocks (each 32 elems):
    //     blockLen = usedFactorDim1 * blockSize * sizeof(T)
    //     src stride between rows = inputFullDim * sizeof(T) - blockLen
    //     (skip up portion + remaining gate columns)
    //
    //   Gate GM offset: dim0LoopIdx * ubFactorRow * inputFullDim + dim1LoopIdx * ubFactorCol * blockSize
    //   Up GM offset: same + inputHalfDim (up starts after gate in each row)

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
        // Pad to align the tail block
        padParams.isPad = true;
        padParams.leftPadding = 0;
        int64_t oneBlockCount = 32 / static_cast<int64_t>(sizeof(T));  // 16 for bf16
        if (tailBlockSize_ > oneBlockCount) {
            padParams.rightPadding = static_cast<uint16_t>(oneBlockCount - (tailBlockSize_ - oneBlockCount));
        } else {
            padParams.rightPadding = static_cast<uint16_t>(oneBlockCount);
        }
        padParams.paddingValue = static_cast<T>(0);
    } else {
        gateParams.blockLen = static_cast<uint32_t>(blockLen);
    }

    // srcStride: skip to next row's gate data
    // Between rows: inputFullDim elements apart, blockLen bytes already copied
    int64_t srcStrideBytes = inputRowBytes_ - gateParams.blockLen;
    gateParams.srcStride = static_cast<uint32_t>(srcStrideBytes);
    gateParams.dstStride = 0;

    if (swigluMode_ == 0) {
        // Mode 0: load gate and up as separate halves
        DataCopyPad<T, PaddingMode::Compact>(inLocal, xGm_[gmGateOffset], gateParams, padParams);

        int64_t gateElemsPerRow = usedFactorDim1 * blockSize_;
        int64_t halfElems = usedFactorDim0 * gateElemsPerRow;
        constexpr int64_t UB_BLOCK_SIZE = 32;
        int64_t halfBytes = halfElems * static_cast<int64_t>(sizeof(T));
        halfBytes = (halfBytes + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
        int64_t halfElemsAligned = halfBytes / static_cast<int64_t>(sizeof(T));

        DataCopyPad<T, PaddingMode::Compact>(inLocal[halfElemsAligned], xGm_[gmUpOffset], gateParams, padParams);
    } else {
        // Mode 1: load full 2H interleaved elements contiguously
        // SwigluVFMode1 expects [x_glu_0, x_linear_0, x_glu_1, x_linear_1, ...]
        // which is the raw input layout [0:2H] per row.
        int64_t fullBlockLen = usedFactorDim1 * blockSize_ * DIGIT_TWO_K * static_cast<int64_t>(sizeof(T));
        DataCopyExtParams fullParams = {0, 0, 0, 0, 0};
        DataCopyPadExtParams<T> fullPadParams = {false, 0, 0, static_cast<T>(0)};
        fullParams.blockCount = static_cast<uint16_t>(usedFactorDim0);
        fullParams.blockLen = static_cast<uint32_t>(fullBlockLen);
        // srcStride: skip to next row (inputFullDim * sizeof(T) - blockLen)
        int64_t fullSrcStride = inputRowBytes_ - fullBlockLen;
        fullParams.srcStride = static_cast<uint32_t>(fullSrcStride);
        fullParams.dstStride = 0;

        // For mode 1, load from row start (gate and up interleaved)
        int64_t gmFullOffset = dim0LoopIdx * ubFactorRow_ * inputFullDim_ +
                               dim1LoopIdx * ubFactorCol_ * blockSize_ * DIGIT_TWO_K;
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
    // ---- Scale output ----
    // Scale: usedFactorDim0 rows, usedFactorDim1 scale values per row
    // UB layout: scale values are contiguous (usedFactorDim0 * usedFactorDim1 bytes).
    // GM layout: each row has outputScaleRowBytes_ bytes stride.
    //
    // DataCopyPad requires blockLen >= 32 bytes (one MTE2 block).
    // When usedFactorDim1 < 32 (e.g., 10 scale values per row), we must copy
    // row-by-row with sufficient blockLen. Strategy:
    //   - If usedFactorDim1 == outputScaleRowBytes_ (full row, no stride needed):
    //     copy all scales as one contiguous block.
    //   - Otherwise: copy one row at a time, padding blockLen to 32 minimum.
    //     This requires the UB buffer to have at least 32 bytes allocated per row
    //     (guaranteed by the 32-byte alignment in Init).
    LocalTensor<uint8_t> mxScaleLocal = mxScaleQueue_.DeQue<uint8_t>();

    int64_t scaleRowStart = dim0LoopIdx * ubFactorRow_;
    int64_t scaleColStart = dim1LoopIdx * ubFactorCol_;
    int64_t scaleGmOffset = scaleRowStart * outputScaleRowBytes_ + scaleColStart;

    bool isOddScale = (blockSizeNumInAxis_ % DIGIT_TWO_K != 0);
    auto& scaleGm = isOddScale ? workspaceGm_ : mxScaleGm_;

    int64_t totalScaleBytes = usedFactorDim0 * usedFactorDim1;
    constexpr int64_t MIN_BLOCK_LEN = 32;

    if (usedFactorDim1 == outputScaleRowBytes_ && totalScaleBytes >= MIN_BLOCK_LEN) {
        // Full row, no GM stride — copy all scale data as one contiguous block
        DataCopyExtParams scaleCopyParams = {0, 0, 0, 0, 0};
        scaleCopyParams.blockCount = 1;
        scaleCopyParams.blockLen = static_cast<uint32_t>(totalScaleBytes);
        scaleCopyParams.srcStride = 0;
        scaleCopyParams.dstStride = 0;
        DataCopyPad<uint8_t, PaddingMode::Compact>(
            scaleGm[scaleGmOffset], mxScaleLocal, scaleCopyParams);
    } else {
        // Row-by-row copy. For each row, copy max(usedFactorDim1, MIN_BLOCK_LEN) bytes
        // to satisfy MTE2 minimum transfer. Extra bytes beyond usedFactorDim1 are
        // harmless since GM has outputScaleRowBytes_ >= usedFactorDim1 per row.
        int64_t copyLen = (usedFactorDim1 < MIN_BLOCK_LEN) ? MIN_BLOCK_LEN : usedFactorDim1;
        for (int64_t row = 0; row < usedFactorDim0; row++) {
            int64_t ubOffset = row * usedFactorDim1;
            int64_t gmOff = scaleGmOffset + row * outputScaleRowBytes_;
            DataCopyExtParams scaleCopyParams = {0, 0, 0, 0, 0};
            scaleCopyParams.blockCount = 1;
            scaleCopyParams.blockLen = static_cast<uint32_t>(copyLen);
            scaleCopyParams.srcStride = 0;
            scaleCopyParams.dstStride = 0;
            DataCopyPad<uint8_t, PaddingMode::Compact>(
                scaleGm[gmOff], mxScaleLocal[ubOffset], scaleCopyParams);
        }
    }
    mxScaleQueue_.FreeTensor(mxScaleLocal);

    // ---- Quantized data output ----
    LocalTensor<uint8_t> outLocal = outQueue_.DeQue<uint8_t>();

    int64_t dataRowStart = dim0LoopIdx * ubFactorRow_;
    int64_t dataColStart = dim1LoopIdx * ubFactorCol_ * blockSize_;

    int64_t dataBlockLen;
    if (isContainPad == 1) {
        int64_t tailDataCount = (usedFactorDim1 - 1) * blockSize_ + tailBlockSize_;
        dataBlockLen = (IsSame<U, int4b_t>::value) ? tailDataCount / DIGIT_TWO_K : tailDataCount;
    } else {
        int64_t fullDataCount = usedFactorDim1 * blockSize_;
        dataBlockLen = (IsSame<U, int4b_t>::value) ? fullDataCount / DIGIT_TWO_K : fullDataCount;
    }

    int64_t dataGmOffset;
    if (IsSame<U, int4b_t>::value) {
        dataGmOffset = dataRowStart * outputDataRowBytes_ + dataColStart / DIGIT_TWO_K;
    } else {
        dataGmOffset = dataRowStart * outputDataRowBytes_ + dataColStart;
    }

    DataCopyExtParams dataCopyParams = {0, 0, 0, 0, 0};
    dataCopyParams.blockCount = static_cast<uint16_t>(usedFactorDim0);
    dataCopyParams.blockLen = static_cast<uint32_t>(dataBlockLen);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = static_cast<uint32_t>(outputDataRowBytes_ - dataBlockLen);

    DataCopyPad<uint8_t, PaddingMode::Compact>(
        yGm_[dataGmOffset], outLocal, dataCopyParams);
    outQueue_.FreeTensor(outLocal);
}

// ============================================================
// Compute (dispatches VF1 + VF2)
// ============================================================
template <typename T, typename U>
template <RoundMode toBf16Mode, RoundMode roundMode>
__aicore__ inline void SwigluMxQuantRegbase<T, U>::Compute(
    int64_t realUbFactorDim0, int64_t realUbFactorDim1,
    int64_t isContainPad)
{
    LocalTensor<T> inLocal = inQueue_.DeQue<T>();
    LocalTensor<uint8_t> outLocal = outQueue_.AllocTensor<uint8_t>();
    LocalTensor<uint16_t> mxScaleLocal = mxScaleQueue_.AllocTensor<uint16_t>();
    LocalTensor<bfloat16_t> swigluLocal = swigluBuffer_.Get<bfloat16_t>();

    // Total elements = rows * MX_blocks_per_row * blockSize
    int64_t totalElems = realUbFactorDim0 * realUbFactorDim1 * blockSize_;

    // Gate and up are stored in first and second halves of inLocal
    int64_t gateElemsPerRow = realUbFactorDim1 * blockSize_;
    int64_t halfElems = realUbFactorDim0 * gateElemsPerRow;
    constexpr int64_t UB_BLOCK_SIZE = 32;
    int64_t halfBytes = halfElems * static_cast<int64_t>(sizeof(T));
    halfBytes = (halfBytes + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
    int64_t halfElemsAligned = halfBytes / static_cast<int64_t>(sizeof(T));

    // Get UB physical addresses for VF calls
    auto gateAddr = (__ubuf__ T*)inLocal.GetPhyAddr();
    auto upAddr = (__ubuf__ T*)(inLocal.GetPhyAddr() + halfElemsAligned * sizeof(T));
    auto swigluAddr = (__ubuf__ bfloat16_t*)swigluLocal.GetPhyAddr();
    auto outAddr = (__ubuf__ int8_t*)outLocal.GetPhyAddr();
    auto mxScaleAddr = (__ubuf__ uint8_t*)mxScaleLocal.GetPhyAddr();

    // VF1: SwiGLU activation
    constexpr bool isFloat16 = IsSame<T, half>::value;
    constexpr bool isBfloat16 = IsSame<T, bfloat16_t>::value;

    if (swigluMode_ == 0) {
        // Mode 0: left-right split — SiLU(gate) * up
        // activate_left: swap gate/up roles
        auto actualGate = (activateLeft_ == 0) ? gateAddr : upAddr;
        auto actualUp = (activateLeft_ == 0) ? upAddr : gateAddr;
        SwigluVF<T, isFloat16, isBfloat16>(
            actualGate, actualUp, swigluAddr, static_cast<uint32_t>(totalElems));
    } else {
        // Mode 1: even-odd split — clamp + alpha-swish variant
        SwigluVFMode1<T, isFloat16, isBfloat16>(
            gateAddr, swigluAddr, static_cast<uint32_t>(totalElems),
            clampLimit_, gluAlpha_, gluBias_);
    }

    // VF2: MX Quantization
    if (isTailAxis_) {
        // workOffset must skip the padded BF16 data area (loopNum * VL_BF16 * 2 elements)
        // to reach the halfScale work buffer, matching the Init allocation.
        constexpr int64_t VL2_K = 256;
        int64_t maxLoopNum = (totalElems + VL2_K - 1) / VL2_K;
        int64_t paddedBf16Elems = maxLoopNum * VL2_K;
        int64_t paddedBf16Bytes = paddedBf16Elems * static_cast<int64_t>(sizeof(bfloat16_t));
        int64_t workOffset = (paddedBf16Bytes + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;

        // Zero-pad the BF16 buffer beyond actual data to avoid garbage in extra MX blocks.
        // MxQuantTailAxisVF reads VL_BF16*2 elements per loop via DIST_DINTLV_B16,
        // which may extend past totalElems. The padding must be zero so extra blocks
        // produce maxExp=0 → scale=0, which are safely ignored by CopyOut.
        if (paddedBf16Elems > totalElems) {
            // Zero-pad using LocalTensor Duplicate (avoids regbase DataCopy type issues)
            int64_t padStart = totalElems;
            int64_t padCount = paddedBf16Elems - totalElems;
            LocalTensor<bfloat16_t> padLocal = swigluLocal[padStart];
            Duplicate<bfloat16_t>(padLocal, static_cast<bfloat16_t>(0),
                                  static_cast<uint32_t>(padCount));
        }

        // Compute buffer addresses for halfScaleBuf and maxExpBuf.
        // Layout in swigluBuffer_: [BF16 data (workOffset bytes)] [halfScaleBuf] [maxExpBuf]
        // Each scale buffer is sized to handle full vector-width reads (see Init).
        constexpr int64_t VL_BF16_K2 = 128;
        int64_t totalScalesK = maxLoopNum * 8;
        int64_t scaleBufElemsK = ((totalScalesK + VL_BF16_K2 - 1) / VL_BF16_K2) * VL_BF16_K2;
        int64_t oneScaleBufBytesK = scaleBufElemsK * static_cast<int64_t>(sizeof(uint16_t));
        oneScaleBufBytesK = (oneScaleBufBytesK + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;

        auto halfScaleBufAddr = (__ubuf__ uint16_t*)(swigluLocal.GetPhyAddr() + workOffset);
        auto maxExpBufAddr = (__ubuf__ uint16_t*)(swigluLocal.GetPhyAddr() + workOffset + oneScaleBufBytesK);
        MxQuantTailAxisVF<U, toBf16Mode, roundMode>(
            swigluAddr, outAddr, mxScaleAddr, halfScaleBufAddr, maxExpBufAddr,
            static_cast<uint32_t>(totalElems), f4Emax_, dstType_, scaleAlg_);
    } else {
        MxQuantVF<U, toBf16Mode, roundMode>(
            swigluAddr, outAddr, mxScaleAddr,
            static_cast<uint32_t>(realUbFactorDim1), static_cast<uint32_t>(blockSize_),
            f4Emax_, dstType_, scaleAlg_);
    }

    mxScaleQueue_.EnQue(mxScaleLocal);
    outQueue_.EnQue(outLocal);
    inQueue_.FreeTensor(inLocal);
}

}  // namespace SwigluMxQuantNs

#endif  // SWIGLU_MX_QUANT_REGBASE_H
