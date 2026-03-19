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
 * \file SwigluMxQuant_tiling_arch35.cpp
 * \brief Custom tiling implementation for SwigluMxQuant operator (arch35).
 */

#include "swiglu_mx_quant_tiling_arch35.h"
#include <cmath>
#include <algorithm>
#include <string>
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

// Host-side helper functions (pitfall 34.4: ops::CeilDiv is __aicore__ only)
static inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

static inline int64_t AlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

// ============================================================
// Attribute position indices (must match _def.cpp declaration order)
// ============================================================
constexpr int64_t ATTR_POS_ACTIVATE_LEFT = 0;
constexpr int64_t ATTR_POS_ACTIVATE_DIM = 1;
constexpr int64_t ATTR_POS_SWIGLU_MODE = 2;
constexpr int64_t ATTR_POS_CLAMP_LIMIT = 3;
constexpr int64_t ATTR_POS_GLU_ALPHA = 4;
constexpr int64_t ATTR_POS_GLU_BIAS = 5;
constexpr int64_t ATTR_POS_GROUP_MODE = 6;
constexpr int64_t ATTR_POS_AXIS = 7;
constexpr int64_t ATTR_POS_DST_TYPE = 8;
constexpr int64_t ATTR_POS_ROUND_MODE = 9;
constexpr int64_t ATTR_POS_SCALE_ALG = 10;
constexpr int64_t ATTR_POS_MAX_DTYPE_VALUE = 11;

// ============================================================
// TilingKey encoding constants
// ============================================================
constexpr int64_t TILING_KEY_THOUSAND = 1000;
constexpr int64_t TILING_KEY_HUNDRED = 100;
constexpr int64_t TILING_KEY_TEN = 10;

// dst_type enum values
constexpr int64_t DST_TYPE_FP4_E2M1 = 40;
constexpr int64_t DST_TYPE_FP4_E1M2 = 41;
constexpr int64_t DST_TYPE_FP8_E4M3FN = 36;
constexpr int64_t DST_TYPE_FP8_E5M2 = 35;

// Basic block dimensions
constexpr int64_t BB_ROWS_AXIS_LAST = 1;
constexpr int64_t BB_COLS_AXIS_LAST = 256;
constexpr int64_t BB_ROWS_AXIS_NLAST = 64;
constexpr int64_t BB_COLS_AXIS_NLAST = 128;

// Memory constants
constexpr int64_t BYTES_PER_INPUT_ELEM = 2;     // fp16 or bf16
constexpr int64_t BYTES_PER_BF16_ELEM = 2;      // swigluBuffer intermediate
constexpr int64_t BYTES_PER_FP4_ELEM_NUM = 2;   // 2 fp4 elements per byte (0.5 byte each)
constexpr int64_t BYTES_PER_FP8_ELEM = 1;
constexpr int64_t BYTES_PER_SCALE = 1;           // fp8_e8m0
constexpr int64_t BYTES_PER_WORK_ELEM = 2;       // uint16_t for maxExp/halfScale
constexpr int64_t DB_BUFFER = 2;                  // double buffer
constexpr int64_t WORKSPACE_SIZE = 16777216;      // 16 MB
constexpr int64_t MX_BLOCK_SIZE = 32;

// RoundMode enum (matching dynamic_mx_quant convention)
constexpr int64_t ROUND_MODE_ROUND = 0;
constexpr int64_t ROUND_MODE_FLOOR = 1;
constexpr int64_t ROUND_MODE_RINT = 4;

// ============================================================
// Helper: convert round_mode string to int64_t enum
// ============================================================
static int64_t ConvertRoundMode(const char* modeStr)
{
    if (modeStr == nullptr) {
        return ROUND_MODE_RINT;  // default
    }
    std::string mode(modeStr);
    if (mode == "rint") {
        return ROUND_MODE_RINT;
    } else if (mode == "floor") {
        return ROUND_MODE_FLOOR;
    } else if (mode == "round") {
        return ROUND_MODE_ROUND;
    }
    return ROUND_MODE_RINT;
}

// ============================================================
// Helper: map dst_type enum to output dtype hundred-digit
// ============================================================
static int64_t DstTypeToHundredDigit(int64_t dstType)
{
    switch (dstType) {
        case DST_TYPE_FP4_E2M1:   return 0;
        case DST_TYPE_FP4_E1M2:   return 1;
        case DST_TYPE_FP8_E4M3FN: return 2;
        case DST_TYPE_FP8_E5M2:   return 3;
        default:                  return 0;
    }
}

// ============================================================
// Helper: check if dst_type is fp4
// ============================================================
static bool IsFp4(int64_t dstType)
{
    return (dstType == DST_TYPE_FP4_E2M1 || dstType == DST_TYPE_FP4_E1M2);
}

// ============================================================
// SwigluMxQuantTiling::ReadShapeAndAttrs
// ============================================================
ge::graphStatus SwigluMxQuantTiling::ReadShapeAndAttrs()
{
    // --- Read input shape ---
    const gert::StorageShape* inputShapePtr = tilingContext_->GetInputShape(0);
    if (inputShapePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& inputShape = inputShapePtr->GetStorageShape();
    rank_ = static_cast<int64_t>(inputShape.GetDimNum());
    if (rank_ <= 0) {
        return ge::GRAPH_FAILED;
    }

    // --- Read input dtype ---
    auto inputDesc = tilingContext_->GetInputDesc(0);
    if (inputDesc != nullptr) {
        inputDtype_ = inputDesc->GetDataType();
    }

    // --- Read attributes ---
    auto attrs = tilingContext_->GetAttrs();

    // activate_dim (pos 1)
    const int64_t* activateDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_POS_ACTIVATE_DIM);
    if (activateDimPtr != nullptr) {
        activateDim_ = *activateDimPtr;
    }

    // axis (pos 7)
    const int64_t* axisPtr = attrs->GetAttrPointer<int64_t>(ATTR_POS_AXIS);
    if (axisPtr != nullptr) {
        axis_ = *axisPtr;
    }

    // dst_type (pos 8)
    const int64_t* dstTypePtr = attrs->GetAttrPointer<int64_t>(ATTR_POS_DST_TYPE);
    if (dstTypePtr != nullptr) {
        dstType_ = *dstTypePtr;
    }

    // round_mode (pos 9) - String attribute
    const char* roundModePtr = attrs->GetAttrPointer<char>(ATTR_POS_ROUND_MODE);
    roundMode_ = ConvertRoundMode(roundModePtr);

    // scale_alg (pos 10)
    const int64_t* scaleAlgPtr = attrs->GetAttrPointer<int64_t>(ATTR_POS_SCALE_ALG);
    if (scaleAlgPtr != nullptr) {
        scaleAlg_ = *scaleAlgPtr;
    }

    // max_dtype_value (pos 11)
    const float* maxDtypePtr = attrs->GetAttrPointer<float>(ATTR_POS_MAX_DTYPE_VALUE);
    if (maxDtypePtr != nullptr) {
        maxDtypeValue_ = *maxDtypePtr;
    }

    // activate_left (pos 0)
    const bool* activateLeftPtr = attrs->GetAttrPointer<bool>(ATTR_POS_ACTIVATE_LEFT);
    if (activateLeftPtr != nullptr) {
        activateLeft_ = *activateLeftPtr;
    }

    // swiglu_mode (pos 2)
    const int64_t* swigluModePtr = attrs->GetAttrPointer<int64_t>(ATTR_POS_SWIGLU_MODE);
    if (swigluModePtr != nullptr) {
        swigluMode_ = *swigluModePtr;
    }

    // clamp_limit (pos 3)
    const float* clampLimitPtr = attrs->GetAttrPointer<float>(ATTR_POS_CLAMP_LIMIT);
    if (clampLimitPtr != nullptr) {
        clampLimit_ = *clampLimitPtr;
    }

    // glu_alpha (pos 4)
    const float* gluAlphaPtr = attrs->GetAttrPointer<float>(ATTR_POS_GLU_ALPHA);
    if (gluAlphaPtr != nullptr) {
        gluAlpha_ = *gluAlphaPtr;
    }

    // glu_bias (pos 5)
    const float* gluBiasPtr = attrs->GetAttrPointer<float>(ATTR_POS_GLU_BIAS);
    if (gluBiasPtr != nullptr) {
        gluBias_ = *gluBiasPtr;
    }

    // group_mode (pos 6)
    const int64_t* groupModePtr = attrs->GetAttrPointer<int64_t>(ATTR_POS_GROUP_MODE);
    if (groupModePtr != nullptr) {
        groupMode_ = *groupModePtr;
    }

    // --- Detect group_index optional input ---
    const gert::StorageShape* groupIndexShapePtr = tilingContext_->GetInputShape(1);
    if (groupIndexShapePtr != nullptr) {
        const gert::Shape& groupIndexShape = groupIndexShapePtr->GetStorageShape();
        if (groupIndexShape.GetDimNum() == 1 && groupIndexShape.GetDim(0) > 0) {
            hasGroupIndex_ = 1;
            groupSize_ = groupIndexShape.GetDim(0);
        }
    }

    // --- Normalize negative dims ---
    if (activateDim_ < 0) {
        activateDim_ = activateDim_ + rank_;
    }
    if (axis_ < 0) {
        axis_ = axis_ + rank_;
    }

    // --- Compute SwiGLU shape ---
    // The activate_dim dimension must be even; SwiGLU halves it
    inputFullDim_ = inputShape.GetDim(activateDim_);
    inputHalfDim_ = inputFullDim_ / 2;

    // Build the "act_shape" (SwiGLU output shape) by halving activate_dim
    // Then compute preAxisSize, axisDimSize, postAxisSize relative to axis
    // Note: after SwiGLU, shape[activateDim_] = inputHalfDim_
    // We need to compute shape products for the axis dimension in the SwiGLU-ed shape

    // Build act_shape dims
    std::vector<int64_t> actShape;
    actShape.reserve(rank_);
    for (int64_t i = 0; i < rank_; i++) {
        if (i == activateDim_) {
            actShape.push_back(inputHalfDim_);
        } else {
            actShape.push_back(inputShape.GetDim(i));
        }
    }

    // Compute preAxisSize, axisDimSize, postAxisSize
    axisDimSize_ = actShape[axis_];
    preAxisSize_ = 1;
    for (int64_t i = 0; i < axis_; i++) {
        preAxisSize_ *= actShape[i];
    }
    postAxisSize_ = 1;
    for (int64_t i = axis_ + 1; i < rank_; i++) {
        postAxisSize_ *= actShape[i];
    }

    // totalRows: for axis=-1 (last dim), totalRows = preAxisSize (all dims before last)
    // for axis=-2, depends on the 2D view interpretation
    // We treat data as 2D: [preAxisSize, axisDimSize * postAxisSize] for axis=last
    // or [preAxisSize * axisDimSize, postAxisSize] for axis=non-last
    if (axis_ == rank_ - 1) {
        // axis is last dim
        totalRows_ = preAxisSize_;
    } else {
        // axis is non-last dim
        totalRows_ = preAxisSize_ * axisDimSize_;
    }

    // --- MX block parameters ---
    blockSizeNumInAxis_ = CeilDiv(axisDimSize_, BLOCK_SIZE);
    tailBlockSize_ = axisDimSize_ % BLOCK_SIZE;
    if (tailBlockSize_ == 0) {
        tailBlockSize_ = BLOCK_SIZE;
    }
    isPad_ = (axisDimSize_ % BLOCK_SIZE != 0) ? 1 : 0;

    // --- mxscale size computation ---
    // Total elements in output: product of all actShape dims
    int64_t totalActElements = 1;
    for (int64_t i = 0; i < rank_; i++) {
        totalActElements *= actShape[i];
    }
    // Number of MX blocks = totalActElements / axisDimSize * blockSizeNumInAxis
    // mxScaleSize = number of scale values = (totalActElements / axisDimSize) * blockSizeNumInAxis
    int64_t numScales = (totalActElements / axisDimSize_) * blockSizeNumInAxis_;
    mxScaleSize_ = numScales;  // each scale is 1 byte (fp8_e8m0)

    return ge::GRAPH_SUCCESS;
}

// ============================================================
// SwigluMxQuantTiling::CalcBasicBlockParams
// ============================================================
ge::graphStatus SwigluMxQuantTiling::CalcBasicBlockParams()
{
    // Determine basic block size based on normalized axis
    if (axis_ == rank_ - 1) {
        // axis is last dim: basic block 1x256
        basicBlockRows_ = BB_ROWS_AXIS_LAST;
        basicBlockCols_ = BB_COLS_AXIS_LAST;
    } else {
        // axis is non-last dim: basic block 64x128
        basicBlockRows_ = BB_ROWS_AXIS_NLAST;
        basicBlockCols_ = BB_COLS_AXIS_NLAST;
    }

    // Compute number of basic blocks in each direction
    if (axis_ == rank_ - 1) {
        // axis is last: rows = totalRows (preAxisSize), cols = axisDimSize (H or K)
        numBasicBlocksRow_ = totalRows_;  // each row is 1 basic block row
        numBasicBlocksCol_ = CeilDiv(axisDimSize_, basicBlockCols_);

        tailBasicBlockRows_ = 1;  // always exactly 1 row per basic block
        tailBasicBlockCols_ = axisDimSize_ % basicBlockCols_;
        if (tailBasicBlockCols_ == 0) {
            tailBasicBlockCols_ = basicBlockCols_;
        }
    } else {
        // axis is non-last: rows direction = axisDimSize, cols direction = postAxisSize
        numBasicBlocksRow_ = CeilDiv(axisDimSize_, basicBlockRows_);
        numBasicBlocksCol_ = CeilDiv(postAxisSize_, basicBlockCols_);

        tailBasicBlockRows_ = axisDimSize_ % basicBlockRows_;
        if (tailBasicBlockRows_ == 0) {
            tailBasicBlockRows_ = basicBlockRows_;
        }
        tailBasicBlockCols_ = postAxisSize_ % basicBlockCols_;
        if (tailBasicBlockCols_ == 0) {
            tailBasicBlockCols_ = basicBlockCols_;
        }
    }

    return ge::GRAPH_SUCCESS;
}

// ============================================================
// SwigluMxQuantTiling::CalcUbFactor
// ============================================================
ge::graphStatus SwigluMxQuantTiling::CalcUbFactor()
{
    // Get UB size from platform
    auto platformInfo = tilingContext_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    totalCoreNum_ = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());

    // Reserve some UB space for overhead
    constexpr int64_t UB_RESERVED = 2 * 1024;
    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED;

    if (axis_ == rank_ - 1) {
        // ==== Tail-axis path ====
        // Following DynamicMxQuantTailAxis tiling model:
        //   ubFactorRow_ = number of rows per UB load (dim0)
        //   ubFactorCol_ = number of MX blocks per row per UB load (dim1)
        //   blockFactor_ = outer loop iterations per core (row direction)
        //
        // Per UB load: ubFactorRow_ rows x ubFactorCol_ MX blocks
        // Elements per UB load = ubFactorRow_ * ubFactorCol_ * blockSize(32)
        // Memory per UB load:
        //   inQueue (DB): 2 * (ubFactorRow * ubFactorCol * 32 * sizeof(T)) * 2  (gate+up, double-buffer)
        //   swigluBuffer: ubFactorRow * ubFactorCol * 32 * sizeof(bf16)
        //   outQueue (DB): ubFactorRow * ubFactorCol * 32 * outputElemBytes * 2
        //   mxScaleQueue (DB): ubFactorRow * ubFactorCol * 2
        //   halfScale work: loopNum * 8 * 2

        // Start with ubFactorCol = blockSizeNumInAxis (all MX blocks per row)
        ubFactorCol_ = blockSizeNumInAxis_;

        // Calculate UB budget per row.
        // Must match kernel Init buffer allocation exactly:
        //   inQueue (DB):          2 * align(R*E*sizeof(T)) * 2   (gate+up, double buffer)
        //   outQueue (DB):         align(FP4:R*E/2, FP8:R*E) * 2
        //   mxScaleQueue (DB):     align(R*N, 32) * 2
        //   swigluBuffer:          align(R*E*sizeof(bf16))
        //   maxExpBuffer:          align(R*N*sizeof(bf16))
        //   maxhalfScaleBuffer:    align(R*N*sizeof(bf16))
        //   outBuffer:             align(FP4:R*E/2, FP8:R*E)
        //
        // Per-row contribution (approximate, ignoring alignment overhead):
        int64_t elemsPerRow = ubFactorCol_ * MX_BLOCK_SIZE;
        int64_t scalesPerRow = ubFactorCol_;

        // inQueue: gate+up, double buffer
        int64_t inputPerRow = elemsPerRow * BYTES_PER_INPUT_ELEM * 2 * DB_BUFFER;
        // outQueue: double buffer
        int64_t outputPerRow;
        if (IsFp4(dstType_)) {
            outputPerRow = elemsPerRow / 2 * DB_BUFFER;
        } else {
            outputPerRow = elemsPerRow * DB_BUFFER;
        }
        // mxScaleQueue: double buffer
        int64_t scaleQueuePerRow = AlignUp(scalesPerRow, 32) * DB_BUFFER;
        // swigluBuffer: bf16, no double buffer
        int64_t swigluPerRow = elemsPerRow * BYTES_PER_BF16_ELEM;
        // maxExpBuffer + maxhalfScaleBuffer: each N*sizeof(bf16), no double buffer
        int64_t workBufPerRow = scalesPerRow * BYTES_PER_BF16_ELEM * 2;
        // outBuffer: same size as outQueue single buffer, no double buffer
        int64_t outBufPerRow;
        if (IsFp4(dstType_)) {
            outBufPerRow = elemsPerRow / 2;
        } else {
            outBufPerRow = elemsPerRow;
        }

        int64_t ubPerRow = inputPerRow + outputPerRow + scaleQueuePerRow +
                           swigluPerRow + workBufPerRow + outBufPerRow;

        if (ubPerRow > 0 && availableUb > 0) {
            int64_t maxRows = availableUb / ubPerRow;
            if (maxRows <= 0) {
                // Single row with all MX blocks doesn't fit; reduce ubFactorCol
                ubFactorCol_ = 1;
                int64_t elemsPerBlock = MX_BLOCK_SIZE;
                int64_t ubPerMxBlock =
                    elemsPerBlock * BYTES_PER_INPUT_ELEM * 2 * DB_BUFFER +    // inQueue
                    (IsFp4(dstType_) ? elemsPerBlock / 2 : elemsPerBlock) * DB_BUFFER +  // outQueue
                    AlignUp(1, 32) * DB_BUFFER +                              // mxScaleQueue
                    elemsPerBlock * BYTES_PER_BF16_ELEM +                     // swigluBuffer
                    1 * BYTES_PER_BF16_ELEM * 2 +                            // maxExp + halfScale
                    (IsFp4(dstType_) ? elemsPerBlock / 2 : elemsPerBlock);    // outBuffer
                maxRows = (ubPerMxBlock > 0) ? (availableUb / ubPerMxBlock) : 1;
                if (maxRows <= 0) {
                    maxRows = 1;
                }
            }
            ubFactorRow_ = std::min(maxRows, totalRows_);
        } else {
            ubFactorRow_ = 1;
            ubFactorCol_ = blockSizeNumInAxis_;
        }

        // Tail UB factors (same for now; tail core may have fewer rows)
        tailUbFactorRow_ = ubFactorRow_;
        tailUbFactorCol_ = ubFactorCol_;

        // Full-load check
        isFullLoad_ = (ubFactorRow_ >= totalRows_ && ubFactorCol_ >= blockSizeNumInAxis_);

    } else {
        // ==== Non-tail-axis path ====
        // (kept for future use, same logic as before)
        int64_t bbInputBytes = basicBlockRows_ * basicBlockCols_ * BYTES_PER_INPUT_ELEM * 2;
        int64_t bbSwigluBytes = basicBlockRows_ * basicBlockCols_ * BYTES_PER_BF16_ELEM;
        int64_t bbOutputBytes;
        if (IsFp4(dstType_)) {
            bbOutputBytes = basicBlockRows_ * CeilDiv(basicBlockCols_, BYTES_PER_FP4_ELEM_NUM);
        } else {
            bbOutputBytes = basicBlockRows_ * basicBlockCols_ * BYTES_PER_FP8_ELEM;
        }
        int64_t bbScalesNum = CeilDiv(basicBlockRows_, MX_BLOCK_SIZE) * basicBlockCols_;
        int64_t bbScaleBytes = bbScalesNum * BYTES_PER_SCALE;
        int64_t bbWorkBytes = bbScalesNum * 2 * BYTES_PER_WORK_ELEM;

        int64_t perBasicBlockUb = bbInputBytes * DB_BUFFER + bbOutputBytes * DB_BUFFER +
                                  AlignUp(bbScaleBytes, 32) * DB_BUFFER + bbSwigluBytes + bbWorkBytes;

        if (perBasicBlockUb > 0) {
            int64_t maxBBs = availableUb / perBasicBlockUb;
            if (maxBBs <= 0) {
                maxBBs = 1;
            }
            ubFactorRow_ = 1;
            ubFactorCol_ = std::min(maxBBs, numBasicBlocksCol_);
        } else {
            ubFactorRow_ = 1;
            ubFactorCol_ = 1;
        }

        tailUbFactorRow_ = ubFactorRow_;
        tailUbFactorCol_ = ubFactorCol_;

        isFullLoad_ = (ubFactorRow_ >= numBasicBlocksRow_ && ubFactorCol_ >= numBasicBlocksCol_);
    }

    return ge::GRAPH_SUCCESS;
}

// ============================================================
// SwigluMxQuantTiling::CalcMultiCoreParams
// ============================================================
ge::graphStatus SwigluMxQuantTiling::CalcMultiCoreParams()
{
    if (totalCoreNum_ <= 0) {
        return ge::GRAPH_FAILED;
    }

    isSplitDim1_ = 0;
    cutNumberForDim1_ = 0;
    dim1EachCoreForSplitDim1_ = 0;

    if (axis_ == rank_ - 1) {
        // ==== Tail-axis path ====
        // Following DynamicMxQuantTailAxis pattern:
        //   Parallelize along rows (totalRows_ = preAxisSize_).
        //   Each core processes coreDim0RowCount_ = ubFactorRow_ * blockFactor_ rows.
        //   blockFactor_ = number of dim0 loop iterations per core.
        //
        // Rows per core = ubFactorRow_ * blockFactor_
        // Total cores needed = ceil(totalRows_ / (ubFactorRow_ * blockFactor_))
        // We want usedCoreNum cores to cover all rows.

        // Number of UB-load batches needed = ceil(totalRows_ / ubFactorRow_)
        int64_t totalBatches = CeilDiv(totalRows_, ubFactorRow_);

        if (hasGroupIndex_) {
            // With group_index, each group computes MX scales independently.
            // Use single core to avoid cross-core group boundary issues.
            // The kernel handles group iteration internally.
            usedCoreNum_ = 1;
        } else {
            usedCoreNum_ = std::min(totalBatches, totalCoreNum_);
        }
        if (usedCoreNum_ <= 0) {
            usedCoreNum_ = 1;
        }

        // blockFactor_ = number of dim0 loop iterations per normal core
        blockFactor_ = CeilDiv(totalBatches, usedCoreNum_);

        // tailBlockFactor_ = dim0 iterations for the last core
        tailBlockFactor_ = totalBatches - blockFactor_ * (usedCoreNum_ - 1);
        if (tailBlockFactor_ <= 0) {
            tailBlockFactor_ = blockFactor_;
        }

        // Tail UB row factor: the last batch of the last core may have fewer rows
        int64_t totalRowsLastCore = totalRows_ - blockFactor_ * ubFactorRow_ * (usedCoreNum_ - 1);
        int64_t lastBatchRows = totalRowsLastCore - (tailBlockFactor_ - 1) * ubFactorRow_;
        if (lastBatchRows > 0 && lastBatchRows < ubFactorRow_) {
            tailUbFactorRow_ = lastBatchRows;
        } else {
            tailUbFactorRow_ = ubFactorRow_;
        }

    } else {
        // ==== Non-tail-axis path ====
        int64_t parallelDim = preAxisSize_ * numBasicBlocksRow_;

        usedCoreNum_ = std::min(parallelDim, totalCoreNum_);
        if (usedCoreNum_ <= 0) {
            usedCoreNum_ = 1;
        }

        blockFactor_ = CeilDiv(parallelDim, usedCoreNum_);
        tailBlockFactor_ = parallelDim - blockFactor_ * (usedCoreNum_ - 1);
        if (tailBlockFactor_ <= 0) {
            tailBlockFactor_ = blockFactor_;
        }

        if (parallelDim < totalCoreNum_ && numBasicBlocksCol_ > 1) {
            int64_t remainingCores = totalCoreNum_ / parallelDim;
            if (remainingCores > 1) {
                isSplitDim1_ = 1;
                cutNumberForDim1_ = std::min(remainingCores, numBasicBlocksCol_);
                dim1EachCoreForSplitDim1_ = CeilDiv(numBasicBlocksCol_, cutNumberForDim1_);
                usedCoreNum_ = parallelDim * cutNumberForDim1_;
                blockFactor_ = 1;
                tailBlockFactor_ = 1;
            }
        }
    }

    return ge::GRAPH_SUCCESS;
}

// ============================================================
// SwigluMxQuantTiling::CalcTilingKey
// ============================================================
ge::graphStatus SwigluMxQuantTiling::CalcTilingKey()
{
    // Thousands digit: input dtype
    int64_t thousandDigit = (inputDtype_ == ge::DT_BF16) ? 2 : 1;

    // Hundreds digit: output dtype
    int64_t hundredDigit = DstTypeToHundredDigit(dstType_);

    // Tens digit: strategy (activate_dim + axis combination)
    // activate_dim is stored as normalized (0-based) index
    // For the encoding: actdim=-1 means last dim, actdim=-2 means second-to-last
    // We use the original (pre-normalization) values for the encoding
    int64_t origActivateDim = activateDim_;
    int64_t origAxis = axis_;
    // Convert back to relative form for encoding
    bool actIsLast = (origActivateDim == rank_ - 1);
    bool axisIsLast = (origAxis == rank_ - 1);

    int64_t tenDigit;
    if (actIsLast && axisIsLast) {
        tenDigit = 0;   // actdim=-1, axis=-1
    } else if (actIsLast && !axisIsLast) {
        tenDigit = 1;   // actdim=-1, axis=-2
    } else if (!actIsLast && axisIsLast) {
        tenDigit = 2;   // actdim=-2, axis=-1
    } else {
        tenDigit = 3;   // actdim=-2, axis=-2
    }

    // Ones digit: path
    // 0 = standard (non-full-load, even scale)
    // 1 = odd-scale (non-full-load)
    // 4 = full-load
    // 5 = full-load + odd-scale
    bool isOddScale = (blockSizeNumInAxis_ % 2 != 0);
    int64_t onesDigit;
    if (isFullLoad_ && isOddScale) {
        onesDigit = 5;
    } else if (isFullLoad_) {
        onesDigit = 4;
    } else if (isOddScale) {
        onesDigit = 1;
    } else {
        onesDigit = 0;
    }

    tilingKey_ = thousandDigit * TILING_KEY_THOUSAND +
                 hundredDigit * TILING_KEY_HUNDRED +
                 tenDigit * TILING_KEY_TEN +
                 onesDigit;

    return ge::GRAPH_SUCCESS;
}

// ============================================================
// SwigluMxQuantTiling::SetTilingData
// ============================================================
ge::graphStatus SwigluMxQuantTiling::SetTilingData()
{
    SwigluMxQuantTilingData tilingData;

    // Core allocation
    tilingData.set_totalCoreNum(totalCoreNum_);
    tilingData.set_usedCoreNum(usedCoreNum_);
    tilingData.set_blockFactor(blockFactor_);
    tilingData.set_tailBlockFactor(tailBlockFactor_);

    // Basic block parameters
    tilingData.set_basicBlockRows(basicBlockRows_);
    tilingData.set_basicBlockCols(basicBlockCols_);
    tilingData.set_numBasicBlocksRow(numBasicBlocksRow_);
    tilingData.set_numBasicBlocksCol(numBasicBlocksCol_);

    // UB capacity parameters
    tilingData.set_ubFactorRow(ubFactorRow_);
    tilingData.set_ubFactorCol(ubFactorCol_);
    tilingData.set_tailUbFactorRow(tailUbFactorRow_);
    tilingData.set_tailUbFactorCol(tailUbFactorCol_);

    // Operator parameters
    tilingData.set_activateDim(activateDim_);
    tilingData.set_axis(axis_);
    tilingData.set_dstType(dstType_);
    tilingData.set_roundMode(roundMode_);
    tilingData.set_scaleAlg(scaleAlg_);
    tilingData.set_blockSize(BLOCK_SIZE);

    // Shape information
    tilingData.set_inputHalfDim(inputHalfDim_);
    tilingData.set_inputFullDim(inputFullDim_);
    tilingData.set_preAxisSize(preAxisSize_);
    tilingData.set_postAxisSize(postAxisSize_);
    tilingData.set_blockSizeNumInAxis(blockSizeNumInAxis_);

    // Padding / tail block
    tilingData.set_isPad(isPad_);
    tilingData.set_tailBlockSize(tailBlockSize_);
    tilingData.set_tailBasicBlockRows(tailBasicBlockRows_);
    tilingData.set_tailBasicBlockCols(tailBasicBlockCols_);
    tilingData.set_mxScaleSize(mxScaleSize_);

    // TilingKey
    tilingData.set_tilingKey(tilingKey_);

    // Dim1 split
    tilingData.set_isSplitDim1(isSplitDim1_);
    tilingData.set_cutNumberForDim1(cutNumberForDim1_);
    tilingData.set_dim1EachCoreForSplitDim1(dim1EachCoreForSplitDim1_);

    // Tail axis flag
    tilingData.set_isTailAxis((axis_ == rank_ - 1) ? 1 : 0);

    // Reserved
    tilingData.set_maxDtypeValue(maxDtypeValue_);

    // SwiGLU mode params
    tilingData.set_activateLeft(activateLeft_ ? 1 : 0);
    tilingData.set_swigluMode(swigluMode_);
    tilingData.set_clampLimit(clampLimit_);
    tilingData.set_gluAlpha(gluAlpha_);
    tilingData.set_gluBias(gluBias_);

    // Group index support
    tilingData.set_groupSize(groupSize_);
    tilingData.set_groupMode(groupMode_);
    tilingData.set_hasGroupIndex(hasGroupIndex_);

    // Save tiling data to buffer
    auto rawTilingData = tilingContext_->GetRawTilingData();
    if (rawTilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (tilingData.GetDataSize() > rawTilingData->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());

    // Set context parameters
    tilingContext_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_));
    tilingContext_->SetTilingKey(static_cast<uint64_t>(tilingKey_));

    // Workspace
    size_t* workspaces = tilingContext_->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = WORKSPACE_SIZE;
    }

    return ge::GRAPH_SUCCESS;
}

// ============================================================
// SwigluMxQuantTiling::RunTiling
// ============================================================
ge::graphStatus SwigluMxQuantTiling::RunTiling()
{
    ge::graphStatus ret;

    ret = ReadShapeAndAttrs();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // Validate: scale_alg=1 (cuBLAS) only supported for FP8 output types
    if (scaleAlg_ == 1 && IsFp4(dstType_)) {
        return ge::GRAPH_FAILED;
    }

    ret = CalcBasicBlockParams();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = CalcUbFactor();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = CalcMultiCoreParams();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = CalcTilingKey();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = SetTilingData();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    return ge::GRAPH_SUCCESS;
}

// ============================================================
// Tiling entry function
// ============================================================
static ge::graphStatus TilingForSwigluMxQuant(gert::TilingContext* context)
{
    SwigluMxQuantTiling tiling(context);
    return tiling.RunTiling();
}

// ============================================================
// TilingPrepare: populate CompileInfo with hardware parameters
// ============================================================
ge::graphStatus TilingPrepareForSwigluMxQuant(gert::TilingParseContext* context)
{
    auto info = context->GetCompiledInfo<SwigluMxQuantCompileInfo>();
    if (info == nullptr) {
        return ge::GRAPH_FAILED;
    }
    fe::PlatFormInfos* platInfo = context->GetPlatformInfo();
    if (platInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platInfo);
    info->coreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, info->ubSize);
    return ge::GRAPH_SUCCESS;
}

// ============================================================
// Register tiling interface
// ============================================================
IMPL_OP_OPTILING(SwigluMxQuant)
    .Tiling(TilingForSwigluMxQuant)
    .TilingParse<SwigluMxQuantCompileInfo>(TilingPrepareForSwigluMxQuant);

}  // namespace optiling
