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
 * \file SwigluMxQuant_tiling_arch35.h
 * \brief Tiling class declaration and CompileInfo for SwigluMxQuant operator (arch35).
 */

#ifndef SWIGLU_MX_QUANT_TILING_ARCH35_H
#define SWIGLU_MX_QUANT_TILING_ARCH35_H

#include <cstdint>
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling {

// ============================================================
// Tiling struct definition using CANN macros
// OPC auto-generates a kernel-compatible version from this registration.
// ============================================================
BEGIN_TILING_DATA_DEF(SwigluMxQuantTilingData)
    // Core allocation
    TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);
    TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(int64_t, blockFactor);
    TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);

    // Basic block parameters
    TILING_DATA_FIELD_DEF(int64_t, basicBlockRows);
    TILING_DATA_FIELD_DEF(int64_t, basicBlockCols);
    TILING_DATA_FIELD_DEF(int64_t, numBasicBlocksRow);
    TILING_DATA_FIELD_DEF(int64_t, numBasicBlocksCol);

    // UB capacity parameters (in basic block units)
    TILING_DATA_FIELD_DEF(int64_t, ubFactorRow);
    TILING_DATA_FIELD_DEF(int64_t, ubFactorCol);
    TILING_DATA_FIELD_DEF(int64_t, tailUbFactorRow);
    TILING_DATA_FIELD_DEF(int64_t, tailUbFactorCol);

    // Operator parameters
    TILING_DATA_FIELD_DEF(int64_t, activateDim);
    TILING_DATA_FIELD_DEF(int64_t, axis);
    TILING_DATA_FIELD_DEF(int64_t, dstType);
    TILING_DATA_FIELD_DEF(int64_t, roundMode);
    TILING_DATA_FIELD_DEF(int64_t, scaleAlg);
    TILING_DATA_FIELD_DEF(int64_t, blockSize);

    // Shape information
    TILING_DATA_FIELD_DEF(int64_t, inputHalfDim);
    TILING_DATA_FIELD_DEF(int64_t, inputFullDim);
    TILING_DATA_FIELD_DEF(int64_t, preAxisSize);
    TILING_DATA_FIELD_DEF(int64_t, postAxisSize);
    TILING_DATA_FIELD_DEF(int64_t, blockSizeNumInAxis);

    // Padding / tail block
    TILING_DATA_FIELD_DEF(int64_t, isPad);
    TILING_DATA_FIELD_DEF(int64_t, tailBlockSize);
    TILING_DATA_FIELD_DEF(int64_t, tailBasicBlockRows);
    TILING_DATA_FIELD_DEF(int64_t, tailBasicBlockCols);
    TILING_DATA_FIELD_DEF(int64_t, mxScaleSize);

    // TilingKey
    TILING_DATA_FIELD_DEF(int64_t, tilingKey);

    // Dim1 split
    TILING_DATA_FIELD_DEF(int64_t, isSplitDim1);
    TILING_DATA_FIELD_DEF(int64_t, cutNumberForDim1);
    TILING_DATA_FIELD_DEF(int64_t, dim1EachCoreForSplitDim1);

    // Tail axis flag
    TILING_DATA_FIELD_DEF(int64_t, isTailAxis);

    // Reserved
    TILING_DATA_FIELD_DEF(float, maxDtypeValue);

    // SwiGLU mode params
    TILING_DATA_FIELD_DEF(int64_t, activateLeft);
    TILING_DATA_FIELD_DEF(int64_t, swigluMode);
    TILING_DATA_FIELD_DEF(float, clampLimit);
    TILING_DATA_FIELD_DEF(float, gluAlpha);
    TILING_DATA_FIELD_DEF(float, gluBias);

    // Group index support
    TILING_DATA_FIELD_DEF(int64_t, groupSize);
    TILING_DATA_FIELD_DEF(int64_t, groupMode);
    TILING_DATA_FIELD_DEF(int64_t, hasGroupIndex);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SwigluMxQuant, SwigluMxQuantTilingData)

struct SwigluMxQuantCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

class SwigluMxQuantTiling {
public:
    explicit SwigluMxQuantTiling(gert::TilingContext* context) : tilingContext_(context) {}
    ge::graphStatus RunTiling();

private:
    ge::graphStatus ReadShapeAndAttrs();
    ge::graphStatus CalcBasicBlockParams();
    ge::graphStatus CalcUbFactor();
    ge::graphStatus CalcMultiCoreParams();
    ge::graphStatus CalcTilingKey();
    ge::graphStatus SetTilingData();

    gert::TilingContext* tilingContext_;

    // Shape info (after SwiGLU half)
    int64_t rank_ = 0;
    int64_t totalRows_ = 0;       // product of all dims except the quant-relevant dims
    int64_t inputHalfDim_ = 0;    // H (after SwiGLU halving on activate_dim)
    int64_t inputFullDim_ = 0;    // 2H (original activate_dim size)
    int64_t preAxisSize_ = 1;     // product of dims before axis (after SwiGLU shape)
    int64_t postAxisSize_ = 1;    // product of dims after axis (after SwiGLU shape)
    int64_t axisDimSize_ = 0;     // dimension along axis (after SwiGLU)

    // Attrs
    int64_t activateDim_ = -1;
    int64_t axis_ = -1;
    int64_t dstType_ = 40;
    int64_t roundMode_ = 4;       // default rint
    int64_t scaleAlg_ = 0;
    float maxDtypeValue_ = 0.0f;

    // Input dtype
    ge::DataType inputDtype_ = ge::DT_FLOAT16;

    // Basic block
    int64_t basicBlockRows_ = 1;
    int64_t basicBlockCols_ = 256;
    int64_t numBasicBlocksRow_ = 0;
    int64_t numBasicBlocksCol_ = 0;
    int64_t tailBasicBlockRows_ = 0;
    int64_t tailBasicBlockCols_ = 0;

    // UB factor
    int64_t ubFactorRow_ = 0;
    int64_t ubFactorCol_ = 0;
    int64_t tailUbFactorRow_ = 0;
    int64_t tailUbFactorCol_ = 0;

    // Multi-core
    int64_t totalCoreNum_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t tailBlockFactor_ = 0;

    // MX block
    static constexpr int64_t BLOCK_SIZE = 32;
    int64_t blockSizeNumInAxis_ = 0;
    int64_t tailBlockSize_ = 0;
    int64_t isPad_ = 0;
    int64_t mxScaleSize_ = 0;

    // Dim1 split
    int64_t isSplitDim1_ = 0;
    int64_t cutNumberForDim1_ = 0;
    int64_t dim1EachCoreForSplitDim1_ = 0;

    // Tiling key
    int64_t tilingKey_ = 0;

    // Full load flag
    bool isFullLoad_ = false;

    // SwiGLU mode params
    bool activateLeft_ = false;
    int64_t swigluMode_ = 0;
    float clampLimit_ = 7.0f;
    float gluAlpha_ = 1.702f;
    float gluBias_ = 1.0f;

    // Group index
    int64_t groupSize_ = 0;
    int64_t groupMode_ = 0;
    int64_t hasGroupIndex_ = 0;
};

}  // namespace optiling
#endif  // SWIGLU_MX_QUANT_TILING_ARCH35_H
