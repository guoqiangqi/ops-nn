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
 * \file swi_glu_mx_quant_tiling_arch35.h
 * \brief Tiling data structure and parameters for SwiGLU + MX quantization
 */

#ifndef QUANT_SWI_GLU_MX_QUANT_TILING_ARCH35_H
#define QUANT_SWI_GLU_MX_QUANT_TILING_ARCH35_H

#include <cstdint>
#include <vector>
#include <string>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"

namespace optiling {
using namespace Ops::NN::Optiling;

// Tiling data structure for SwiGluMxQuant
BEGIN_TILING_DATA_DEF(SwiGluMxQuantTilingData)
    // Basic parameters
    TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);         // Total number of cores
    TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);          // Actual number of cores used

    // Data shape information
    TILING_DATA_FIELD_DEF(int64_t, inputDimX);            // Input x -1 axis dimension
    TILING_DATA_FIELD_DEF(int64_t, inputDimY);            // Input x -2 axis dimension
    TILING_DATA_FIELD_DEF(int64_t, outputDimX);           // Output y -1 axis dimension

    // Memory allocation parameters
    TILING_DATA_FIELD_DEF(int64_t, basicX);               // Basic block -1 axis element count
    TILING_DATA_FIELD_DEF(int64_t, basicY);               // Basic block -2 axis element count
    TILING_DATA_FIELD_DEF(int64_t, maxBasicNumUbDimX);    // Number of basic blocks in -1 axis per UB iteration
    TILING_DATA_FIELD_DEF(int64_t, maxBasicNumUbDimY);    // Number of basic blocks in -2 axis per UB iteration
    TILING_DATA_FIELD_DEF(int64_t, ubLoopPerRow);         // UB loops per row for non-full-load scenario
    TILING_DATA_FIELD_DEF(int64_t, ubTailPerRow);         // Tail elements per row for non-full-load scenario

    // Inter-core split parameters
    TILING_DATA_FIELD_DEF(int64_t, frontCoreBasicNumDimY);   // Front cores: basic blocks in -2 axis
    TILING_DATA_FIELD_DEF(int64_t, frontCoreLoopTimes);      // Front cores: loop times
    TILING_DATA_FIELD_DEF(int64_t, frontCoreLastLoopBasicNum); // Front cores: basic blocks in last loop
    TILING_DATA_FIELD_DEF(int64_t, tailCoreBasicNumDimY);    // Tail core: basic blocks in -2 axis
    TILING_DATA_FIELD_DEF(int64_t, tailCoreLoopTimes);       // Tail core: loop times
    TILING_DATA_FIELD_DEF(int64_t, tailCoreLastLoopBasicNum); // Tail core: basic blocks in last loop

    // SwiGLU related parameters
    TILING_DATA_FIELD_DEF(int64_t, activateLeft);         // SwiGLU left/right activation (reserved)
    TILING_DATA_FIELD_DEF(int64_t, swiGluMode);           // SwiGLU or variant mode (reserved)
    TILING_DATA_FIELD_DEF(int64_t, clampLimit);           // Clamp limit for SwiGLU variant (reserved)
    TILING_DATA_FIELD_DEF(int64_t, gluAlpha);             // Alpha for SwiGLU variant (reserved)
    TILING_DATA_FIELD_DEF(int64_t, gluBias);              // Bias for SwiGLU variant (reserved)

    // Quantization related parameters
    TILING_DATA_FIELD_DEF(int64_t, dstType);              // Target quantization type
    TILING_DATA_FIELD_DEF(int64_t, roundMode);            // Rounding mode
    TILING_DATA_FIELD_DEF(int64_t, blockSize);            // Block size for quantization
    TILING_DATA_FIELD_DEF(int64_t, scaleAlg);             // Scale algorithm (0=OCP/cuBLAS, 1=Max Only)

    // TilingKey
    TILING_DATA_FIELD_DEF(uint64_t, tilingKey);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SwiGluMxQuant, SwiGluMxQuantTilingData)

struct SwiGluMxQuantCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct SwiGluMxQuantTilingParam {
    int64_t totalCoreNum{0};
    int64_t ubSize{0};
    uint32_t vfLen{0};
    uint32_t workspaceSize{0};
    int64_t activateDim{-1};
    int64_t axis{-1};
    int64_t roundMode{0};
    int64_t dstType{0};
    int64_t blockSize{32};
    int64_t scaleAlg{0};
    int64_t inputDimX{0};
    int64_t inputDimY{0};
    int64_t outputDimX{0};
    int64_t basicX{256};
    int64_t basicY{1};
    int64_t maxBasicNumUbDimX{0};
    int64_t maxBasicNumUbDimY{0};
    int64_t ubLoopPerRow{0};
    int64_t ubTailPerRow{0};
    int64_t usedCoreNum{0};
    int64_t tilingKey{100};

    // Inter-core split parameters
    int64_t frontCoreBasicNumDimY{0};
    int64_t frontCoreLoopTimes{0};
    int64_t frontCoreLastLoopBasicNum{0};
    int64_t tailCoreBasicNumDimY{0};
    int64_t tailCoreLoopTimes{0};
    int64_t tailCoreLastLoopBasicNum{0};
};

enum class RoundModeList {
    MODE_ROUND = 0,
    MODE_FLOOR = 1,
    MODE_CEIL = 2,
    MODE_TRUNC = 3,
    MODE_RINT = 4,
    MODE_HYBRID = 5,
    MODE_UNDEFINED = -1,
};

class SwiGluMxQuantTiling : public TilingBaseClass {
public:
    explicit SwiGluMxQuantTiling(gert::TilingContext* context) : TilingBaseClass(context)
    {}
    ~SwiGluMxQuantTiling() override
    {}

    const std::string nodeName = "SwiGluMxQuant";
    SwiGluMxQuantTilingData tilingData;
    SwiGluMxQuantTilingParam tilingParams;

    ge::graphStatus CheckDtype();
    ge::graphStatus GetAttr();
    ge::graphStatus CheckShape();
    ge::graphStatus SetTilingParams();
    void SetTilingData();
    void SetTilingKey();
    void PrintTilingData();
    RoundModeList GetRoundMode(const std::string& roundMode);

protected:
    // Order: GetShapeAttrsInfo->GetPlatformInfo->
    //        IsCapable->DoOpTiling->DoLibApiTiling->
    //        GetWorkspaceSize->PostTiling->GetTilingKey
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
};

} // namespace optiling
#endif // QUANT_SWI_GLU_MX_QUANT_TILING_ARCH35_H
