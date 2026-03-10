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
 * \file swiglu_mx_quant_tiling_arch35.h
 * \brief Tiling data structure and parameters for SwiGLU + MX quantization
 */

#ifndef QUANT_SWIGLU_MX_QUANT_TILING_ARCH35_H
#define QUANT_SWIGLU_MX_QUANT_TILING_ARCH35_H

#include <cstdint>
#include <vector>
#include <string>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "../../op_kernel/arch35/swiglu_mx_quant_tiling_data.h"

namespace optiling {
using namespace Ops::NN::Optiling;

// CompileInfo structure
struct SwigluMxQuantCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

// TilingParam structure
struct SwigluMxQuantTilingParam {
    int64_t ubSize{0};
    uint32_t vfLen{0};
    uint32_t workspaceSize{0};
    bool activateLeft{false};
    int64_t activateDim{-1};
    int64_t swigluMode{0};
    float clampLimit{7.0f};
    float gluAlpha{1.702f};
    float gluBias{1.0f};
    int64_t axis{-1};
    int64_t dstType{40};
    int64_t roundMode{4};  // MODE_RINT
    int64_t blockSize{32};
    int64_t scaleAlg{0};
    float maxDtypeValue{0.0f};
    int64_t groupMode{0};
    int64_t groupIndexType{0};  // 0=不存在, 1=int32, 2=int64
    int64_t inputDimX{0};
    int64_t inputDimY{0};
    int64_t outputDimX{0};
    int64_t basicX{256};
    int64_t basicY{1};
    int64_t maxBasicNumUbDimX{0};
    int64_t maxBasicNumUbDimY{0};
    int64_t ubLoopPerRow{0};
    int64_t ubTailPerRow{0};
    int64_t isFullLoad{0};
    int64_t usedCoreNum{0};
    int64_t tilingKey{1000};  // Updated base value to 1000

    // Inter-core split parameters
    int64_t frontCoreNum{0};
    int64_t frontCoreBasicNumDimY{0};
    int64_t frontCoreLoopTimes{0};
    int64_t frontCoreLastLoopBasicNum{0};
    int64_t tailCoreBasicNumDimY{0};
    int64_t tailCoreLoopTimes{0};
    int64_t tailCoreLastLoopBasicNum{0};
};

// Round mode enumeration
enum class RoundModeList {
    MODE_ROUND = 0,
    MODE_FLOOR = 1,
    MODE_CEIL = 2,
    MODE_TRUNC = 3,
    MODE_RINT = 4,
    MODE_HYPER = 5,
    MODE_UNDEFINED = -1,
};

// Static helper function declarations
static ge::graphStatus CheckDtype(const gert::TilingContext* context);
static ge::graphStatus GetAttr(const gert::TilingContext* context, SwigluMxQuantTilingParam& tilingParam);
static ge::graphStatus CheckShape(const gert::TilingContext* context);
static ge::graphStatus SetTilingParams(const gert::TilingContext* context, SwigluMxQuantTilingParam& tilingParam);
static void SetTilingData(const SwigluMxQuantTilingParam& tilingParam,
                   SwigluMxQuantTilingData& tilingData);
static void SetTilingKey(SwigluMxQuantTilingParam& tilingParam);
static void PrintTilingData(const gert::TilingContext* context, const SwigluMxQuantTilingData& tilingData);
static RoundModeList GetRoundMode(const std::string& roundMode);

// Main tiling function
ge::graphStatus Tiling4SwigluMxQuant(gert::TilingContext* context);

// TilingPrepare function
ge::graphStatus TilingPrepare4SwigluMxQuant(gert::TilingParseContext* context);

} // namespace optiling
#endif // QUANT_SWIGLU_MX_QUANT_TILING_ARCH35_H

