/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_situ_mx_quant_tiling_arch35.h
 * \brief Tiling for GroupedSituMxQuant, ported from cann-recipes-infer
 *        TilingForGroupedSituMxQuant (whole-row single chunk, row-level core
 *        dispatch, sparse validRows resolved in-kernel), ops-nn class style.
 */

#ifndef QUANT_GROUPED_SITU_MX_QUANT_TILING_ARCH35_H
#define QUANT_GROUPED_SITU_MX_QUANT_TILING_ARCH35_H

#include <cstdint>
#include <string>
#include <set>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "../../op_kernel/arch35/grouped_situ_mx_quant_tiling_data.h"

namespace optiling {

// ==================== CompileInfo ====================
// Cached platform info, so tiling still works when the SuperKernel JIT /
// tiling-sink path calls TilingFor* with a null runtime PlatformInfo.
// Field set mirrors recipes GroupedSituMxQuantCompileInfo (incl. socVersion).
struct GroupedSituMxQuantCompileInfo {
    int64_t totalCoreNum{0};
    int64_t ubSize{0};
    platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND950;
};

// ==================== Input Info ====================
struct GroupedSituMxQuantInputInfo {
    int64_t dimNum{0};
    int64_t totalRows{1}; // product of leading dims (may include padding tail)
    int64_t lastDim{0};   // 2*EPR
};

// ==================== Output Info ====================
// Output dtypes are fixed by the def registration (y = e4m3fn, y_scale = e8m0);
// ValidateOutput is an early-error defense in depth (same rejection set as the
// def combination / simplifiedKey matching, one layer earlier, owner decision).
struct GroupedSituMxQuantOutputInfo {
    ge::DataType yDtype{ge::DT_UNDEFINED};
    ge::DataType y_scaleDtype{ge::DT_UNDEFINED};
};

// ==================== Attr Params ====================
struct GroupedSituMxQuantAttrParam {
    float beta{1.0f};
    float linearBeta{1.0f};
    bool highPrecision{false};
    bool activateLeft{false}; // false -> gate second half (situ normal), true -> gate first half (recipes)
    // Extension attrs (situ_mx_quant caliber): validated-only for now — each
    // supports exactly one value, none reaches the kernel.
    int64_t axis{-1};
    int64_t quantMode{0};
    int64_t dstType{36};
    float dstTypeMax{0.0f};
    std::string roundMode{"rint"};
};

// ==================== Tiling Class ====================
class GroupedSituMxQuantRegbaseTiling {
public:
    explicit GroupedSituMxQuantRegbaseTiling(gert::TilingContext* context) : context_(context) {};

    ge::graphStatus GetNpuInfo();
    ge::graphStatus ParseAttrs();
    ge::graphStatus ValidateInput();
    ge::graphStatus ValidateOutput();
    ge::graphStatus CalculateTiling();
    ge::graphStatus FillTilingData();
    void SetTilingKeyAndCore();
    void PrintTilingData() const;

private:
    GroupedSituMxQuantCompileInfo compileInfo_;
    GroupedSituMxQuantInputInfo inputInfo_;
    GroupedSituMxQuantOutputInfo outputInfo_;
    GroupedSituMxQuantAttrParam attrParam_;

    // tiling results (recipes caliber)
    int64_t epr_ = 0;             // EPR = lastDim / 2
    int64_t totalElements_ = 0;   // totalRows * EPR
    int64_t chunkElements_ = 0;   // min(EPR, MAX_TILE_COLS) = whole-row chunk
    int64_t groupIndexCount_ = 0; // group_index length (values stay on device)
    int64_t fullRowsMode_ = 0;    // 1 = optional group_index absent -> all rows valid
    int64_t hasWeight_ = 0;       // 1 = optional weight input instantiated
    int64_t scaleColNum_ = 0;     // e8m0 scales per row (even aligned)
    int64_t blockDim_ = 1;        // min(coreNum, totalRows)

    gert::TilingContext* context_ = nullptr;
    GroupedSituMxQuantTilingData* tilingData_ = nullptr;
};

// ==================== Main function declarations ====================
ge::graphStatus Tiling4GroupedSituMxQuant(gert::TilingContext* context);
ge::graphStatus TilingPrepare4GroupedSituMxQuant(gert::TilingParseContext* context);

} // namespace optiling
#endif // QUANT_GROUPED_SITU_MX_QUANT_TILING_ARCH35_H
