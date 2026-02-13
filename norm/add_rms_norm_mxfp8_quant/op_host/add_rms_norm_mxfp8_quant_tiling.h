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
 * \file add_rms_norm_mxfp8_quant_tiling.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_MXFP8_QUANT_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_MXFP8_QUANT_H_

#include "register/tilingdata_base.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

// Base TilingData (required by build system for tiling struct registration)
BEGIN_TILING_DATA_DEF(AddRmsNormMxfp8QuantTilingData)
TILING_DATA_FIELD_DEF(uint32_t, reserve);
END_TILING_DATA_DEF;

// Full-load TilingData: hidden_size fits entirely in UB
BEGIN_TILING_DATA_DEF(AddRmsNormMxfp8QuantFullLoadTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numRow);         // total row count
TILING_DATA_FIELD_DEF(uint64_t, numCol);          // hidden_size (column count)
TILING_DATA_FIELD_DEF(uint64_t, numColAlign);     // column count aligned to UB block
TILING_DATA_FIELD_DEF(uint64_t, blockFactor);     // rows per core
TILING_DATA_FIELD_DEF(uint64_t, rowFactor);       // rows processed per UB batch
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient);  // binary-add reduction split point
TILING_DATA_FIELD_DEF(uint64_t, scaleNum);        // ceil(numCol / 32)
TILING_DATA_FIELD_DEF(uint64_t, scaleNumAlign);   // scaleNum aligned to even
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);          // 1.0 / numCol
END_TILING_DATA_DEF;

// Recompute TilingData: hidden_size exceeds UB, split along column
BEGIN_TILING_DATA_DEF(AddRmsNormMxfp8QuantRecomputeTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numM);            // total row count
TILING_DATA_FIELD_DEF(uint64_t, numN);            // hidden_size
TILING_DATA_FIELD_DEF(uint64_t, baseM);           // rows per UB batch
TILING_DATA_FIELD_DEF(uint64_t, baseN);           // columns per UB tile (multiple of 32)
TILING_DATA_FIELD_DEF(uint64_t, mPerCore);        // rows per core
TILING_DATA_FIELD_DEF(uint64_t, mLastCore);       // rows for the last core
TILING_DATA_FIELD_DEF(uint64_t, nUbLoops);        // column loop count
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient);  // UB-internal binary-add split point
TILING_DATA_FIELD_DEF(uint64_t, powerSplit);      // UB-inter power-of-2 split
TILING_DATA_FIELD_DEF(uint64_t, mainFoldCount);   // fold main block count
TILING_DATA_FIELD_DEF(uint64_t, foldTail);        // fold tail element count
TILING_DATA_FIELD_DEF(uint64_t, scaleNum);        // ceil(numN / 32)
TILING_DATA_FIELD_DEF(uint64_t, scaleNumAlign);   // scaleNum aligned to even
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);          // 1.0 / numN
END_TILING_DATA_DEF;

// TilingKey constants
constexpr uint32_t TILING_KEY_FULL_LOAD_E4M3 = 1000;
constexpr uint32_t TILING_KEY_FULL_LOAD_E5M2 = 1001;
constexpr uint32_t TILING_KEY_RECOMPUTE_E4M3 = 2000;
constexpr uint32_t TILING_KEY_RECOMPUTE_E5M2 = 2001;

// Register base tiling data class (required by build system)
REGISTER_TILING_DATA_CLASS(AddRmsNormMxfp8Quant, AddRmsNormMxfp8QuantTilingData)

// Register tiling data classes for each TilingKey
REGISTER_TILING_DATA_CLASS(AddRmsNormMxfp8Quant_1000, AddRmsNormMxfp8QuantFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormMxfp8Quant_1001, AddRmsNormMxfp8QuantFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormMxfp8Quant_2000, AddRmsNormMxfp8QuantRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormMxfp8Quant_2001, AddRmsNormMxfp8QuantRecomputeTilingData)

// Compile info
struct AddRmsNormMxfp8QuantCompileInfo {
    uint32_t totalCoreNum = 0;
    uint64_t totalUbSize = 0;
};

// Input/Output/Attr indices
constexpr uint64_t X1_INDEX = 0;
constexpr uint64_t X2_INDEX = 1;
constexpr uint64_t GAMMA_INDEX = 2;
constexpr uint64_t Y_INDEX = 0;
constexpr uint64_t Y_SCALE_INDEX = 1;
constexpr uint64_t X_INDEX = 2;
constexpr uint64_t EPS_ATTR_INDEX = 0;
constexpr uint64_t DST_TYPE_ATTR_INDEX = 1;

// MXFP8 block size
constexpr uint64_t MX_BLOCK_SIZE = 32;

} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_MXFP8_QUANT_H_
