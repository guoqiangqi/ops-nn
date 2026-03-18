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
 * \file add_rms_norm_dynamic_mx_quant_tiling.h
 * \brief Host-side TilingData definitions with BEGIN_TILING_DATA_DEF macros.
 *        12 TilingKeys: 1000-1005 (full_load) + 2000-2005 (recompute)
 *
 * Field order MUST match the kernel-side plain C struct in
 * op_kernel/add_rms_norm_dynamic_mx_quant_struct.h exactly.
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_H_

#include "register/tilingdata_base.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

// Full-load TilingData: hidden_size fits entirely in UB
BEGIN_TILING_DATA_DEF(AddRmsNormDynamicMxQuantFullLoadTilingData)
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
TILING_DATA_FIELD_DEF(int64_t, dstType);          // output quantization type enum
TILING_DATA_FIELD_DEF(int64_t, scaleAlg);         // scale algorithm (0=floor-log2, 1=ceil-exp)
TILING_DATA_FIELD_DEF(uint64_t, isFp4);           // 1 if dst_type is FP4 (E2M1/E1M2), 0 otherwise
TILING_DATA_FIELD_DEF(int64_t, roundMode);         // 0=rint, 1=floor, 2=round
TILING_DATA_FIELD_DEF(uint64_t, hasBeta);          // 1 if optional beta input present, 0 otherwise
TILING_DATA_FIELD_DEF(uint64_t, hasRstd);          // 1 if optional rstd output present, 0 otherwise
END_TILING_DATA_DEF;

// Recompute TilingData: hidden_size exceeds UB, split along column
BEGIN_TILING_DATA_DEF(AddRmsNormDynamicMxQuantRecomputeTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numM);            // total row count
TILING_DATA_FIELD_DEF(uint64_t, numN);            // hidden_size
TILING_DATA_FIELD_DEF(uint64_t, baseM);           // rows per UB batch
TILING_DATA_FIELD_DEF(uint64_t, baseN);           // columns per UB tile (multiple of 32)
TILING_DATA_FIELD_DEF(uint64_t, mPerCore);        // rows per core
TILING_DATA_FIELD_DEF(uint64_t, mLastCore);       // rows for the last core
TILING_DATA_FIELD_DEF(uint64_t, nUbLoops);        // column loop count
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient);  // UB-internal binary-add split point
TILING_DATA_FIELD_DEF(uint64_t, powerSplit);       // UB-inter power-of-2 split
TILING_DATA_FIELD_DEF(uint64_t, powerSplitLog2);   // log2(powerSplit), pre-computed on host
TILING_DATA_FIELD_DEF(uint64_t, mainFoldCount);   // fold main block count
TILING_DATA_FIELD_DEF(uint64_t, foldTail);        // fold tail element count
TILING_DATA_FIELD_DEF(uint64_t, scaleNum);        // ceil(numN / 32)
TILING_DATA_FIELD_DEF(uint64_t, scaleNumAlign);   // scaleNum aligned to even
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);          // 1.0 / numN
TILING_DATA_FIELD_DEF(int64_t, dstType);          // output quantization type enum
TILING_DATA_FIELD_DEF(int64_t, scaleAlg);         // scale algorithm
TILING_DATA_FIELD_DEF(uint64_t, isFp4);           // 1 if dst_type is FP4, 0 otherwise
TILING_DATA_FIELD_DEF(int64_t, roundMode);         // 0=rint, 1=floor, 2=round
TILING_DATA_FIELD_DEF(uint64_t, hasBeta);          // 1 if optional beta input present, 0 otherwise
TILING_DATA_FIELD_DEF(uint64_t, hasRstd);          // 1 if optional rstd output present, 0 otherwise
END_TILING_DATA_DEF;

// Base TilingData: used only for base REGISTER_TILING_DATA_CLASS lookup (must be unique name)
// The build system needs a base optype registration to generate kernel-side tiling headers.
// This class must have a distinct name from FullLoad/Recompute to avoid redefinition.
BEGIN_TILING_DATA_DEF(AddRmsNormDynamicMxQuantBaseTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numM);
TILING_DATA_FIELD_DEF(uint64_t, numN);
TILING_DATA_FIELD_DEF(uint64_t, baseM);
TILING_DATA_FIELD_DEF(uint64_t, baseN);
TILING_DATA_FIELD_DEF(uint64_t, mPerCore);
TILING_DATA_FIELD_DEF(uint64_t, mLastCore);
TILING_DATA_FIELD_DEF(uint64_t, nUbLoops);
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient);
TILING_DATA_FIELD_DEF(uint64_t, powerSplit);
TILING_DATA_FIELD_DEF(uint64_t, powerSplitLog2);
TILING_DATA_FIELD_DEF(uint64_t, mainFoldCount);
TILING_DATA_FIELD_DEF(uint64_t, foldTail);
TILING_DATA_FIELD_DEF(uint64_t, scaleNum);
TILING_DATA_FIELD_DEF(uint64_t, scaleNumAlign);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);
TILING_DATA_FIELD_DEF(int64_t, dstType);
TILING_DATA_FIELD_DEF(int64_t, scaleAlg);
TILING_DATA_FIELD_DEF(uint64_t, isFp4);
TILING_DATA_FIELD_DEF(int64_t, roundMode);
TILING_DATA_FIELD_DEF(uint64_t, hasBeta);
TILING_DATA_FIELD_DEF(uint64_t, hasRstd);
END_TILING_DATA_DEF;

// ===================== TilingKey constants =====================
// Full-load keys: 1000-1005
constexpr uint32_t TILING_KEY_FL_FP4_E2M1        = 1000;
constexpr uint32_t TILING_KEY_FL_FP4_E1M2        = 1001;
constexpr uint32_t TILING_KEY_FL_FP8_E4M3_ALG0   = 1002;
constexpr uint32_t TILING_KEY_FL_FP8_E5M2_ALG0   = 1003;
constexpr uint32_t TILING_KEY_FL_FP8_E4M3_ALG1   = 1004;
constexpr uint32_t TILING_KEY_FL_FP8_E5M2_ALG1   = 1005;

// Recompute keys: 2000-2005
constexpr uint32_t TILING_KEY_RC_FP4_E2M1        = 2000;
constexpr uint32_t TILING_KEY_RC_FP4_E1M2        = 2001;
constexpr uint32_t TILING_KEY_RC_FP8_E4M3_ALG0   = 2002;
constexpr uint32_t TILING_KEY_RC_FP8_E5M2_ALG0   = 2003;
constexpr uint32_t TILING_KEY_RC_FP8_E4M3_ALG1   = 2004;
constexpr uint32_t TILING_KEY_RC_FP8_E5M2_ALG1   = 2005;

// Base registration (required by build system to generate kernel-side tiling struct header)
// Must use a unique class name different from per-key registrations to avoid struct redefinition.
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant, AddRmsNormDynamicMxQuantBaseTilingData)

// Register tiling data classes for each TilingKey
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_1000, AddRmsNormDynamicMxQuantFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_1001, AddRmsNormDynamicMxQuantFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_1002, AddRmsNormDynamicMxQuantFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_1003, AddRmsNormDynamicMxQuantFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_1004, AddRmsNormDynamicMxQuantFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_1005, AddRmsNormDynamicMxQuantFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_2000, AddRmsNormDynamicMxQuantRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_2001, AddRmsNormDynamicMxQuantRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_2002, AddRmsNormDynamicMxQuantRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_2003, AddRmsNormDynamicMxQuantRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_2004, AddRmsNormDynamicMxQuantRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant_2005, AddRmsNormDynamicMxQuantRecomputeTilingData)

// Compile info
struct AddRmsNormDynamicMxQuantCompileInfo {
    uint32_t totalCoreNum = 0;
    uint64_t totalUbSize = 0;
};

// Input/Output/Attr indices
constexpr uint64_t X1_INDEX = 0;
constexpr uint64_t X2_INDEX = 1;
constexpr uint64_t GAMMA_INDEX = 2;
constexpr uint64_t BETA_INDEX = 3;
constexpr uint64_t Y_INDEX = 0;
constexpr uint64_t MXSCALE_INDEX = 1;
constexpr uint64_t X_INDEX = 2;
constexpr uint64_t RSTD_INDEX = 3;
constexpr uint64_t EPS_ATTR_INDEX = 0;
constexpr uint64_t DST_TYPE_ATTR_INDEX = 1;
constexpr uint64_t SCALE_ALG_ATTR_INDEX = 2;
constexpr uint64_t ROUND_MODE_ATTR_INDEX = 3;
constexpr uint64_t OUTPUT_RSTD_ATTR_INDEX = 4;

// round_mode enum values
constexpr int64_t ROUND_MODE_RINT = 0;
constexpr int64_t ROUND_MODE_FLOOR = 1;
constexpr int64_t ROUND_MODE_ROUND = 2;

// MX block size
constexpr uint64_t MX_BLOCK_SIZE = 32;

// dst_type enum values
constexpr int64_t DT_FP4_E2M1 = 40;
constexpr int64_t DT_FP4_E1M2 = 41;
constexpr int64_t DT_FP8_E4M3FN = 36;
constexpr int64_t DT_FP8_E5M2 = 35;

} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_H_
