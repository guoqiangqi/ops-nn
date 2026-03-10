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
 * \file add_rms_norm_dynamic_mx_quant_tiling_arch35.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_TILING_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_TILING_H

#include "register/tilingdata_base.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "op_host/tiling_base.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

// TilingData combining AddRmsNorm R-full-load fields with DynamicMxQuant fields
BEGIN_TILING_DATA_DEF(AddRmsNormDynamicMxQuantTilingData)
// AddRmsNorm related
TILING_DATA_FIELD_DEF(uint64_t, numRow);            // A: total rows (batch)
TILING_DATA_FIELD_DEF(uint64_t, numCol);            // R: norm dimension size
TILING_DATA_FIELD_DEF(uint64_t, numColAlign);       // R aligned to block boundary
TILING_DATA_FIELD_DEF(uint64_t, blockFactor);       // rows per core
TILING_DATA_FIELD_DEF(uint64_t, rowFactor);         // rows per UB iteration
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient);    // binary add quotient point
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);            // 1.0 / R
// DynamicMxQuant related
TILING_DATA_FIELD_DEF(int64_t, roundMode);          // rounding mode (0=round, 1=floor, 4=rint)
TILING_DATA_FIELD_DEF(int64_t, dstType);            // output quant type (35/36/40/41)
TILING_DATA_FIELD_DEF(int64_t, blockSize);          // MX block size (32)
TILING_DATA_FIELD_DEF(int64_t, scaleAlg);           // scale algorithm (0=standard, 1=cublas)
TILING_DATA_FIELD_DEF(int64_t, blockSizeNumInAxis); // CeilDiv(R, 32)
TILING_DATA_FIELD_DEF(int64_t, isPad);              // whether R needs padding to blockSize multiple
TILING_DATA_FIELD_DEF(int64_t, tailBlockSize);      // last block size if not full
TILING_DATA_FIELD_DEF(int64_t, mxScaleSize);        // mxscale output size per row
// Flags
TILING_DATA_FIELD_DEF(uint32_t, betaFlag);          // whether beta input exists
TILING_DATA_FIELD_DEF(uint32_t, rstdFlag);          // whether rstd output is needed
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddRmsNormDynamicMxQuant, AddRmsNormDynamicMxQuantTilingData)

struct AddRmsNormDynamicMxQuantCompileInfo {
    uint64_t totalCoreNum = 0;
    uint64_t totalUbSize = 0;
};

// Round mode enum matching DynamicMxQuant
enum class MxRoundMode : int64_t {
    ROUND = 0,
    FLOOR = 1,
    CEIL = 2,
    TRUNC = 3,
    RINT = 4,
    HYBRID = 5,
    UNDEFINED = -1,
};

// Tiling class using TilingBaseClass pattern
class AddRmsNormDynamicMxQuantTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit AddRmsNormDynamicMxQuantTiling(gert::TilingContext* tilingContext)
        : Ops::NN::Optiling::TilingBaseClass(tilingContext)
    {}
    ~AddRmsNormDynamicMxQuantTiling() override {}

    const string nodeName = "AddRmsNormDynamicMxQuantTiling";
    AddRmsNormDynamicMxQuantTilingData tilingData;

    // Validation
    bool CheckShapeNull();
    bool CheckOptionalInput();
    bool CheckInputShapeDim();
    bool CheckInputShapeValue();
    bool CheckInputDtype();
    bool CheckOutputDtype();
    bool CheckMxQuantParams();
    bool CheckMxScaleShape();

    // Tiling computation
    ge::graphStatus SetInputParams();
    uint64_t CalUBTotalSize(uint64_t rowFactor);
    ge::graphStatus SetTilingParams();
    void SetTilingData();
    void PrintTilingData();

    MxRoundMode ParseRoundMode(const std::string& roundMode);
    uint64_t GetYBufPerRow(uint64_t numCol, int64_t dstType);

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

private:
    // Platform
    uint64_t totalCoreNum_{0};
    uint64_t maxUbSize_{0};
    uint64_t vecLengthFP32_{0};       // vector register length (elements of FP32)
    uint64_t ubBlockSize_{0};     // UB block size in bytes
    bool needGetCompileInfo_{false};

    // Shape
    uint64_t numRow_{0};          // A dimension
    uint64_t numCol_{0};          // R dimension
    uint64_t numColAlign_{0};     // R aligned

    // Dtype sizes
    uint64_t xDtypeSize_{2};      // 2 for FP16/BF16
    uint64_t gammaDtypeSize_{2};  // 2 for FP16/BF16, 4 for FP32
    ge::DataType xDtype_{ge::DT_FLOAT16};
    ge::DataType gammaDtype_{ge::DT_FLOAT16};
    ge::DataType yDtype_{ge::DT_FLOAT8_E4M3FN};

    // Tiling results
    uint64_t blockFactor_{0};     // rows per core
    uint64_t rowFactor_{0};       // rows per UB iteration
    uint64_t usedCoreNum_{0};
    uint64_t mPerCore_{0};
    uint64_t mLastCore_{0};
    uint64_t binAddQuotient_{0};

    // Attributes
    float epsilon_{1e-6};
    float avgFactor_{0.0};
    int64_t roundMode_{4};        // default: RINT
    int64_t dstType_{40};         // default: FP4_E2M1
    int64_t scaleAlg_{0};         // default: standard MX

    // MX Quant derived params
    int64_t blockSize_{32};       // MX block size
    int64_t blockSizeNumInAxis_{0};
    int64_t isPad_{0};
    int64_t tailBlockSize_{0};
    int64_t mxScaleSize_{0};

    // Flags
    uint32_t betaFlag_{0};
    uint32_t rstdFlag_{0};
    bool gammaIsFp32_{false};

    // Tiling key
    uint64_t tilingKey_{0};
};

} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_TILING_H
