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
 * \file add_rms_norm_dynamic_mx_quant_tiling.h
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
#include "../op_kernel/arch35/add_rms_norm_dynamic_mx_quant_tiling_data.h"

namespace optiling {
static constexpr uint64_t ARND_R_FULL_LOAD_PRIORITY = 1000;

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
class AddRmsNormDynamicMxQuantRegbaseTilingBase : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit AddRmsNormDynamicMxQuantRegbaseTilingBase(gert::TilingContext* tilingContext)
        : Ops::NN::Optiling::TilingBaseClass(tilingContext)
    {}
    ~AddRmsNormDynamicMxQuantRegbaseTilingBase() override {}

    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
    }

    const string nodeName = "AddRmsNormDynamicMxQuantRegbaseTiling";

    // Validation
    bool CheckShapeNull();
    bool CheckOptionalInput();
    bool CheckInputShapeDim();
    bool CheckInputShapeValue();
    bool CheckInputDtype();
    bool CheckOutputDtype();
    bool CheckMxQuantParams();
    bool CheckMxScaleShape();

    ge::graphStatus SetInputParams();
    MxRoundMode ParseRoundMode(const std::string& roundMode);

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetWorkspaceSize() override;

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
    uint64_t roundMode_{4};        // default: RINT
    uint64_t scaleAlg_{0};         // default: standard MX

    // MX Quant derived params
    uint64_t mxBlockSize_{32};       // MX block size
    uint64_t blockNumInColAxis_{0};
    uint64_t dstStrideUbBlocks_{0};
    uint64_t tailBlockSize_{0};
    uint64_t mxScaleSize_{0};

    // Flags
    uint32_t betaFlag_{0};
    uint32_t rstdFlag_{0};
    bool gammaIsFp32_{false};
};

class AddRmsNormDynamicMxQuantRFullLoadTiling : public AddRmsNormDynamicMxQuantRegbaseTilingBase {
public:
    explicit AddRmsNormDynamicMxQuantRFullLoadTiling(gert::TilingContext* context) : AddRmsNormDynamicMxQuantRegbaseTilingBase(context)
    {}
    ~AddRmsNormDynamicMxQuantRFullLoadTiling() override = default;
    void Reset(gert::TilingContext* context) override
    {
        AddRmsNormDynamicMxQuantRegbaseTilingBase::Reset(context);
    }
protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus SetTilingParams();
    uint64_t CalUBTotalSize();
    void SetTilingData();
    void PrintTilingData();
private:
    AddRmsNormDynamicMxQuantTilingData tilingData;
};

} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_TILING_H
