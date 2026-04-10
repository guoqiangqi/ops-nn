/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_IMPL_RMS_NORM_S_DYNAMIC_MX_QUANT_TILING_ARCH35_H_
#define OP_IMPL_RMS_NORM_S_DYNAMIC_MX_QUANT_TILING_ARCH35_H_

#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"

namespace optiling {

// ===================== TilingData Definitions =====================
BEGIN_TILING_DATA_DEF(RmsNormSDmqFullLoadTilingData)
    // Shape
    TILING_DATA_FIELD_DEF(uint64_t, batchSize);
    TILING_DATA_FIELD_DEF(uint64_t, headNum);
    TILING_DATA_FIELD_DEF(uint64_t, headDim);
    TILING_DATA_FIELD_DEF(uint64_t, headDimAligned);
    TILING_DATA_FIELD_DEF(uint64_t, quantRowLen);
    TILING_DATA_FIELD_DEF(uint64_t, nMxBlock);
    // Multi-core
    TILING_DATA_FIELD_DEF(uint32_t, blockFactor);
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
    // Norm
    TILING_DATA_FIELD_DEF(float, epsilon);
    TILING_DATA_FIELD_DEF(float, avgFactor);
    TILING_DATA_FIELD_DEF(uint64_t, colFoldFactor);
    TILING_DATA_FIELD_DEF(int64_t, scaleAlg);
    TILING_DATA_FIELD_DEF(int64_t, roundMode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RmsNormSDynamicMxQuant, RmsNormSDmqFullLoadTilingData)

// ===================== CompileInfo =====================
struct RmsNormSDynamicMxQuantCompileInfo {
    uint32_t coreNum = 0;
    uint64_t ubSize = 0;
};

// ===================== Tiling Class: FullLoad =====================
class RmsNormSDmqFullLoadTiling {
public:
    explicit RmsNormSDmqFullLoadTiling(gert::TilingContext* context) : context_(context) {}
    ~RmsNormSDmqFullLoadTiling() = default;
    ge::graphStatus DoTiling();

private:
    ge::graphStatus SetTilingParams();
    void SetTilingData();
    void SetTilingKey();
    void PrintTilingData();

    gert::TilingContext* context_ = nullptr;
    RmsNormSDmqFullLoadTilingData tilingData_;

    // Parsed params
    uint64_t batchSize_{0};
    uint64_t headNum_{0};
    uint64_t headDim_{0};
    uint64_t headDimAligned_{0};
    uint64_t quantRowLen_{0};
    uint64_t nMxBlock_{0};
    uint32_t blockFactor_{0};
    uint32_t usedCoreNum_{0};
    float epsilon_{1e-6f};
    float avgFactor_{0.0f};
    uint64_t colFoldFactor_{0};
    int64_t dstType_{0};
    int64_t scaleAlg_{0};
    int64_t roundMode_{4};  // default MODE_RINT=4, matches reference dynamic_mx_quant
    uint32_t coreNum_{32};
};

}  // namespace optiling

#endif  // OP_IMPL_RMS_NORM_S_DYNAMIC_MX_QUANT_TILING_ARCH35_H_
