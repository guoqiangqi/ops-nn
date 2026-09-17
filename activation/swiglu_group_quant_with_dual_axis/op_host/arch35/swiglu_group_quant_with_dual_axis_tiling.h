/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_TILING_H
#define OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_TILING_H

#include <cstdint>
#include <vector>
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "exe_graph/runtime/tiling_context.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "log/log.h"

namespace optiling {

// Compile-time platform data.  The op owns its declaration so the dual-axis
// tiling no longer reaches into the single-axis operator's headers.
struct SwigluGroupQuantWithDualAxisCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

BEGIN_TILING_DATA_DEF(SwigluGroupQuantWithDualAxisTilingData)
TILING_DATA_FIELD_DEF(uint32_t, version);
TILING_DATA_FIELD_DEF(uint32_t, quantMode);
TILING_DATA_FIELD_DEF(uint32_t, inputType);
TILING_DATA_FIELD_DEF(uint32_t, weightType);
TILING_DATA_FIELD_DEF(uint32_t, flags);
TILING_DATA_FIELD_DEF(int64_t, t);
TILING_DATA_FIELD_DEF(int64_t, h);
TILING_DATA_FIELD_DEF(int64_t, keep);
TILING_DATA_FIELD_DEF(int64_t, groupCount);
TILING_DATA_FIELD_DEF(float, alpha);
TILING_DATA_FIELD_DEF(float, bias);
TILING_DATA_FIELD_DEF(float, clampLimit);
TILING_DATA_FIELD_DEF(int64_t, scale1RowBytes);
TILING_DATA_FIELD_DEF(int64_t, scale2PairRows);
TILING_DATA_FIELD_DEF(int64_t, rowOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, rowOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, rowLoopOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, rowLoopOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, rowFactor);
TILING_DATA_FIELD_DEF(int64_t, tailRowFactorOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, tailRowFactorOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, dLoop);
TILING_DATA_FIELD_DEF(int64_t, dFactor);
TILING_DATA_FIELD_DEF(int64_t, tailDFactor);
TILING_DATA_FIELD_DEF(int64_t, usedCoreCount);
TILING_DATA_FIELD_DEF(int64_t, tileRows);
TILING_DATA_FIELD_DEF(int64_t, tileCols);
TILING_DATA_FIELD_DEF(int64_t, groupChunkSize);
TILING_DATA_FIELD_DEF(uint64_t, ubUserBytes);
TILING_DATA_FIELD_DEF(uint64_t, ubPlannedBytes);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SwigluGroupQuantWithDualAxis, SwigluGroupQuantWithDualAxisTilingData)

enum SwigluGroupQuantWithDualAxisFlag : uint32_t {
    V2_HAS_WEIGHT = 1U << 0,
    V2_HAS_GROUP = 1U << 1,
    V2_HAS_CLAMP = 1U << 2,
    V2_OUTPUT_ORIGIN = 1U << 3,
};

class SwigluGroupQuantWithDualAxisTiling {
public:
    explicit SwigluGroupQuantWithDualAxisTiling(gert::TilingContext* context) : context_(context) {}
    ge::graphStatus DoOpTiling();

private:
    // Resolves AIV core count and UB size from the runtime platform, falling
    // back to the compile-time info when platform data is unavailable.
    static ge::graphStatus GetPlatformInfoCommon(gert::TilingContext* context, uint64_t& coreNum, uint64_t& ubSize);

    ge::graphStatus ReadPlatform();
    ge::graphStatus ReadContract();
    ge::graphStatus ValidateOutputs() const;
    ge::graphStatus BuildPlan();
    ge::graphStatus Commit();
    void FillTilingData();

    gert::TilingContext* context_ = nullptr;
    SwigluGroupQuantWithDualAxisTilingData data_;
    uint64_t coreCount_ = 0;
    uint64_t ubSize_ = 0;
    uint64_t workspaceSize_ = 0;
    ge::DataType inputType_ = ge::DT_UNDEFINED;
    ge::DataType weightType_ = ge::DT_FLOAT;
    int64_t mode_ = 1;
    int64_t t_ = 0;
    int64_t h_ = 0;
    int64_t keep_ = 0;
    int64_t groupCount_ = 1;
    float alpha_ = 1.0f;
    float bias_ = 0.0f;
    ge::DataType outputType_ = ge::DT_FLOAT8_E4M3FN;
    float clampLimit_ = -1.0f;
    uint32_t flags_ = 0;
    int64_t rowOfFormerBlock_ = 0;
    int64_t rowOfTailBlock_ = 0;
    int64_t rowFactor_ = 1;
    int64_t dFactor_ = 0;
    int64_t plannedBytes_ = 0;
    int64_t usedCoreCount_ = 0;
};
} // namespace optiling

#endif
