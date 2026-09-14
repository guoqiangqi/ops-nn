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
 * \file swiglu_group_quant_tiling_registe.cpp
 * \brief
 */

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "exe_graph/runtime/tiling_context.h"
#include "log/log.h"
#include "swiglu_group_quant_tiling.h"
#include "swiglu_group_quant_hifp8_tiling.h"

using namespace ge;
namespace optiling {
namespace {
constexpr int64_t BLOCK_QUANT = 0;
constexpr int64_t STATIC_HIFP8_QUANT = 2;
constexpr int64_t DYNAMIC_HIFP8_QUANT = 3;
constexpr size_t ATTR_INDEX_QUANT_MODE = 1;
constexpr size_t ATTR_INDEX_OUTPUT_ORIGIN = 6;
constexpr size_t ATTR_INDEX_ALPHA = 7;
constexpr size_t ATTR_INDEX_BIAS = 8;
constexpr size_t INPUT_INDEX_WEIGHT = 1;
constexpr size_t INPUT_INDEX_GROUP_INDEX = 2;
} // namespace

ge::graphStatus TilingPrepareForSwigluGroupQuant(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForSwigluGroupQuant(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("SwigluGroupQuant", "Tiling context is null"), return ge::GRAPH_FAILED);

    auto* attrs = context->GetAttrs();
    int64_t quantMode = BLOCK_QUANT;
    if (attrs != nullptr) {
        const auto* quantModeAttr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_QUANT_MODE);
        if (quantModeAttr != nullptr) {
            quantMode = *quantModeAttr;
        }
        const auto* alpha = attrs->GetAttrPointer<float>(ATTR_INDEX_ALPHA);
        const auto* bias = attrs->GetAttrPointer<float>(ATTR_INDEX_BIAS);
        const auto* outputOrigin = attrs->GetAttrPointer<bool>(ATTR_INDEX_OUTPUT_ORIGIN);
        const auto* weightDesc = context->GetOptionalInputDesc(INPUT_INDEX_WEIGHT);
        const auto* groupDesc = context->GetOptionalInputDesc(INPUT_INDEX_GROUP_INDEX);
        const bool hasLowPrecisionWeight = weightDesc != nullptr && weightDesc->GetDataType() != ge::DT_FLOAT;
        const bool hasExtendedActivation = (alpha != nullptr && *alpha != 1.0f) || (bias != nullptr && *bias != 0.0f);
        const bool hasMxOrigin = quantMode == 1 && outputOrigin != nullptr && *outputOrigin && groupDesc == nullptr;
        if (hasLowPrecisionWeight || hasExtendedActivation || hasMxOrigin) {
            SwigluGroupQuantWithAttrsTiling tilingObj(context);
            return tilingObj.DoOpTiling();
        }
    }

    if (quantMode == DYNAMIC_HIFP8_QUANT || quantMode == STATIC_HIFP8_QUANT) {
        SwigluGroupQuantHifp8Tiling tilingObj(context);
        return tilingObj.DoOpTiling();
    }

    SwigluGroupQuantTiling tilingObj(context);
    return tilingObj.DoOpTiling();
}

IMPL_OP_OPTILING(SwigluGroupQuant)
    .Tiling(TilingForSwigluGroupQuant)
    .TilingParse<SwigluGroupQuantCompileInfo>(TilingPrepareForSwigluGroupQuant);
} // namespace optiling
