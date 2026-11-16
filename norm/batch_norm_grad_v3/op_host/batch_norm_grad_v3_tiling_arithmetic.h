/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BATCH_NORM_GRAD_V3_TILING_ARITHMETIC_H_
#define BATCH_NORM_GRAD_V3_TILING_ARITHMETIC_H_

#include <cstdint>
#include <string>
#include "log/log.h"
#include "exe_graph/runtime/tiling_context.h"
#include "graph/utils/type_utils.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
inline bool IsBatchNormGradV3TargetSoc(const gert::TilingContext* context)
{
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return false;
    }
    const auto soc = platform_ascendc::PlatformAscendC(platformInfo).GetSocVersion();
    return soc == platform_ascendc::SocVersion::ASCEND950 || soc == platform_ascendc::SocVersion::ASCEND960DT ||
           soc == platform_ascendc::SocVersion::ASCEND960PR;
}

inline ge::graphStatus BatchNormGradV3CheckedProduct(gert::TilingContext* context, int64_t lhs, int64_t rhs,
                                                     int64_t& result, const char* quantity)
{
    if (!IsBatchNormGradV3TargetSoc(context)) {
        result = lhs * rhs;
        return ge::GRAPH_SUCCESS;
    }
    if (__builtin_mul_overflow(lhs, rhs, &result)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "dy",
                                                 (std::string(quantity) + " exceeds int64 range; factors are " +
                                                  std::to_string(lhs) + " and " + std::to_string(rhs))
                                                     .c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckBatchNormGradV3ShapeArithmetic(gert::TilingContext* context)
{
    if (!IsBatchNormGradV3TargetSoc(context)) {
        return ge::GRAPH_SUCCESS;
    }
    const auto shape = context->GetInputShape(0);
    const auto desc = context->GetInputDesc(0);
    if (shape == nullptr || desc == nullptr) {
        return ge::GRAPH_SUCCESS; // Required-input diagnostics belong to the existing validators.
    }
    const auto& dims = shape->GetStorageShape();
    for (size_t i = 0; i < dims.GetDimNum(); ++i) {
        if (dims.GetDim(i) <= 0) {
            return ge::GRAPH_SUCCESS; // Preserve the existing empty/dynamic-shape paths.
        }
    }
    int64_t elements = 1;
    for (size_t i = 0; i < dims.GetDimNum(); ++i) {
        if (BatchNormGradV3CheckedProduct(context, elements, dims.GetDim(i), elements, "dy element count") !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t typeSize = ge::GetSizeByDataType(desc->GetDataType());
    if (typeSize > 0) {
        int64_t bytes = 0;
        return BatchNormGradV3CheckedProduct(context, elements, typeSize, bytes, "dy byte size");
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
#endif
