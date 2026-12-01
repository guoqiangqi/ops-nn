/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_PUT_V2_TILING_COMMON_H
#define INDEX_PUT_V2_TILING_COMMON_H

#include <string>
#include "log/log.h"
#include "tiling/tiling_api.h"

namespace optiling {
// idx is the flattened input index (the first dynamic indices tensor is input 4).
inline ge::graphStatus GetIndexPutInputShape(gert::TilingContext* context, size_t idx, const char* offsetName,
                                             gert::Shape& shape, uint64_t* offset = nullptr)
{
    const auto* inputShape = context->GetInputShape(idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const bool isView = context->InputIsView(idx);
    const int64_t viewOffset = isView ? context->GetInputOffset(idx) : 0;
    OP_CHECK_IF(
        viewOffset < 0,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), offsetName, std::to_string(viewOffset).c_str(), ">= 0"),
        return ge::GRAPH_FAILED);
    shape = isView ? inputShape->GetShape() : inputShape->GetStorageShape();
    if (offset != nullptr) {
        *offset = static_cast<uint64_t>(viewOffset);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
#endif // INDEX_PUT_V2_TILING_COMMON_H
