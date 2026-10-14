/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef BATCH_NORM_GRAD_V3_OUTPUT_MASK_H_
#define BATCH_NORM_GRAD_V3_OUTPUT_MASK_H_

#include <cstdint>
#include <string>
#include "register/op_impl_registry.h"
#include "error_util.h"

namespace optiling {
inline ge::graphStatus ParseBatchNormGradV3OutputMask(gert::TilingContext* context, uint64_t& outputMask)
{
    constexpr size_t OUTPUT_MASK_ATTR_INDEX = 3;
    constexpr size_t OUTPUT_NUM = 3;
    outputMask = 7;
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto mask = attrs->GetAttrPointer<gert::ContinuousVector>(OUTPUT_MASK_ATTR_INDEX);
    if (mask == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(mask->GetSize() != OUTPUT_NUM,
                OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), "output_mask",
                                             std::to_string(mask->GetSize()).c_str(), "3"),
                return ge::GRAPH_FAILED);
    auto values = static_cast<const bool*>(mask->GetData());
    outputMask = 0;
    for (size_t i = 0; i < OUTPUT_NUM; i++) {
        if (values[i]) {
            outputMask |= uint64_t{1} << i;
        }
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
#endif
