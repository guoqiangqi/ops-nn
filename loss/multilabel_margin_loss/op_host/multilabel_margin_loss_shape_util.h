/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_MULTILABEL_MARGIN_LOSS_SHAPE_UTIL_H
#define OPS_NN_MULTILABEL_MARGIN_LOSS_SHAPE_UTIL_H

#include "exe_graph/runtime/shape.h"

namespace ops {
namespace multilabel_margin_loss {

inline bool ShapesMatch(const gert::Shape& lhs, const gert::Shape& rhs, bool allowDynamicDimensions)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        const int64_t lhsDim = lhs.GetDim(i);
        const int64_t rhsDim = rhs.GetDim(i);
        if (allowDynamicDimensions && (lhsDim < 0 || rhsDim < 0)) {
            continue;
        }
        if (lhsDim != rhsDim) {
            return false;
        }
    }
    return true;
}

} // namespace multilabel_margin_loss
} // namespace ops

#endif
