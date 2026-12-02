/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_INFER_DTYPE_COMMON_H
#define ADD_RMS_NORM_DYNAMIC_QUANT_INFER_DTYPE_COMMON_H

#include <string>
#include "log/log.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"

namespace ops::AddRmsNormDynamicQuantCheck {
inline ge::graphStatus CheckInputDtypes(gert::InferDataTypeContext* context)
{
    constexpr const char* inputNames[] = {"x1", "x2", "gamma", "smooth_scale1", "smooth_scale2", "beta"};
    const auto dtype = context->GetInputDataType(0);
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x1", Ops::Base::ToString(dtype).c_str(),
                                                      "supported dtypes are float16 and bfloat16"),
                return ge::GRAPH_FAILED);
    for (size_t index = 1; index < 6; ++index) {
        const auto inputDtype = context->GetInputDataType(index);
        // All present tensor inputs share this dtype. DT_UNDEFINED is only
        // permitted for absent optional inputs, never for x2 or gamma.
        OP_CHECK_IF((index < 3 || inputDtype != ge::DT_UNDEFINED) && inputDtype != dtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        context->GetNodeName(), (std::string("x1, ") + inputNames[index]).c_str(),
                        (Ops::Base::ToString(dtype) + ", " + Ops::Base::ToString(inputDtype)).c_str(),
                        "all present input dtypes must match x1"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ops::AddRmsNormDynamicQuantCheck
#endif
