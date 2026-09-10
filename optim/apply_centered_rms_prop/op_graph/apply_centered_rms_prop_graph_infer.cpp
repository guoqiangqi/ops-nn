/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

namespace ops {

ge::graphStatus InferDataType4ApplyCenteredRMSProp(gert::InferDataTypeContext* context)
{
    const char* inputNames[] = {"var", "mg", "ms", "mom", "lr", "rho", "momentum", "epsilon", "grad"};
    const ge::DataType varDtype = context->GetInputDataType(0);
    OP_CHECK_IF(varDtype != ge::DT_FLOAT16 && varDtype != ge::DT_FLOAT && varDtype != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), inputNames[0],
                                                      Ops::Base::ToString(varDtype).c_str(),
                                                      "The dtype must be one of DT_FLOAT16, DT_FLOAT or DT_BF16"),
                return ge::GRAPH_FAILED);
    for (size_t idx = 1; idx < 9; ++idx) {
        const ge::DataType dtype = context->GetInputDataType(idx);
        OP_CHECK_IF(dtype != varDtype,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), inputNames[idx],
                                                          Ops::Base::ToString(dtype).c_str(),
                                                          "The dtype must be the same as var"),
                    return ge::GRAPH_FAILED);
    }
    return context->SetOutputDataType(0, varDtype);
}

IMPL_OP(ApplyCenteredRMSProp).InferDataType(InferDataType4ApplyCenteredRMSProp);

} // namespace ops
