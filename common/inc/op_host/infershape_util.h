/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file infershape_util.h
 * \brief common infer dtype util for elementwise ops
 */
#ifndef OPS_NN_COMMON_INC_OP_HOST_INFERSHAPE_UTIL_H
#define OPS_NN_COMMON_INC_OP_HOST_INFERSHAPE_UTIL_H

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "log/log.h"

namespace Ops {
namespace Base {

inline ge::graphStatus InferDataType4Elewise(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4Elewise.");
    const ge::DataType dtype = context->GetInputDataType(0);
    OP_LOGD(context->GetNodeName(), "Input dtype = %s.", Ops::Base::ToString(dtype).c_str());
    auto ret = context->SetOutputDataType(0, dtype);
    OP_LOGD(context->GetNodeName(), "End to do InferDataType4Elewise, output dtype = %s.",
            Ops::Base::ToString(dtype).c_str());
    return ret;
}

} // namespace Base
} // namespace Ops

#endif // OPS_NN_COMMON_INC_OP_HOST_INFERSHAPE_UTIL_H
