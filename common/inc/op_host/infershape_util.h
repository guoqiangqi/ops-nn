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

namespace Ops {
namespace Base {

inline ge::graphStatus InferDataType4Elewise(gert::InferDataTypeContext* context)
{
    const ge::DataType dtype = context->GetInputDataType(0);
    return context->SetOutputDataType(0, dtype);
}

} // namespace Base
} // namespace Ops

#endif // OPS_NN_COMMON_INC_OP_HOST_INFERSHAPE_UTIL_H
