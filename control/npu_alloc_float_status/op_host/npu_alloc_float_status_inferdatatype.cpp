/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_alloc_float_status_inferdatatype.cpp
 * \brief NPUAllocFloatStatus InferDataType 实现
 *
 * 输出 dtype 固定为 DT_FLOAT，不依赖输入。
 *
 * 使用 IMPL_OP 单独注册 InferDataType，与 npu_alloc_float_status_infershape.cpp
 * 中的 IMPL_OP_INFERSHAPE.InferShape(...) 并列存在、互不冲突。
 */

#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferDataType4NPUAllocFloatStatus(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(NPUAllocFloatStatus).InferDataType(InferDataType4NPUAllocFloatStatus);

} // namespace ops
