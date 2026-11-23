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
 * \file cmo_infershape.cpp
 * \brief Cmo 为无输出的缓存管理算子，输入 dtype 由上游 desc 带过来，推形与 dtype 推导均为空实现。
 */

#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShape4Cmo(gert::InferShapeContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4Cmo(gert::InferDataTypeContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Cmo).InferShape(InferShape4Cmo).InferDataType(InferDataType4Cmo);
}  // namespace ops
