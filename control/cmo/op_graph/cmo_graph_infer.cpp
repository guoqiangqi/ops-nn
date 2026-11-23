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
 * \file cmo_graph_infer.cpp
 * \brief Cmo operator graph infer resource
 */
#include "register/op_impl_registry.h"

namespace ops {
using namespace ge;

// Cmo 无输出，仅做空的数据类型推导占位，满足 GE 对每个节点的 InferDataType 要求
static ge::graphStatus InferDataTypeCmo(gert::InferDataTypeContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(Cmo).InferDataType(InferDataTypeCmo);

} // namespace ops
