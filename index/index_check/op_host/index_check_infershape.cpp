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
 * \file index_check_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "log/log.h"
#include "util/shape_util.h"

#include <sstream>

using namespace ge;

namespace ops {
namespace {
constexpr size_t INPUT_BOUNDS_INDEX = 0;
constexpr size_t INPUT_INDICES_LIST_INDEX = 1;

std::string GetIndicesShapeString(gert::InferShapeContext* context)
{
    auto computeNodeInfo = context->GetComputeNodeInfo();
    if (computeNodeInfo == nullptr) {
        return "[]";
    }
    auto instanceInfo = computeNodeInfo->GetInputInstanceInfo(INPUT_INDICES_LIST_INDEX);
    if (instanceInfo == nullptr) {
        return "[]";
    }

    std::ostringstream indicesShapeStream;
    indicesShapeStream << "[";
    const size_t instanceNum = instanceInfo->GetInstanceNum();
    for (size_t i = 0; i < instanceNum; ++i) {
        if (i != 0) {
            indicesShapeStream << ",";
        }
        const gert::Shape* indicesShape = context->GetDynamicInputShape(INPUT_INDICES_LIST_INDEX, i);
        if (indicesShape == nullptr) {
            indicesShapeStream << "null";
            continue;
        }
        indicesShapeStream << Ops::Base::ToString(*indicesShape);
    }
    indicesShapeStream << "]";
    return indicesShapeStream.str();
}
} // namespace

static ge::graphStatus InferShapeForIndexCheck(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* boundsShape = context->GetInputShape(INPUT_BOUNDS_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, boundsShape);
    const std::string indicesShapeString = GetIndicesShapeString(context);
    OP_LOGI(context->GetNodeName(), "[InferShape] IndexCheck has no output, bounds shape=%s, indices_list shapes=%s",
            Ops::Base::ToString(*boundsShape).c_str(), indicesShapeString.c_str());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(IndexCheck).InferShape(InferShapeForIndexCheck);

} // namespace ops
