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
 * \file apply_ftrl_v2_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_host/infershape_elewise_util.h"

using namespace ge;
static constexpr size_t VAR_INDEX = 0;

namespace ops {
static ge::graphStatus InferShapeForApplyFtrlV2(gert::InferShapeContext* context)
{
    OP_LOGD(context, "InferShapeForApplyFtrlV2 begin.");
    ge::graphStatus ret = ge::GRAPH_FAILED;
    ret = Ops::Base::InferShape4Elewise(context);
    OP_CHECK_IF(ret == ge::GRAPH_FAILED,
                OP_LOGE(context, "InferShapeForApplyFtrlV2 failed."),
                return ge::GRAPH_FAILED);
    OP_LOGD(context, "InferShapeForApplyFtrlV2 end");
    return ret;
}

static graphStatus InferDataTypeForApplyFtrlV2(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(VAR_INDEX, context->GetInputDataType(VAR_INDEX));
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyFtrlV2)
    .InferShape(InferShapeForApplyFtrlV2)
    .InferDataType(InferDataTypeForApplyFtrlV2);
} // namespace ops
