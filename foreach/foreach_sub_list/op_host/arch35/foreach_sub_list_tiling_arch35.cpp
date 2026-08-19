/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_tiling.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_validator.h"

namespace optiling {
struct ForeachSubListCompileInfo {};

static bool IsForeachSubListDtype(ge::DataType dtype)
{
    return ForeachFlatRegbaseValidation::IsFloatFamily(dtype) || dtype == ge::DT_INT32;
}

static ge::graphStatus ValidateForeachSubList(gert::TilingContext* context)
{
    if (ForeachFlatRegbaseValidation::ValidateHomogeneous<2>(context, IsForeachSubListDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto xDesc = context->GetDynamicInputDesc(0, 0);
    auto alphaDesc = context->GetRequiredInputDesc(2);
    auto alphaShape = context->GetRequiredInputShape(2);
    if (xDesc == nullptr || alphaDesc == nullptr || alphaShape == nullptr) {
        OP_LOGE(context, "x1 or alpha metadata is null");
        return ge::GRAPH_FAILED;
    }
    if (alphaShape->GetStorageShape().GetShapeSize() != 1) {
        OP_LOGE(context, "alpha must contain exactly one element");
        return ge::GRAPH_FAILED;
    }

    ge::DataType xDtype = xDesc->GetDataType();
    ge::DataType expectedAlphaDtype = xDtype == ge::DT_BF16 ? ge::DT_FLOAT : xDtype;
    if (alphaDesc->GetDataType() != expectedAlphaDtype) {
        OP_LOGE(context, "alpha dtype must match x1, except BF16 x1 requires FP32 alpha");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ForeachSubListTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachSubList(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ForeachFlatRegbaseTiling::Build<2, 2>(context);
}

static ge::graphStatus TilingParseForForeachSubList([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachSubList)
    .Tiling(ForeachSubListTilingFunc)
    .TilingParse<ForeachSubListCompileInfo>(TilingParseForForeachSubList);
} // namespace optiling
