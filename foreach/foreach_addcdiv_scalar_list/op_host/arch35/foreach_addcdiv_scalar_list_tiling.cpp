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
 * \brief Operator-owned validation plus shared flat RegBase tiling for ForeachAddcdivScalarList.
 */
#include "register/op_impl_registry.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_tiling.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_validator.h"

namespace optiling {
struct ForeachAddcdivScalarListCompileInfo {};

static bool IsForeachAddcdivScalarListDtype(ge::DataType dtype)
{
    return ForeachFlatRegbaseValidation::IsFloatFamily(dtype);
}

static ge::graphStatus ValidateForeachAddcdivScalarList(gert::TilingContext* context)
{
    if (ForeachFlatRegbaseValidation::ValidateHomogeneous<3>(context, IsForeachAddcdivScalarListDtype) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto xDesc = context->GetDynamicInputDesc(0, 0);
    auto scalarsDesc = context->GetRequiredInputDesc(3);
    auto scalarsShape = context->GetRequiredInputShape(3);
    if (xDesc == nullptr || scalarsDesc == nullptr || scalarsShape == nullptr) {
        OP_LOGE(context, "x1 or scalars metadata is null");
        return ge::GRAPH_FAILED;
    }
    if (scalarsDesc->GetDataType() != xDesc->GetDataType()) {
        OP_LOGE(context, "scalars dtype must match x1 dtype");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& scalarsStorageShape = scalarsShape->GetStorageShape();
    if (ForeachFlatRegbaseValidation::ValidateShape(context, scalarsStorageShape, "scalars", 0) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto computeNodeInfo = context->GetComputeNodeInfo();
    auto listInfo = computeNodeInfo == nullptr ? nullptr : computeNodeInfo->GetInputInstanceInfo(0);
    if (listInfo == nullptr || scalarsStorageShape.GetShapeSize() != static_cast<int64_t>(listInfo->GetInstanceNum())) {
        OP_LOGE(context, "scalars element count must equal the tensor-list size");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ForeachAddcdivScalarListTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachAddcdivScalarList(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ForeachFlatRegbaseTiling::Build<3>(context);
}

static ge::graphStatus TilingParseForForeachAddcdivScalarList([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachAddcdivScalarList)
    .Tiling(ForeachAddcdivScalarListTilingFunc)
    .TilingParse<ForeachAddcdivScalarListCompileInfo>(TilingParseForForeachAddcdivScalarList);
} // namespace optiling
