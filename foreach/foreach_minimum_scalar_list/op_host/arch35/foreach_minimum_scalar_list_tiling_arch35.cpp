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
 * \file foreach_minimum_scalar_list_tiling_arch35.cpp
 * \brief Operator-owned validation plus shared flat RegBase tiling for ForeachMinimumScalarList.
 */
#include "register/op_impl_registry.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_tiling.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_validator.h"

namespace optiling {
struct ForeachMinimumScalarListCompileInfo {};

static bool IsForeachMinimumScalarListDtype(ge::DataType dtype)
{
    return ForeachFlatRegbaseValidation::IsFloatFamily(dtype) || dtype == ge::DT_INT32;
}

static ge::graphStatus ValidateForeachMinimumScalarList(gert::TilingContext* context)
{
    if (ForeachFlatRegbaseValidation::ValidateHomogeneous<1>(context, IsForeachMinimumScalarListDtype) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto xDesc = context->GetDynamicInputDesc(0, 0);
    auto scalarDesc = context->GetRequiredInputDesc(1);
    auto scalarShape = context->GetRequiredInputShape(1);
    if (xDesc == nullptr || scalarDesc == nullptr || scalarShape == nullptr) {
        OP_LOGE(context, "x or scalars metadata is null");
        return ge::GRAPH_FAILED;
    }

    ge::DataType expectedScalarDtype = xDesc->GetDataType() == ge::DT_INT32 ? ge::DT_INT64 : ge::DT_FLOAT;
    if (scalarDesc->GetDataType() != expectedScalarDtype) {
        OP_LOGE(context, "scalars dtype does not match the operator dtype combination");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& scalarStorageShape = scalarShape->GetStorageShape();
    if (ForeachFlatRegbaseValidation::ValidateShape(context, scalarStorageShape, "scalars", 0) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto computeNodeInfo = context->GetComputeNodeInfo();
    auto listInfo = computeNodeInfo == nullptr ? nullptr : computeNodeInfo->GetInputInstanceInfo(0);
    if (listInfo == nullptr || scalarStorageShape.GetShapeSize() != static_cast<int64_t>(listInfo->GetInstanceNum())) {
        OP_LOGE(context, "scalars element count must equal the tensor-list size");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ForeachMinimumScalarListTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachMinimumScalarList(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ForeachFlatRegbaseTiling::Build<1>(context);
}

static ge::graphStatus TilingParseForForeachMinimumScalarList([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachMinimumScalarList)
    .Tiling(ForeachMinimumScalarListTilingFunc)
    .TilingParse<ForeachMinimumScalarListCompileInfo>(TilingParseForForeachMinimumScalarList);
} // namespace optiling
