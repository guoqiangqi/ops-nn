/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file foreach_pow_list_tiling_arch35.cpp
 * \brief Operator-owned validation plus shared flat RegBase tiling for ForeachPowList.
 */
#include "register/op_impl_registry.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_tiling.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_validator.h"

namespace optiling {
struct ForeachPowListCompileInfo {};

static bool IsForeachPowListDtype(ge::DataType dtype)
{
    return ForeachFlatRegbaseValidation::IsFloatFamily(dtype) || dtype == ge::DT_INT32;
}

static ge::graphStatus ValidateForeachPowList(gert::TilingContext* context)
{
    return ForeachFlatRegbaseValidation::ValidateHomogeneous<2>(context, IsForeachPowListDtype);
}

static ge::graphStatus ForeachPowListTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachPowList(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ForeachFlatRegbaseTiling::Build<2>(context);
}

static ge::graphStatus TilingParseForForeachPowList([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachPowList)
    .Tiling(ForeachPowListTilingFunc)
    .TilingParse<ForeachPowListCompileInfo>(TilingParseForForeachPowList);
} // namespace optiling
