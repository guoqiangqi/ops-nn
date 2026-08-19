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
struct ForeachMaximumListCompileInfo {};

static bool IsForeachMaximumListDtype(ge::DataType dtype)
{
    return ForeachFlatRegbaseValidation::IsFloatFamily(dtype) || dtype == ge::DT_INT32;
}

static ge::graphStatus ValidateForeachMaximumList(gert::TilingContext* context)
{
    return ForeachFlatRegbaseValidation::ValidateHomogeneous<2>(context, IsForeachMaximumListDtype);
}

static ge::graphStatus ForeachMaximumListTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachMaximumList(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ForeachFlatRegbaseTiling::Build<2>(context);
}

static ge::graphStatus TilingParseForForeachMaximumList([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachMaximumList)
    .Tiling(ForeachMaximumListTilingFunc)
    .TilingParse<ForeachMaximumListCompileInfo>(TilingParseForForeachMaximumList);
} // namespace optiling
