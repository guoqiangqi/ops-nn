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
 * \file foreach_atan_tiling.cpp
 * \brief Operator-owned validation plus shared flat RegBase tiling for ForeachAtan.
 */
#include "register/op_impl_registry.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_tiling.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_validator.h"

namespace optiling {
struct ForeachAtanCompileInfo {};

static bool IsForeachAtanDtype(ge::DataType dtype) { return ForeachFlatRegbaseValidation::IsFloatFamily(dtype); }

static ge::graphStatus ValidateForeachAtan(gert::TilingContext* context)
{
    return ForeachFlatRegbaseValidation::ValidateHomogeneous<1>(context, IsForeachAtanDtype);
}

static ge::graphStatus ForeachAtanTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachAtan(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ForeachFlatRegbaseTiling::Build<1>(context);
}

static ge::graphStatus TilingParseForForeachAtan([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachAtan)
    .Tiling(ForeachAtanTilingFunc)
    .TilingParse<ForeachAtanCompileInfo>(TilingParseForForeachAtan);
} // namespace optiling
