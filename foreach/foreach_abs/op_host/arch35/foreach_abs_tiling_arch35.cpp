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
 * \file foreach_abs_tiling_arch35.cpp
 * \brief Operator-owned validation plus shared flat RegBase tiling for ForeachAbs.
 */
#include "register/op_impl_registry.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_tiling.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_validator.h"

namespace optiling {
struct ForeachAbsCompileInfo {};

static bool IsForeachAbsDtype(ge::DataType dtype) { return ForeachFlatRegbaseValidation::IsFloatFamily(dtype); }

static ge::graphStatus ValidateForeachAbs(gert::TilingContext* context)
{
    return ForeachFlatRegbaseValidation::ValidateHomogeneous<1>(context, IsForeachAbsDtype);
}

static ge::graphStatus ForeachAbsTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachAbs(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ForeachFlatRegbaseTiling::Build<1>(context);
}

static ge::graphStatus TilingParseForForeachAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachAbs).Tiling(ForeachAbsTilingFunc).TilingParse<ForeachAbsCompileInfo>(TilingParseForForeachAbs);
} // namespace optiling
