/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/dualmatmuladd_tiling.h"

#include "register/op_def_registry.h"
#include "op_host/tiling_templates_registry.h"

using optiling::dual_matmul_add::DualMatmulAddTiling;

namespace {
static const int32_t DUAL_MATMUL_ADD_TILING_PRIORITY = 0;
} // namespace

namespace optiling {

REGISTER_TILING_TEMPLATE("DualMatmulAdd", DualMatmulAddTiling, DUAL_MATMUL_ADD_TILING_PRIORITY);

static ge::graphStatus DualMatmulAddTilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("DualMatmulAdd", "context is null"), return ge::GRAPH_FAILED);
    auto platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, CUBE_INNER_ERR_REPORT("DualMatmulAdd", "platformInfo is null"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto socVersion = ascendcPlatform.GetSocVersion();
    OP_TILING_CHECK(socVersion != platform_ascendc::SocVersion::ASCEND950,
                    CUBE_INNER_ERR_REPORT("DualMatmulAdd",
                        "DualMatmulAdd only supports Ascend950, current socVersion is %d",
                        static_cast<int32_t>(socVersion)),
                    return ge::GRAPH_FAILED);
    return DualMatmulAddTiling(context).DoTiling();
}

static ge::graphStatus TilingPrepareForDualMatmulAdd(gert::TilingParseContext* context)
{
    OP_TILING_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("DualMatmulAdd", "context is null"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DualMatmulAdd)
    .Tiling(DualMatmulAddTilingFunc)
    .TilingParse<void>(TilingPrepareForDualMatmulAdd);
} // namespace optiling
