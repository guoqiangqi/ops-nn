/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_syrk_tiling.cpp
 * \brief GemmSyrk tiling entry: routes to the GemmSyrk tiling facade.
 */
#include "gemm_syrk_tiling.h"

#include "gemm_syrk_simplifiedkey.h"
#include "gemm_syrk_tiling_facade.h"
#include "matmul/common/op_host/op_tiling/debug_tiling.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_compile_info_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_platform_common.h"
#include "register/op_impl_registry.h"
#include "matmul/common/op_host/log_format_util.h"

namespace {
using namespace optiling;

ge::graphStatus GemmSyrkTilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("GemmSyrk", "context is null"),
                    return ge::GRAPH_FAILED);
    if (!IsAdvancedSocVersion(context)) {
        OP_LOGE("GemmSyrk", "does not support npu arch");
        return ge::GRAPH_FAILED;
    }

    NpuArch npuArch;
    OP_TILING_CHECK(GetSocVersion(context, npuArch) == ge::GRAPH_FAILED,
                    CUBE_INNER_ERR_REPORT(context->GetNodeName(), "fail to get npu arch"), return ge::GRAPH_FAILED);
    if (npuArch != NpuArch::DAV_3510) {
        OP_LOGE(context->GetNodeName(), "GemmSyrk only supports DAV_3510 (Ascend 950 / 350)");
        return ge::GRAPH_FAILED;
    }

    return gemm_syrk::GemmSyrkTiling(context).DoTiling();
}

} // namespace

namespace optiling {
IMPL_OP_OPTILING(GemmSyrk)
    .Tiling(GemmSyrkTilingFunc)
    .TilingParse<MatmulV3CompileInfo>(matmul_v3_advanced::InitCompileInfo)
    .GenSimplifiedKey(gemm_syrk::GenSimplifiedKey);
} // namespace optiling
