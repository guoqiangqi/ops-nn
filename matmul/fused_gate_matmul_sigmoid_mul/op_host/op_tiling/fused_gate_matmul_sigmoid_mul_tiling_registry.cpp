/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/fused_gate_matmul_sigmoid_mul_tiling.h"
#include "arch35/fused_gate_matmul_sigmoid_mul_tiling_strategy.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"

namespace optiling {
using fused_gate_matmul_sigmoid_mul::FusedGateMatmulSigmoidMulCompileInfo;
using fused_gate_matmul_sigmoid_mul::FusedGateMatmulSigmoidMulTiling;
using fused_gate_matmul_sigmoid_mul::GetFusedGateMatmulSigmoidMulPlatformInfo;

constexpr int32_t TILING_PRIORITY = fused_gate_matmul_sigmoid_mul::strategy::BASE;
REGISTER_TILING_TEMPLATE("FusedGateMatmulSigmoidMul", FusedGateMatmulSigmoidMulTiling, TILING_PRIORITY);

static ge::graphStatus FusedGateMatmulSigmoidMulTilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr, OP_LOGE("FusedGateMatmulSigmoidMul", "context is null."),
                    return ge::GRAPH_FAILED);
    return FusedGateMatmulSigmoidMulTiling(context).DoTiling();
}

static ge::graphStatus TilingPrepareForFusedGateMatmulSigmoidMul(gert::TilingParseContext* context)
{
    OP_TILING_CHECK(context == nullptr, OP_LOGE("FusedGateMatmulSigmoidMul", "context is null."),
                    return ge::GRAPH_FAILED);
    auto* platformInfo = context->GetPlatformInfo();
    auto* compileInfo = context->GetCompiledInfo<FusedGateMatmulSigmoidMulCompileInfo>();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    GetFusedGateMatmulSigmoidMulPlatformInfo(platform, *compileInfo);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGateMatmulSigmoidMul)
    .Tiling(FusedGateMatmulSigmoidMulTilingFunc)
    .TilingParse<FusedGateMatmulSigmoidMulCompileInfo>(TilingPrepareForFusedGateMatmulSigmoidMul);
} // namespace optiling
