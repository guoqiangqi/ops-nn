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
 * \file gemv_sigmoid_tiling_registry.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "arch35/gemv_sigmoid_tiling.h"
#include "op_host/tiling_templates_registry.h"
#include "error_util.h"

using Ops::NN::Optiling::TilingRegistry;

namespace optiling {
constexpr int32_t BASIC_TEMPLATE_PRIORITY = 0;
REGISTER_TILING_TEMPLATE("GemvSigmoid", GemvSigmoidTiling, BASIC_TEMPLATE_PRIORITY);

static ge::graphStatus GemvSigmoidTilingFunc(gert::TilingContext* context)
{
    OP_LOGE_IF(context == nullptr, ge::GRAPH_FAILED, "GemvSigmoid", "tilingContext is null");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingParseForGemvSigmoid(gert::TilingParseContext* context)
{
    OP_LOGE_IF(context == nullptr, ge::GRAPH_FAILED, "GemvSigmoid", "tilingParseContext is null");
    auto* platformInfo = context->GetPlatformInfo();
    // Runtime tiling obtains platform information if it is unavailable during tiling parse.
    if (platformInfo == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    auto* compileInfo = context->GetCompiledInfo<GemvSigmoidCompileInfo>();
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    InitGemvSigmoidCompileInfo(platformInfo, *compileInfo);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GemvSigmoid)
    .Tiling(GemvSigmoidTilingFunc)
    .TilingParse<GemvSigmoidCompileInfo>(TilingParseForGemvSigmoid);
} // namespace optiling
