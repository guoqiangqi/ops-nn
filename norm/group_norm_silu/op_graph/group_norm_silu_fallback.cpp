/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_fallback.h"

#ifdef __cplusplus
extern "C" {
#endif

namespace fallback {
using namespace ge;
using namespace gert;
constexpr size_t selfIndex = 0;
constexpr size_t gammaIndex = 1;
constexpr size_t betaIndex = 2;
constexpr size_t outIndex = 0;
constexpr size_t meanOutIndex = 1;
constexpr size_t rstdOutIndex = 2;
constexpr size_t firstAttrIndex = 0;
constexpr size_t secondAttrIndex = 1;
constexpr size_t thirdAttrIndex = 2;

static graphStatus GroupNormSiluExecuteFunc(OpExecuteContext* host_api_ctx)
{
    OP_CHECK_IF(
        host_api_ctx == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "host_api_ctx is null"), return GRAPH_FAILED);
    OP_LOGD(host_api_ctx->GetNodeName(), "Enter GroupNormSilu fallback.");

    auto self = host_api_ctx->GetInputTensor(selfIndex);
    OP_CHECK_IF(self == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "self is null"), return GRAPH_FAILED);

    auto gamma = host_api_ctx->GetOptionalInputTensor(gammaIndex);
    auto beta = host_api_ctx->GetOptionalInputTensor(betaIndex);

    auto out = host_api_ctx->GetOutputTensor(outIndex);
    OP_CHECK_IF(out == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "out is null"), return GRAPH_FAILED);

    auto meanOut = host_api_ctx->GetOutputTensor(meanOutIndex);
    OP_CHECK_IF(meanOut == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "meanOut is null"), return GRAPH_FAILED);

    auto rstdOut = host_api_ctx->GetOutputTensor(rstdOutIndex);
    OP_CHECK_IF(rstdOut == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "rstdOut is null"), return GRAPH_FAILED);

    auto attrs = host_api_ctx->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "attrs is null"), return GRAPH_FAILED);

    const int32_t* group = attrs->GetAttrPointer<int32_t>(firstAttrIndex);
    const float* epsValue = attrs->GetAttrPointer<float>(secondAttrIndex);
    double eps = *epsValue;
    bool activateSilu = *(attrs->GetAttrPointer<bool>(thirdAttrIndex));

    // execute opapi
    auto api_ret =
        EXEC_OPAPI_CMD(aclnnGroupNormSiluV2, self, gamma, beta, *group, eps, activateSilu, out, meanOut, rstdOut);
    OP_CHECK_IF(
        api_ret != GRAPH_SUCCESS, OP_LOGE(host_api_ctx->GetNodeName(), "api_ret faild:%d", api_ret),
        return GRAPH_FAILED);

    OP_LOGD(host_api_ctx->GetNodeName(), "End GroupNormSilu fallback.");
    return GRAPH_SUCCESS;
}

IMPL_OP(GroupNormSilu).OpExecuteFunc(GroupNormSiluExecuteFunc);

} // namespace fallback

#ifdef __cplusplus
}
#endif
