/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fallback_scatterlist.cpp
 * \brief fallback function of op scatterlist
 */
#include <vector>
#include "op_fallback.h"

#ifdef __cplusplus
extern "C" {
#endif
namespace fallback {

using namespace ge;
using namespace gert;
static const size_t VAR_INDEX = 0;
static const size_t INDICES_INDEX = 1;
static const size_t UPDATA_INDEX = 2;
static const size_t MAX_TENSOR_NUM = 256;

static graphStatus ScatterNdUpdateHostExecuteFunc(OpExecuteContext* host_api_ctx) {
  OP_CHECK_IF(host_api_ctx == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "host_api_ctx is null"), return GRAPH_FAILED);
  OP_LOGD(host_api_ctx->GetNodeName(), "Enter ScatterNdUpdateHostExecuteFunc.");

  auto var = host_api_ctx->GetInputTensor(VAR_INDEX);
  OP_CHECK_IF(var == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "var is null"), return GRAPH_FAILED);

  auto indices = host_api_ctx->GetInputTensor(INDICES_INDEX);
  OP_CHECK_IF(indices == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "indices is null"), return GRAPH_FAILED);

  auto update = host_api_ctx->GetInputTensor(UPDATA_INDEX);
  OP_CHECK_IF(update == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "update is null"), return GRAPH_FAILED);

  // execute opapi
  auto api_ret = EXEC_OPAPI_CMD(aclnnScatterNdUpdate, var, indices, update);
  OP_CHECK_IF(api_ret != GRAPH_SUCCESS, 
    OP_LOGE(host_api_ctx->GetNodeName(), "api_ret faild:%d", api_ret), return GRAPH_FAILED);

  return GRAPH_SUCCESS;
}

IMPL_OP(ScatterNdUpdate).OpExecuteFunc(ScatterNdUpdateHostExecuteFunc);
}  // namespace fallback

#ifdef __cplusplus
}
#endif
