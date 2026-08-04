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
 * \file fallback_quant_update_scatter.cpp
 * \brief fallback function of op QuantUpdateScatter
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
static const size_t UPDATES_INDEX = 2;
static const size_t QUANT_SCALES_INDEX = 3;
static const size_t QUANT_ZERO_POINTS_INDEX = 4;

static graphStatus QuantUpdateScatterHostExecuteFunc(OpExecuteContext* host_api_ctx) {
  OP_CHECK_IF(host_api_ctx == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "host_api_ctx is null"), return GRAPH_FAILED);
  OP_LOGD(host_api_ctx->GetNodeName(), "QuantUpdateScatterHostExecuteFunc in ");

  auto var = host_api_ctx->GetInputTensor(VAR_INDEX);
  OP_CHECK_IF(var == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "var is null"), return GRAPH_FAILED);

  auto indices = host_api_ctx->GetInputTensor(INDICES_INDEX);
  OP_CHECK_IF(indices == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "indices is null"), return GRAPH_FAILED);

  auto updates = host_api_ctx->GetInputTensor(UPDATES_INDEX);
  OP_CHECK_IF(updates == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "updates is null"), return GRAPH_FAILED);

  auto quant_scales = host_api_ctx->GetInputTensor(QUANT_SCALES_INDEX);
  OP_CHECK_IF(quant_scales == nullptr, OP_LOGE(host_api_ctx->GetNodeName(), "quant_scales is null"), return GRAPH_FAILED);

  auto quant_zero_points = host_api_ctx->GetOptionalInputTensor(QUANT_ZERO_POINTS_INDEX);

  auto attrs = host_api_ctx->GetAttrs();
  const int64_t* axis = attrs->GetAttrPointer<int64_t>(1);
  const int64_t* quant_axis = attrs->GetAttrPointer<int64_t>(2);

  // execute opapi
  const int64_t reduction = 1;
  auto api_ret = EXEC_OPAPI_CMD(aclnnInplaceQuantScatter, var, indices, updates, quant_scales, quant_zero_points, *axis,
                                *quant_axis, reduction);
  OP_CHECK_IF(api_ret != GRAPH_SUCCESS, 
    OP_LOGE(host_api_ctx->GetNodeName(), "api_ret faild:%d", api_ret), return GRAPH_FAILED);

  return GRAPH_SUCCESS;
}

IMPL_OP(QuantUpdateScatter).OpExecuteFunc(QuantUpdateScatterHostExecuteFunc);
}  // namespace fallback

#ifdef __cplusplus
}
#endif
