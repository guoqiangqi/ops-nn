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
static const size_t X_INDEX = 0;
static const size_t ATTEN_MASK_INDEX = 1;
static const size_t RELATIVE_POS_BIAS_INDEX = 2;


static graphStatus MaksedHostExecuteFunc(OpExecuteContext* host_api_ctx)
{
  OP_CHECK_IF(host_api_ctx == nullptr,
    OP_LOGE("aclnnfallback", "host_api_ctx is null"), return GRAPH_FAILED);

  auto x = host_api_ctx->GetInputTensor(X_INDEX);
  OP_CHECK_IF(x == nullptr,
    OP_LOGE("aclnnfallback", "x is null"), return GRAPH_FAILED);

  auto relative_pos_bias = host_api_ctx->GetInputTensor(RELATIVE_POS_BIAS_INDEX);
  OP_CHECK_IF(relative_pos_bias == nullptr,
    OP_LOGE("aclnnfallback", "relative_pos_bias is null"), return GRAPH_FAILED);
  auto y = host_api_ctx->GetOutputTensor(0);
  OP_CHECK_IF(y == nullptr,
    OP_LOGE("aclnnfallback", "y is null"), return GRAPH_FAILED);

  auto atten_mask = host_api_ctx->GetOptionalInputTensor(ATTEN_MASK_INDEX);

  auto attrs = host_api_ctx->GetAttrs();
  const float* scale_value = attrs->GetAttrPointer<float>(0);
  const int32_t* inner_precision_mode = attrs->GetAttrPointer<int32_t>(1);

  auto api_ret = EXEC_OPAPI_CMD(aclnnMaskedSoftmaxWithRelPosBias, x, atten_mask, relative_pos_bias,
                                *scale_value, *inner_precision_mode, 
                                y);
  OP_CHECK_IF(api_ret != GRAPH_SUCCESS,
    OP_LOGE("aclnnfallback", "api_ret faild:%d", api_ret), return GRAPH_FAILED);

  return GRAPH_SUCCESS;
}

IMPL_OP(MaskedSoftmaxWithRelPosBias).OpExecuteFunc(MaksedHostExecuteFunc);
}  // namespace fallback

#ifdef __cplusplus
}
#endif
