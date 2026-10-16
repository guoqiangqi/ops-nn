/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant.cpp
 * \brief l0op layer implementation of GroupedMatmulSituQuant: allocates the two outputs,
 *        runs the registered InferShape, and adds the op to the AICore launch list.
 */
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "grouped_matmul_situ_quant.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(GroupedMatmulSituQuant);

const std::array<aclTensor*, GROUPED_MATMUL_SITU_QUANT_OUT_NUM> GroupedMatmulSituQuant(
    const aclTensor* x, const aclTensor* weight, const aclTensor* deqScale, const aclTensor* perTokenScale,
    const aclTensor* groupList, double beta, double linearBeta, bool activateLeft, int64_t groupListType,
    aclOpExecutor* executor)
{
    L0_DFX(GroupedMatmulSituQuant, x, weight, deqScale, perTokenScale, groupList, beta, linearBeta, activateLeft,
           groupListType);

    // x: (totalM, K); weight: (E, K, N); y: (totalM, H);
    // yScale: (totalM, ceil(H/64), 2), H=N/2.
    const op::Shape xShape = x->GetViewShape();
    const op::Shape wShape = weight->GetViewShape();
    const int64_t totalM = xShape.GetDim(xShape.GetDimNum() - 2);
    const int64_t n = wShape.GetDim(wShape.GetDimNum() - 1);

    op::Shape yOutShape = xShape;
    yOutShape.SetDim(xShape.GetDimNum() - 1, n / 2);
    const int64_t outputWidth = n / 2;
    op::Shape yScaleOutShape = {totalM, (outputWidth + 63) / 64, 2};

    auto yOut = executor->AllocTensor(yOutShape, ge::DT_FLOAT8_E4M3FN, Format::FORMAT_ND);
    auto yScaleOut = executor->AllocTensor(yScaleOutShape, ge::DT_FLOAT8_E8M0, Format::FORMAT_ND);
    if (yOut == nullptr || yScaleOut == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "alloc tensor failed.");
        return {yOut, yScaleOut};
    }

    // Both InferShape and the launcher must receive the registered Float
    // attributes as float. The public ACLNN scalar ABI remains double.
    const float betaFloat = static_cast<float>(beta);
    const float linearBetaFloat = static_cast<float>(linearBeta);
    auto ret = INFER_SHAPE(GroupedMatmulSituQuant, OP_INPUT(x, weight, deqScale, perTokenScale, groupList),
                           OP_OUTPUT(yOut, yScaleOut), OP_ATTR(betaFloat, linearBetaFloat, activateLeft, groupListType));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "InferShape failed.");
        return {nullptr, nullptr};
    }

    // Float attrs must be packed as float: the tiling reads them via GetAttrPointer<float>,
    // and a raw double arrives as DT_DOUBLE, which fails the attr fetch (561103).
    ret = ADD_TO_LAUNCHER_LIST_AICORE(GroupedMatmulSituQuant,
                                      OP_INPUT(x, weight, deqScale, perTokenScale, groupList),
                                      OP_OUTPUT(yOut, yScaleOut),
                                      OP_ATTR(betaFloat, linearBetaFloat, activateLeft, groupListType));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return {nullptr, nullptr};
    }
    return {yOut, yScaleOut};
}

} // namespace l0op
