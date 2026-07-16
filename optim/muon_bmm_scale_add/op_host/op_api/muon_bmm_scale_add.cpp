/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include "muon_bmm_scale_add.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MuonBmmScaleAdd);

const aclTensor* MuonBmmScaleAdd(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, float alpha,
                                 float beta, bool hasBeta, aclTensor* y, aclOpExecutor* executor)
{
    L0_DFX(MuonBmmScaleAdd, x1, x2, bias, alpha, beta, hasBeta, y);

    auto ret = INFER_SHAPE(MuonBmmScaleAdd, OP_INPUT(x1, x2, bias), OP_OUTPUT(y), OP_ATTR(alpha, beta, hasBeta));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_INFERSHAPE_ERROR, "MuonBmmScaleAdd infer shape failed.");
        return nullptr;
    }

    ret = ADD_TO_LAUNCHER_LIST_AICORE(MuonBmmScaleAdd, OP_INPUT(x1, x2, bias), OP_OUTPUT(y),
                                      OP_ATTR(alpha, beta, hasBeta));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_STATIC_WORKSPACE_INVALID, "MuonBmmScaleAdd ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }
    return y;
}

} // namespace l0op
