/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 */

#include "max_pool_v3.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;
namespace l0op {

OP_TYPE_REGISTER(MaxPoolV3);

static const aclTensor *MaxPoolV3AiCore(const aclTensor *x, aclTensor *y,
                                         const aclIntArray *ksize,
                                         const aclIntArray *strides,
                                         const aclIntArray *pads,
                                         bool ceilMode,
                                         aclOpExecutor *executor) {
    L0_DFX(MaxPoolV3AiCore, x, y);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(MaxPoolV3,
        OP_INPUT(x), OP_OUTPUT(y),
        OP_ATTR(ksize, strides, pads, ceilMode));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPoolV3AiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return nullptr);
    return y;
}

const aclTensor *MaxPoolV3(const aclTensor *x, const aclIntArray *ksize,
                            const aclIntArray *strides, const aclIntArray *pads,
                            bool ceilMode, aclTensor *out, aclOpExecutor *executor) {
    // Pass through the pre-allocated output tensor (shape determined by InferShape)
    return MaxPoolV3AiCore(x, out, ksize, strides, pads, ceilMode, executor);
}

}  // namespace l0op
