/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/**
 * @file hard_shrink.cpp
 * @brief ACLNN L0 API 实现 - HardShrink 算子
 *
 * L0 API 职责：形状推导、Kernel 调度
 * L2 API 职责：参数检查、Contiguous/ViewCopy 处理
 */

#include "hard_shrink.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(HardShrink);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_BF16
};

static bool IsAiCoreSupport(const aclTensor* self)
{
    return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

static const aclTensor* HardShrinkAiCore(const aclTensor* self, const aclScalar* lambd,
                                          const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(HardShrinkAiCore, self, lambd, out);

    // lambd 作为 Attr 传递（不再作为 Input tensor）
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(HardShrink,
        OP_INPUT(self), OP_OUTPUT(out), OP_ATTR(lambd));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "HardShrinkAiCore ADD_TO_LAUNCHER_LIST_AICORE failed: %d", ret),
        return nullptr);
    return out;
}

/**
 * @brief L0 API 入口
 *
 * 流程：
 * 1. IsAiCoreSupport - 判断是否支持
 * 2. AllocTensor     - 分配输出 Tensor
 * 3. HardShrinkAiCore - 调用 Kernel
 */
const aclTensor* HardShrink(const aclTensor* self, const aclScalar* lambd, aclOpExecutor* executor)
{
    const aclTensor* out = nullptr;

    if (!IsAiCoreSupport(self)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "HardShrink not supported: dtype=%d. Supported: FLOAT16, FLOAT, BF16.",
                static_cast<int>(self->GetDataType()));
        return nullptr;
    }

    // 输出 shape = 输入 shape，dtype = 输入 dtype
    out = executor->AllocTensor(self->GetViewShape(), self->GetDataType());

    return HardShrinkAiCore(self, lambd, out, executor);
}

} // namespace l0op
