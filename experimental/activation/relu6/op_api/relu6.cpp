/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file relu6.cpp
 * @brief ACLNN L0 API 实现 - Relu6 激活函数
 *
 * L0 API 职责：形状推导、Kernel 调度
 * L2 API 职责：参数检查、Contiguous/ViewCopy 处理
 *
 * Relu6 公式: y = min(max(x, 0), 6)
 */

#include "relu6.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Relu6);

// AI Core 支持的数据类型列表
static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_INT32, DataType::DT_BF16
};

/// \brief 判断是否在 AI Core 上支持
static bool IsAiCoreSupport(const aclTensor* x)
{
    return CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

/// \brief Relu6 形状推导
/// 逐元素计算，输出 shape 与输入 shape 完全相同
static bool Relu6InferShape(const op::Shape& xShape, op::Shape& outShape)
{
    outShape = xShape;  // 逐元素计算，输出 shape 与输入一致
    return true;
}

/// \brief 调用 AI Core Kernel 执行计算
static const aclTensor* Relu6AiCore(const aclTensor* x, const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(Relu6AiCore, x, out);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Relu6,
        OP_INPUT(x), OP_OUTPUT(out));
    OP_CHECK(ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Relu6AiCore failed."),
        return nullptr);
    return out;
}

/**
 * @brief L0 API 入口
 *
 * 流程：
 * 1. InferShape      - 形状推导（逐元素，输出 shape = 输入 shape）
 * 2. IsAiCoreSupport - 判断执行路径
 * 3. AllocTensor     - 分配输出 Tensor
 * 4. Relu6AiCore     - 调用 Kernel
 */
const aclTensor* Relu6(const aclTensor* x, aclOpExecutor* executor)
{
    Shape outShape;
    if (!Relu6InferShape(x->GetViewShape(), outShape)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Infer shape failed.");
        return nullptr;
    }

    if (!IsAiCoreSupport(x)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Relu6 not supported: dtype=%d", static_cast<int>(x->GetDataType()));
        return nullptr;
    }

    const aclTensor* out = executor->AllocTensor(outShape, x->GetDataType());
    return Relu6AiCore(x, out, executor);
}

} // namespace l0op
