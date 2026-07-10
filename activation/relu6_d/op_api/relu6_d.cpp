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
 * @file relu6_d.cpp
 * @brief ACLNN L0 API 实现 - Relu6D
 *
 * L0 API 职责：平台检查（DAV_3510）、InferShape（y.shape=x.shape）、Kernel 调度。
 * scale（double）经 OP_ATTR 下发，Tiling 侧按 float 读取计算 upperThreshold=6*scale。
 */

#include "relu6_d.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Relu6D);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT16, DataType::DT_BF16,
                                                                              DataType::DT_FLOAT, DataType::DT_INT32};

static bool IsAiCoreSupport(const aclTensor* x)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(npuArch == NpuArch::DAV_3510,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Relu6D not supported on this platform: npuArch=%d.",
                     static_cast<int>(npuArch)),
             return false);
    OP_CHECK(CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Relu6D not supported: dtype=%d. Supports FLOAT16/BF16/FLOAT/INT32.",
                     static_cast<int>(x->GetDataType())),
             return false);
    return true;
}

static const aclTensor* Relu6DAiCore(const aclTensor* x, float scale, const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(Relu6DAiCore, x, scale, out);

    // scale 经 OP_ATTR 下发（与 def.cpp / proto REG_OP 的 scale 属性索引一致）。
    // scale 必须为 float：OP_ATTR 按 C++ 变量类型序列化，op 属性注册为 Float（4B），
    //   Tiling 侧 GetAttrPointer<float>(0) 读取并计算 upperThreshold = 6*scale。
    //   （若为 double 则序列化 8B，Tiling 读低 4B，scale=1.0 会误读为 0.0f。）
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Relu6D, OP_INPUT(x), OP_OUTPUT(out), OP_ATTR(scale));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Relu6DAiCore failed."), return nullptr);
    return out;
}

const aclTensor* Relu6D(const aclTensor* x, float scale, aclOpExecutor* executor)
{
    // InferShape：y.shape = x.shape（无广播）；输出 dtype = 输入 dtype（无提升）
    const aclTensor* out = executor->AllocTensor(x->GetViewShape(), x->GetDataType());
    OP_CHECK(out != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Relu6D AllocTensor failed."), return nullptr);

    OP_CHECK(IsAiCoreSupport(x), OP_LOGE(ACLNN_ERR_PARAM_INVALID, "IsAiCoreSupport check failed."), return nullptr);

    return Relu6DAiCore(x, scale, out, executor);
}

} // namespace l0op
