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
 * @file smooth_l1_loss_grad.cpp
 * @brief ACLNN L0 API 实现 - SmoothL1LossGrad
 *
 * L0 API 职责：平台检查（DAV_3510）、InferShape（gradient.shape=predict.shape）、Kernel 调度。
 * sigma（double→float）经 OP_ATTR 下发，Tiling 侧按 float 读取计算 negSigma=-sigma、recipSigma=1/sigma。
 */

#include "smooth_l1_loss_grad.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(SmoothL1LossGrad);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_FLOAT
};

static bool IsAiCoreSupport(const aclTensor* predict)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(npuArch == NpuArch::DAV_3510,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "SmoothL1LossGrad not supported on this platform: npuArch=%d.",
                     static_cast<int>(npuArch)),
             return false);
    OP_CHECK(CheckType(predict->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "SmoothL1LossGrad not supported: dtype=%d. Supports FLOAT16/BF16/FLOAT.",
                     static_cast<int>(predict->GetDataType())),
             return false);
    return true;
}

static const aclTensor* SmoothL1LossGradAiCore(
    const aclTensor* predict, const aclTensor* label, const aclTensor* dout,
    float sigma, const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(SmoothL1LossGradAiCore, predict, label, dout, sigma, out);

    // sigma 经 OP_ATTR 下发（与 def.cpp / proto REG_OP 的 sigma 属性索引一致）。
    // sigma 必须为 float：OP_ATTR 按 C++ 变量类型序列化，op 属性注册为 Float（4B），
    //   Tiling 侧 GetAttrPointer<float>(0) 读取并计算 negSigma=-sigma、recipSigma=1/sigma。
    //   （若为 double 则序列化 8B，Tiling 读低 4B，sigma=1.0 会误读为 0.0f。）
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(SmoothL1LossGrad,
        OP_INPUT(predict), OP_INPUT(label), OP_INPUT(dout),
        OP_OUTPUT(out), OP_ATTR(sigma));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SmoothL1LossGradAiCore failed."),
        return nullptr);
    return out;
}

const aclTensor* SmoothL1LossGrad(const aclTensor* predict, const aclTensor* label,
                                  const aclTensor* dout, float sigma, aclOpExecutor* executor)
{
    // InferShape：gradient.shape = predict.shape（无广播）；输出 dtype = 输入 dtype（无提升）
    const aclTensor* out = executor->AllocTensor(predict->GetViewShape(), predict->GetDataType());
    OP_CHECK(out != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SmoothL1LossGrad AllocTensor failed."),
             return nullptr);

    OP_CHECK(IsAiCoreSupport(predict),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "IsAiCoreSupport check failed."),
             return nullptr);

    return SmoothL1LossGradAiCore(predict, label, dout, sigma, out, executor);
}

} // namespace l0op
