/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>
#include "aclnn/aclnn_base.h"
#include "op_api/op_api_def_nn.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "soft_shrink_grad.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "op_common/log/log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_softshrink_backward.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

constexpr const char* OP_NAME = "aclnnSoftshrinkBackward";

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<DataType> ASCEND910_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16};

static const std::initializer_list<DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                              DataType::DT_BF16};

static inline const std::initializer_list<DataType>& GetDtypeSupportList()
{
    if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910 ||
        GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND310P ||
        GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND310B) {
        return ASCEND910_DTYPE_SUPPORT_LIST;
    } else {
        return ASCEND910B_DTYPE_SUPPORT_LIST;
    }
}

static inline bool CheckNotNull(const aclTensor* gradOutput, const aclTensor* self, const aclScalar* lambd,
                                const aclTensor* gradInput)
{
    OP_CHECK_NULL(gradOutput, return false);
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(lambd, return false);
    OP_CHECK_NULL(gradInput, return false);
    return true;
}

static inline bool CheckDtypeValid(const aclTensor* gradOutput, const aclTensor* self,
                                   [[maybe_unused]] const aclScalar* lambd, const aclTensor* gradInput)
{
    auto supportList = GetDtypeSupportList();

    // 检查gradOutput的数据类型是否在SoftShrinkGrad算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(gradOutput, supportList, return false);

    // 检查self的数据类型是否在SoftShrinkGrad算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(self, supportList, return false);

    // 检查gradInput的数据类型是否在支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(gradInput, supportList, return false);

    // 检查gradOutput、self和gradInput的数据类型是否完全一致（不支持混合dtype）
    OP_CHECK_DTYPE_NOT_SAME(gradOutput, self, return false);
    OP_CHECK_DTYPE_NOT_SAME(gradOutput, gradInput, return false);

    return true;
}

static inline bool CheckShapeValid(const aclTensor* gradOutput, const aclTensor* self, const aclTensor* gradInput)
{
    OP_CHECK_MAX_DIM(gradOutput, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(self, MAX_SUPPORT_DIMS_NUMS, return false);

    // 检查gradOutput和self的shape是否完全一致（不支持broadcast）
    OP_CHECK_SHAPE_NOT_EQUAL(gradOutput, self, return false);

    // 检查gradInput的shape是否与输入完全一致（不支持broadcast）
    OP_CHECK_SHAPE_NOT_EQUAL(gradOutput, gradInput, return false);

    return true;
}

static inline bool CheckFormatValid(const aclTensor* gradOutput, const aclTensor* self, const aclTensor* gradInput)
{
    // 检查输入输出格式：def 声明仅支持 FORMAT_ND，运行时显式拒绝私有格式
    if (op::IsPrivateFormat(gradOutput->GetStorageFormat()) || op::IsPrivateFormat(self->GetStorageFormat()) ||
        op::IsPrivateFormat(gradInput->GetStorageFormat())) {
        std::string incorrectFormats = op::ToString(gradOutput->GetStorageFormat()).GetString() + std::string(", ") +
                                       op::ToString(self->GetStorageFormat()).GetString() + std::string(", ") +
                                       op::ToString(gradInput->GetStorageFormat()).GetString();
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(OP_NAME, "gradOutput, self, gradInput", incorrectFormats,
                                                "only FORMAT_ND is supported, private format is not allowed");
        return false;
    }
    return true;
}

static inline aclnnStatus CheckParams(const aclTensor* gradOutput, const aclTensor* self, const aclScalar* lambd,
                                      const aclTensor* gradInput)
{
    // 检查参数是否为空指针
    CHECK_RET(CheckNotNull(gradOutput, self, lambd, gradInput), ACLNN_ERR_PARAM_NULLPTR);

    // 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    CHECK_RET(CheckDtypeValid(gradOutput, self, lambd, gradInput), ACLNN_ERR_PARAM_INVALID);

    // 检查是否shape一致
    CHECK_RET(CheckShapeValid(gradOutput, self, gradInput), ACLNN_ERR_PARAM_INVALID);

    // 检查输入输出格式是否均为非私有格式（仅支持FORMAT_ND）
    CHECK_RET(CheckFormatValid(gradOutput, self, gradInput), ACLNN_ERR_PARAM_INVALID);

    // 检查输入的lambd不是NaN且大于等于0
    float lambdValue = lambd->ToFloat();
    if (std::isnan(lambdValue) || lambdValue < 0.0f) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "lambd", std::to_string(lambdValue).c_str(),
                                              "lambd must not be NaN and must be greater or equal to 0");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSoftshrinkBackwardGetWorkspaceSize(const aclTensor* gradOutput, const aclTensor* self,
                                                    const aclScalar* lambd, aclTensor* gradInput,
                                                    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnSoftshrinkBackward, DFX_IN(gradOutput, self, lambd), DFX_OUT(gradInput));

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(gradOutput, self, lambd, gradInput);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 支持空进空出
    if (gradOutput->IsEmpty() || gradInput->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入gradOutput转换成连续的tensor
    auto gradOutputContiguous = l0op::Contiguous(gradOutput, uniqueExecutor.get());
    CHECK_RET(gradOutputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将输入self转换成连续的tensor
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将lambd转为float类型
    float lambdValue = lambd->ToFloat();

    // 调用SoftShrinkGrad算子kernel
    auto softShrinkBackwardOpOut = l0op::SoftShrinkGrad(gradOutputContiguous, selfContiguous, lambdValue,
                                                        uniqueExecutor.get());
    CHECK_RET(softShrinkBackwardOpOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出gradInput上，gradInput可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(softShrinkBackwardOpOut, gradInput, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // 需要把 uniqueExecutor持有executor转移给executor
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSoftshrinkBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSoftshrinkBackward);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
