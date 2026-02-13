/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/fill.h"
#include "rms_norm.h"
#include "aclnn_rms_norm.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

constexpr size_t MAX_DIM_LEN = 8;
constexpr size_t Y_INDEX = 0;
constexpr size_t RSTD_INDEX = 1;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<DataType> ASCEND910_DTYPE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT};

static const std::initializer_list<DataType> ASCEND910B_DTYPE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_BF16};

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    if (GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
        GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E) {
        return ASCEND910B_DTYPE_DTYPE_SUPPORT_LIST;
    } else {
        return ASCEND910_DTYPE_DTYPE_SUPPORT_LIST;
    }
}

inline static bool CheckNotNull(const aclTensor* input, const aclTensor* out)
{
    OP_CHECK_NULL(input, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckInputDtype(const aclTensor* input, const aclTensor* gamma)
{
    const auto& supportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(input, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, supportList, return false);
    if (gamma->GetDataType() != DataType::DT_FLOAT) {
        OP_CHECK_DTYPE_NOT_SAME(gamma, input, return false);
    }
    return true;
}

static bool CheckOutputDtype(const aclTensor* out, const aclTensor* rstd)
{
    const auto& supportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(out, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(rstd, supportList, return false);
    
    return true;
}

static bool CheckLen(
    const aclTensor* input, const aclTensor* gamma, const aclTensor* out, const aclTensor* rstd)
{
    OP_CHECK_MAX_DIM(input, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(out, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(gamma, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(rstd, MAX_DIM_LEN, return false);
    return true;
}

static bool CheckShape(
    const aclTensor* input, const aclTensor* gamma, const aclTensor* out, const aclTensor* rstd)
{
    // 1.检查入参维度是否小于8维
    if (!CheckLen(input, gamma, out, rstd)) {
        return false;
    }

    // 7.校验三个输出的shape
    OP_CHECK_SHAPE_NOT_EQUAL(input, out, return false);
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* input, const aclTensor* gamma, const aclTensor* out, const aclTensor* rstd)
{
    // 1. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckInputDtype(input, gamma), ACLNN_ERR_PARAM_INVALID);
    // 2. 检查输出的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckOutputDtype(out, rstd), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(
        CheckShape(input, gamma, out, rstd),
        ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRmsNormGetWorkspaceSize(
    const aclTensor* input, const aclTensor* gamma, double eps, aclTensor* out, aclTensor* rstd,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(
        aclnnRmsNorm, DFX_IN(input, gamma, eps),
        DFX_OUT(out, rstd));

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 检查参数是否为空指针
    CHECK_RET(CheckNotNull(input, out), ACLNN_ERR_PARAM_NULLPTR);

    // 固定写法，参数检查
    auto ret = CheckParams(
        input, gamma, out, rstd);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 固定写法，将输入转换成连续的tensor
    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());
    CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 构造新的weightContiguous
    const aclTensor* weightContiguous = l0op::Contiguous(gamma, uniqueExecutor.get());
    CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 进行RmsNorm计算
    std::array<aclTensor*, 2> rmsNormOut = {nullptr, nullptr};

    l0op::RmsNormParams rmsNormParam;
    rmsNormParam.input = inputContiguous;
    rmsNormParam.gamma = weightContiguous;
    rmsNormParam.rstd = rstd;
    rmsNormParam.eps = eps;

    rmsNormOut = l0op::RmsNorm(rmsNormParam, uniqueExecutor.get());

    // 处理第一个输出
    auto outRes = rmsNormOut[Y_INDEX];
    CHECK_RET(outRes != nullptr, ACLNN_ERR_INNER_NULLPTR);

    OP_LOGD("outRes=[%s].", op::ToString(outRes->GetViewShape()).GetString());

    auto outCast = l0op::Cast(outRes, out->GetDataType(), uniqueExecutor.get());
    CHECK_RET(outCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto outViewCopy = l0op::ViewCopy(outCast, out, uniqueExecutor.get());
    CHECK_RET(outViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // 处理第二个输出
    auto rstdRes = rmsNormOut[RSTD_INDEX];
    CHECK_RET(rstdRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
    OP_LOGD("rstdRes=[%s].", op::ToString(rstdRes->GetViewShape()).GetString());

    auto rstdCast = l0op::Cast(rstdRes, rstd->GetDataType(), uniqueExecutor.get());
    CHECK_RET(rstdCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto rstdViewCopy = l0op::ViewCopy(rstdCast, rstd, uniqueExecutor.get());
    CHECK_RET(rstdViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // 需要把 uniqueExecutor持有executor转移给executor
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRmsNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRmsNorm);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
