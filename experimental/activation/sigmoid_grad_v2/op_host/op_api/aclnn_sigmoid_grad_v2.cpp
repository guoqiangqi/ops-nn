/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file aclnn_sigmoid_grad_v2.cpp
 */

#include "aclnn_sigmoid_grad_v2.h"

#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/op_api_def.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "sigmoid_grad_v2.h"

using namespace op;

namespace {
const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};

bool CheckPlatformValid()
{
    const auto currentArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (currentArch != NpuArch::DAV_2201) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Current npuArch [%u] is not supported.",
                static_cast<uint32_t>(currentArch));
        return false;
    }
    return true;
}

bool CheckNotNull(const aclTensor* y, const aclTensor* dy, const aclTensor* dx)
{
    OP_CHECK_NULL(y, return false);
    OP_CHECK_NULL(dy, return false);
    OP_CHECK_NULL(dx, return false);
    return true;
}

bool CheckDtypeValid(const aclTensor* y, const aclTensor* dy, const aclTensor* dx)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(y, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(dy, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(dx, DTYPE_SUPPORT_LIST, return false);
    if (y->GetDataType() != dy->GetDataType() || y->GetDataType() != dx->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y, dy and dx must have the same dtype.");
        return false;
    }
    return true;
}

bool CheckShapeValid(const aclTensor* y, const aclTensor* dy, const aclTensor* dx)
{
    OP_CHECK_MAX_DIM(y, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(dy, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(dx, MAX_SUPPORT_DIMS_NUMS, return false);
    if (y->GetViewShape() != dy->GetViewShape() || y->GetViewShape() != dx->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y, dy and dx must have the same shape.");
        return false;
    }
    return true;
}

aclnnStatus CheckParams(const aclTensor* y, const aclTensor* dy, const aclTensor* dx)
{
    CHECK_RET(CheckNotNull(y, dy, dx), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckPlatformValid(), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(y, dy, dx), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeValid(y, dy, dx), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
}  // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnSigmoidGradV2GetWorkspaceSize(const aclTensor* y, const aclTensor* dy, aclTensor* dx,
                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnSigmoidGradV2, DFX_IN(y, dy), DFX_OUT(dx));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    const auto ret = CheckParams(y, dy, dx);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (y->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const auto yContiguous = l0op::Contiguous(y, uniqueExecutor.get());
    CHECK_RET(yContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const auto dyContiguous = l0op::Contiguous(dy, uniqueExecutor.get());
    CHECK_RET(dyContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const auto sigmoidGradOut = l0op::SigmoidGradV2(yContiguous, dyContiguous, uniqueExecutor.get());
    CHECK_RET(sigmoidGradOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const auto viewCopyResult = l0op::ViewCopy(sigmoidGradOut, dx, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSigmoidGradV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                               const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSigmoidGradV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
