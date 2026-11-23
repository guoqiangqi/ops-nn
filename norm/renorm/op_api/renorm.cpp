/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file renorm.cpp
 * \brief
 */
#include "norm/common/op_api/renorm.h"
#include "aclnn_kernels/cast.h"
#include "level0/abs.h"
#include "level0/equal.h"
#include "level0/greater.h"
#include "level0/mul.h"
#include "level0/realdiv.h"
#include "level0/reduce_min.h"
#include "level0/select.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/format_utils.h"
#include "opdev/op_executor.h"
#include "op_api/op_api_def_nn.h"

using namespace op;
namespace l0op {

OP_TYPE_REGISTER(Renorm);

// AiCore支持的Renorm类型
static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// 对Renorm的输入输出进行infershape
static bool RenormInferShape(const op::Shape& selfShape, op::Shape& outShape, const int64_t dim, const int inferType)
{
    size_t real_dim_num = selfShape.GetDimNum();
    if (dim < 0 || static_cast<size_t>(dim) >= real_dim_num) {
        return false;
    }
    const bool isRegbase = Ops::NN::AclnnUtil::IsRegbase();
    if (!isRegbase || inferType == 2) {
        outShape.SetDimNum(real_dim_num);
        for (size_t i = 0; i < real_dim_num; ++i) {
            outShape.SetDim(i, 1);
        }
        // 仅dim指定的维度大小与self的保持一致，其余维度的大小为1。
        outShape.SetDim(dim, selfShape.GetDim(dim));

    } else {
        outShape = selfShape;
    }
    return true;
}

// 判断走AiCore还是AiCPU
static bool IsAiCoreSupport(const aclTensor* self)
{
    if (!CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST)) {
        return false;
    }
    return true;
}

// AiCore的执行逻辑
static aclTensor* RenormAiCore(const aclTensor* self, const float normType, const int64_t dim, const float maxNorm,
                               aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(RenormAiCore, self, normType, dim, maxNorm, out);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Renorm, OP_INPUT(self), OP_OUTPUT(out), OP_ATTR(normType, dim, maxNorm));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "RenormAiCore ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }
    return out;
}

// Renorm的实现
const aclTensor* Renorm(const aclTensor* self, const float normType, const int64_t dim, const float maxNorm,
                        const int inferType, aclOpExecutor* executor)
{
    // 目前Renorm无AiCPU,仅支持AiCore
    if (!IsAiCoreSupport(self)) {
        return nullptr;
    }
    op::Shape outShape;
    if (!RenormInferShape(self->GetViewShape(), outShape, dim, inferType)) {
        OP_LOGE(ACL_ERROR_INVALID_PARAM, "infer shape failed. input shorage shape: [%s], view shape: [%s]",
                op::ToString(self->GetStorageShape()).GetString(), op::ToString(self->GetViewShape()).GetString());
        return nullptr;
    }
    auto out = executor->AllocTensor(outShape, self->GetDataType(), op::Format::FORMAT_ND);
    if (!RenormAiCore(self, normType, dim, maxNorm, out, executor)) {
        return nullptr;
    }
    return out;
}

const aclTensor* RenormRowsNegativeInfinity(const aclTensor* rows, float maxNorm, aclOpExecutor* executor)
{
    // Keep the scale and multiplication in FP32 so low-precision rows are rounded only once.
    auto rowsFp32 = l0op::Cast(rows, DataType::DT_FLOAT, executor);
    CHECK_RET(rowsFp32 != nullptr, nullptr);
    auto absRows = l0op::Abs(rowsFp32, executor);
    CHECK_RET(absRows != nullptr, nullptr);

    // Keep the column axis as a singleton so each row's scale broadcasts over that row.
    const int64_t columnAxis = 1;
    auto axes = executor->AllocIntArray(&columnAxis, 1);
    CHECK_RET(axes != nullptr, nullptr);
    auto rowNorm = l0op::ReduceMin(absRows, axes, true, executor);
    CHECK_RET(rowNorm != nullptr, nullptr);

    constexpr float zeroNormFallback = 1e-7f;
    auto limit = executor->ConvertToTensor(executor->AllocScalar(maxNorm), DataType::DT_FLOAT);
    auto zero = executor->ConvertToTensor(executor->AllocScalar(0.0f), DataType::DT_FLOAT);
    auto fallback = executor->ConvertToTensor(executor->AllocScalar(zeroNormFallback), DataType::DT_FLOAT);
    auto one = executor->ConvertToTensor(executor->AllocScalar(1.0f), DataType::DT_FLOAT);
    CHECK_RET(limit != nullptr && zero != nullptr && fallback != nullptr && one != nullptr, nullptr);

    // Guard zero divisors without biasing the scale of small, nonzero norms.
    auto isZero = l0op::Equal(rowNorm, zero, executor);
    CHECK_RET(isZero != nullptr, nullptr);
    auto denominator = l0op::SelectV2(isZero, fallback, rowNorm, executor);
    CHECK_RET(denominator != nullptr, nullptr);
    auto candidateScale = l0op::RealDiv(limit, denominator, executor);
    CHECK_RET(candidateScale != nullptr, nullptr);
    auto exceedsLimit = l0op::Greater(rowNorm, limit, executor);
    CHECK_RET(exceedsLimit != nullptr, nullptr);
    auto scale = l0op::SelectV2(exceedsLimit, candidateScale, one, executor);
    CHECK_RET(scale != nullptr, nullptr);
    auto scaledRows = l0op::Mul(rowsFp32, scale, executor);
    CHECK_RET(scaledRows != nullptr, nullptr);
    return l0op::Cast(scaledRows, rows->GetDataType(), executor);
}
} // namespace l0op
