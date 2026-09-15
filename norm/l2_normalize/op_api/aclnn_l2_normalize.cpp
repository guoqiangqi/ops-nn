/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file aclnn_l2_normalize.cpp
 * @brief ACLNN L2 API 实现 - L2Normalize
 *
 * ACLNN 接口采用两段式设计：
 * 1. aclnnL2NormalizeGetWorkspaceSize - 计算 workspace 大小，创建执行器
 * 2. aclnnL2Normalize - 执行计算
 *
 * 标准流程（CREATE_EXECUTOR → CheckParams → Contiguous → l0op::L2Normalize →
 * ViewCopy → GetWorkspaceSize）：
 *   - 非连续 x：l0op::Contiguous 物化为连续（kernel 恒按连续 ND 布局消费）；
 *   - 非连续 out：先在连续临时 tensor 上计算，再 l0op::ViewCopy 按用户 view
 *     strides 回写。连续 out 直接以用户缓冲为 OP_OUTPUT，零额外拷贝。
 *   - 参数校验（null/dtype/format/rank/shape/axis/out view）与 tiling 侧硬门禁同源。
 */

#include <algorithm>
#include <vector>

#include "aclnn_l2_normalize.h"
#include "l2_normalize.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace {
constexpr size_t MAX_DIM_LEN = 8;

// IR 契约 dtype 域：{DT_FLOAT16, DT_FLOAT}
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT16, DataType::DT_FLOAT};

static bool CheckNotNull(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(out, x->GetDataType(), return false);
    return true;
}

static bool CheckFormatValid(const aclTensor* x, const aclTensor* out)
{
    // 公开接口仅支持 ND 格式。
    OP_CHECK(
        x->GetStorageFormat() == Format::FORMAT_ND,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x format must be ND, but got %d.", static_cast<int>(x->GetStorageFormat())),
        return false);
    OP_CHECK(out->GetStorageFormat() == Format::FORMAT_ND,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out format must be ND, but got %d.",
                     static_cast<int>(out->GetStorageFormat())),
             return false);
    return true;
}

static bool CheckShapeValid(const aclTensor* x, const aclTensor* out)
{
    // rank 0 标量拒绝（契约 1D–8D）
    OP_CHECK_MAX_DIM(x, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(out, MAX_DIM_LEN, return false);
    OP_CHECK(!x->GetViewShape().IsScalar(), OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x rank-0 scalar is rejected."),
             return false);
    // y.shape 必须与 x.shape 一致，避免设备侧越界写入 out。
    OP_CHECK_SHAPE_NOT_EQUAL(out, x, return false);
    return true;
}

static bool CheckAxisValid(const aclTensor* x, const aclIntArray* axisOptional)
{
    if (axisOptional == nullptr) {
        return true;
    }
    const uint64_t axisSize = axisOptional->Size();
    const int64_t rank = static_cast<int64_t>(x->GetViewShape().GetDimNum());
    for (uint64_t i = 0; i < axisSize; ++i) {
        const int64_t axis = (*axisOptional)[i];
        OP_CHECK(axis >= -rank && axis < rank,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "axis[%lu]=%ld must be in [-%ld, %ld).", i, axis, rank, rank),
                 return false);
    }
    return true;
}

static bool CheckOutputViewValid(const aclTensor* out)
{
    if (out->IsEmpty()) {
        return true;
    }
    const op::Shape& shape = out->GetViewShape();
    const op::Strides& strides = out->GetViewStrides();
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        OP_CHECK(!(shape.GetDim(i) > 1 && strides[i] == 0),
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                         "out must not contain a zero-stride dimension whose size is greater than 1."),
                 return false);
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclIntArray* axisOptional, double eps, const aclTensor* out)
{
    CHECK_COND(CheckNotNull(x, out), ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
    CHECK_COND(CheckDtypeValid(x, out), ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed");
    CHECK_COND(CheckFormatValid(x, out), ACLNN_ERR_PARAM_INVALID, "CheckFormatValid failed");
    CHECK_COND(CheckShapeValid(x, out), ACLNN_ERR_PARAM_INVALID, "CheckShapeValid failed");
    CHECK_COND(CheckAxisValid(x, axisOptional), ACLNN_ERR_PARAM_INVALID, "CheckAxisValid failed");
    CHECK_COND(CheckOutputViewValid(out), ACLNN_ERR_PARAM_INVALID, "CheckOutputViewValid failed");
    return ACLNN_SUCCESS;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnL2NormalizeGetWorkspaceSize(const aclTensor* x, const aclIntArray* axisOptional, double eps,
                                             const aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnL2Normalize, DFX_IN(x, axisOptional, eps), DFX_OUT(out));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, axisOptional, eps, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空 tensor：y 同维空 tensor，零计算零 IO（EMPTY_A/EMPTY_R 均早退）
    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // attr 拷贝进 executor 生命周期；axis 为 nullptr 或空数组时按空列表处理。
    // 内部传递归一化后的集合：负轴折算后，指向同一维的重复项按一个归约轴处理。
    std::vector<int64_t> axisData;
    const int64_t rank = static_cast<int64_t>(x->GetViewShape().GetDimNum());
    axisData.reserve(static_cast<size_t>(rank));
    if (axisOptional != nullptr) {
        const uint64_t axisSize = axisOptional->Size();
        for (uint64_t i = 0; i < axisSize; i++) {
            const int64_t axis = (*axisOptional)[i];
            const int64_t normalized = axis < 0 ? axis + rank : axis;
            if (std::find(axisData.begin(), axisData.end(), normalized) == axisData.end()) {
                axisData.push_back(normalized);
            }
        }
    }
    static const int64_t kEmptyAxis[1] = {0};
    const int64_t* axisPtr = axisData.empty() ? kEmptyAxis : axisData.data();
    aclIntArray* axisAttr = uniqueExecutor->AllocIntArray(axisPtr, axisData.size());
    CHECK_RET(axisAttr != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const float epsAttr = static_cast<float>(eps);

    // 非连续 x 物化为连续（连续时恒等返回）
    const aclTensor* xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 非连续 out：先算到连续临时 tensor，再按 view strides 回写；连续 out 直接写用户缓冲
    aclTensor* outForKernel = const_cast<aclTensor*>(out);
    if (!IsContiguous(out)) {
        outForKernel = uniqueExecutor->AllocTensor(out->GetViewShape(), out->GetDataType(), Format::FORMAT_ND);
        CHECK_RET(outForKernel != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    const aclTensor* opResult = l0op::L2Normalize(xContiguous, axisAttr, epsAttr, outForKernel, uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (outForKernel != out) {
        auto viewCopyResult = l0op::ViewCopy(opResult, out, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnL2Normalize(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    L2_DFX_PHASE_2(aclnnL2Normalize);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
