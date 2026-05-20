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
 * \file aclnn_fake_quant_with_min_max_args_gradient.cpp
 * \brief
 */

#include "aclnn_fake_quant_with_min_max_args_gradient.h"
#include "fake_quant_with_min_max_args_gradient.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;
using namespace Ops::NN::AclnnUtil;
#ifdef __cplusplus
extern "C" {
#endif

// 根据API定义，gradients、x、out 仅支持 FLOAT32
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};

// 量化位宽合法范围
static constexpr int64_t NUM_BITS_MIN = 2;
static constexpr int64_t NUM_BITS_MAX = 16;

// 可选属性默认值
static constexpr float DEFAULT_MIN = -6.0f;
static constexpr float DEFAULT_MAX = 6.0f;
static constexpr int64_t DEFAULT_NUM_BITS = 8;
static constexpr bool DEFAULT_NARROW_RANGE = false;

static bool CheckNotNull(const aclTensor* gradients, const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_NULL(gradients, return false);
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckSocVersion()
{
    if (!IsRegbase()) {
        auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
        OP_LOGE(
            ACLNN_ERR_RUNTIME_ERROR,
            "aclnnFakeQuantWithMinMaxArgsGradient only supports Ascend 950 (DAV_3510). Current npuArch %u is not supported.",
            static_cast<uint32_t>(curArch));
        return false;
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* gradients, const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(gradients, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckShape(const aclTensor* gradients, const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_SHAPE_NOT_EQUAL(gradients, x, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(out, x, return false);
    return true;
}

static bool CheckAttrValue(float min, float max, int64_t numBits)
{
    if (!(min < max)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "`min` (%f) should be less than `max` (%f).", min, max);
        return false;
    }
    if (numBits < NUM_BITS_MIN || numBits > NUM_BITS_MAX) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "`numBits` (%ld) should be within [%ld, %ld].", numBits, NUM_BITS_MIN,
            NUM_BITS_MAX);
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* gradients, const aclTensor* x, float min, float max, int64_t numBits, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(gradients, x, out), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查芯片版本，仅支持 Ascend 950 (DAV_3510)
    CHECK_RET(CheckSocVersion(), ACLNN_ERR_RUNTIME_ERROR);

    // 3. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(gradients, x, out), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查输入shape：gradients、x、out 三者shape必须一致
    CHECK_RET(CheckShape(gradients, x, out), ACLNN_ERR_PARAM_INVALID);

    // 5. 校验属性 min/max/numBits
    CHECK_RET(CheckAttrValue(min, max, numBits), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize(
    const aclTensor* gradients, const aclTensor* x, const float* min, const float* max, const int64_t* numBits,
    const bool* narrowRange, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    // 将 nullable 指针展开为具体值（nullptr → 默认值）
    float minVal = (min != nullptr) ? *min : DEFAULT_MIN;
    float maxVal = (max != nullptr) ? *max : DEFAULT_MAX;
    int64_t numBitsVal = (numBits != nullptr) ? *numBits : DEFAULT_NUM_BITS;
    bool narrowRangeVal = (narrowRange != nullptr) ? *narrowRange : DEFAULT_NARROW_RANGE;

    L2_DFX_PHASE_1(
        aclnnFakeQuantWithMinMaxArgsGradient,
        DFX_IN(gradients, x, minVal, maxVal, numBitsVal, narrowRangeVal), DFX_OUT(out));

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查
    auto ret = CheckParams(gradients, x, minVal, maxVal, numBitsVal, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空 tensor 短路
    if (gradients->IsEmpty() || x->IsEmpty() || out->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 连续化输入
    auto gradientsContiguous = l0op::Contiguous(gradients, uniqueExecutor.get());
    CHECK_RET(gradientsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用 L0 算子
    auto fakeQuantOut = l0op::FakeQuantWithMinMaxArgsGradient(
        gradientsContiguous, xContiguous, minVal, maxVal, numBitsVal, narrowRangeVal, uniqueExecutor.get());
    CHECK_RET(fakeQuantOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将结果 ViewCopy 到用户传入的 out
    auto viewCopyResult = l0op::ViewCopy(fakeQuantOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFakeQuantWithMinMaxArgsGradient(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFakeQuantWithMinMaxArgsGradient);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
