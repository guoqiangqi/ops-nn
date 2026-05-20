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
 * \file aclnn_fake_quant_with_min_max_args.cpp
 * \brief
 */

#include "aclnn_fake_quant_with_min_max_args.h"
#include "fake_quant_with_min_max_args.h"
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

#ifdef __cplusplus
extern "C" {
#endif

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};

// num_bits 取值范围
static constexpr int64_t NUM_BITS_MIN = 2;
static constexpr int64_t NUM_BITS_MAX = 16;

static bool CheckNotNull(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckSocVersion()
{
    NpuArch npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch != NpuArch::DAV_3510) {
        OP_LOGE(
            ACLNN_ERR_RUNTIME_ERROR,
            "aclnnFakeQuantWithMinMaxArgs only support Ascend950(DAV_3510), current soc is %s.",
            op::ToString(GetCurrentPlatformInfo().GetSocVersion()).GetString());
        return false;
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(out, x->GetDataType(), return false);
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_SHAPE_NOT_EQUAL(x, out, return false);
    return true;
}

static bool CheckAttr(float min, float max, int64_t numBits)
{
    if (min >= max) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "`min`(%f) should be less than `max`(%f).", min, max);
        return false;
    }
    if (numBits < NUM_BITS_MIN || numBits > NUM_BITS_MAX) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "`numBits`(%ld) should be in range [%ld, %ld].", numBits, NUM_BITS_MIN,
            NUM_BITS_MAX);
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* x, float min, float max, int64_t numBits, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(x, out), ACLNN_ERR_INNER_NULLPTR);

    // 2. 检查芯片型号是否支持
    CHECK_RET(CheckSocVersion(), ACLNN_ERR_RUNTIME_ERROR);

    // 3. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(x, out), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查输入输出shape
    CHECK_RET(CheckShape(x, out), ACLNN_ERR_PARAM_INVALID);

    // 5. 校验属性值是否合法
    CHECK_RET(CheckAttr(min, max, numBits), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize(
    const aclTensor* x, const float* min, const float* max, const int64_t* numBits, const bool* narrowRange,
    aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    // 将 nullable 指针展开为本地值，nullptr 表示使用缺省值
    float minVal = (min == nullptr) ? -6.0f : *min;
    float maxVal = (max == nullptr) ? 6.0f : *max;
    int64_t numBitsVal = (numBits == nullptr) ? static_cast<int64_t>(8) : *numBits;
    bool narrowRangeVal = (narrowRange == nullptr) ? false : *narrowRange;

    L2_DFX_PHASE_1(
        aclnnFakeQuantWithMinMaxArgs, DFX_IN(x, minVal, maxVal, numBitsVal, narrowRangeVal), DFX_OUT(out));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(x, minVal, maxVal, numBitsVal, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空tensor处理
    if (x->IsEmpty() || out->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入x转换成连续的tensor
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用L0算子FakeQuantWithMinMaxArgs进行计算
    auto fakeQuantOut = l0op::FakeQuantWithMinMaxArgs(
        xContiguous, minVal, maxVal, numBitsVal, narrowRangeVal, uniqueExecutor.get());
    CHECK_RET(fakeQuantOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出out上
    auto viewCopyResult = l0op::ViewCopy(fakeQuantOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFakeQuantWithMinMaxArgs(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFakeQuantWithMinMaxArgs);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
