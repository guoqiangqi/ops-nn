/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/
#include "aclnn_convrot_quant.h"
#include "convrot_quant.h"

#include <new>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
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
#include "aclnn_kernels/contiguous.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif
namespace {
static constexpr int64_t INT4_NUMS_IN_INT8_SPACE = 2;
static constexpr int64_t DIM_MAX = 9;
static constexpr int64_t DIM_MIN = 2;

// K值支持列表: 16, 64, 256, 1024, 4096
static const std::vector<int64_t> SUPPORTED_K_VALUES = {16, 64, 256, 1024, 4096};

static const std::initializer_list<op::DataType> INPUT_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> OUTPUT_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT4, op::DataType::DT_INT8};

struct ConvRotQuantParams {
    const aclTensor* x = nullptr;
    const aclTensor* rot = nullptr;
    int64_t dstType;
    const aclTensor* y = nullptr;
    const aclTensor* scale = nullptr;
};

static aclnnStatus CheckNotNull(const ConvRotQuantParams& params)
{
    CHECK_COND(params.x != nullptr, ACLNN_ERR_PARAM_NULLPTR, "x must not be nullptr.");
    CHECK_COND(params.rot != nullptr, ACLNN_ERR_PARAM_NULLPTR, "rot must not be nullptr.");
    CHECK_COND(params.y != nullptr, ACLNN_ERR_PARAM_NULLPTR, "y must not be nullptr.");
    CHECK_COND(params.scale != nullptr, ACLNN_ERR_PARAM_NULLPTR, "scale must not be nullptr.");
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtype(const ConvRotQuantParams& params)
{
    OP_LOGD("Ly debug CheckDtype");
    // 检查输入x的数据类型
    OP_CHECK_DTYPE_NOT_SUPPORT(params.x, INPUT_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_LOGD("Ly debug CheckDtype1");

    // 检查输入rot的数据类型
    OP_CHECK_DTYPE_NOT_SUPPORT(params.rot, INPUT_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_LOGD("Ly debug CheckDtype2");

    // 检查x和rot数据类型一致
    CHECK_COND(
        params.x->GetDataType() == params.rot->GetDataType(),
        ACLNN_ERR_PARAM_INVALID, "The dtypes of x and rot are not equal.");
    OP_LOGD("Ly debug CheckDtype3");

    // 检查输出y的数据类型
    // OP_CHECK_DTYPE_NOT_SUPPORT(params.y, OUTPUT_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_LOGD("Ly debug CheckDtype4");

    // 检查输出scale的数据类型
    auto scaleShape = params.scale->GetViewShape();
    int32_t scaleshapen = scaleShape.GetDimNum();
    OP_LOGD("Ly debug scale shape:%d", scaleshapen);
    OP_CHECK_DTYPE_NOT_MATCH(params.scale, op::DataType::DT_FLOAT, return ACLNN_ERR_PARAM_INVALID);

    OP_LOGD("Ly debug CheckDtype5");

    // 检查dstType与y的数据类型一致
    OP_LOGD("Ly debug CheckDtype5.5%d", params.y);
    auto yDtype = params.y->GetDataType();
    OP_LOGD("Ly debug CheckDtype6");
    if (static_cast<int64_t>(yDtype) != params.dstType) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "dstType (%ld) does not match y dtype (%d).",
            params.dstType, static_cast<int>(yDtype));
        OP_LOGD("Ly debug CheckDtype6");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const ConvRotQuantParams& params)
{
    auto xShape = params.x->GetViewShape();
    auto rotShape = params.rot->GetViewShape();
    auto yShape = params.y->GetViewShape();
    auto scaleShape = params.scale->GetViewShape();

    // 检查x维度为2
    auto xDimNum = xShape.GetDimNum();
    CHECK_COND(xDimNum == DIM_MIN, ACLNN_ERR_PARAM_INVALID,
        "The dimNum[%lu] of x should be 2.", xDimNum);

    // 检查rot维度为2
    auto rotDimNum = rotShape.GetDimNum();
    CHECK_COND(rotDimNum == DIM_MIN, ACLNN_ERR_PARAM_INVALID,
        "The dimNum[%lu] of rot should be 2.", rotDimNum);

    // 获取维度值
    int64_t xM = xShape.GetDim(0);  // M
    int64_t xK = xShape.GetDim(1);  // K
    int64_t rotK = rotShape.GetDim(0);  // K
    int64_t rotN = rotShape.GetDim(1);  // N

    // // 检查K值是否相等
    // CHECK_COND(xK == rotK, ACLNN_ERR_PARAM_INVALID,
    //     "The K dimension of x (%ld) and rot (%ld) should be equal.", xK, rotK);

    // // 检查K和N是否相等
    // CHECK_COND(rotK == rotN, ACLNN_ERR_PARAM_INVALID,
    //     "The K (%ld) and N (%ld) dimensions of rot should be equal.", rotK, rotN);

    // 检查K值是否在支持列表中
    bool kSupported = false;
    for (auto supportedK : SUPPORTED_K_VALUES) {
        if (rotK == supportedK) {
            kSupported = true;
            break;
        }
    }
    CHECK_COND(kSupported, ACLNN_ERR_PARAM_INVALID,
        "The K dimension (%ld) is not supported. Supported values are: 16, 64, 256, 1024, 4096.", xK);

    // 检查y的shape为[M, N]
    CHECK_COND(yShape.GetDimNum() == DIM_MIN, ACLNN_ERR_PARAM_INVALID,
        "The dimNum of y should be 2.");
    CHECK_COND(yShape.GetDim(0) == xM, ACLNN_ERR_PARAM_INVALID,
        "The first dim of y (%ld) should equal M (%ld).", yShape.GetDim(0), xM);
    // CHECK_COND(yShape.GetDim(1) == rotN, ACLNN_ERR_PARAM_INVALID,
    //     "The second dim of y (%ld) should equal N (%ld).", yShape.GetDim(1), rotN);

    // 检查scale的shape为[M]
    CHECK_COND(scaleShape.GetDimNum() == 1, ACLNN_ERR_PARAM_INVALID,
        "The dimNum of scale should be 1.");
    CHECK_COND(scaleShape.GetDim(0) == xM, ACLNN_ERR_PARAM_INVALID,
        "The first dim of scale (%ld) should equal M (%ld).", scaleShape.GetDim(0), xM);

    return ACLNN_SUCCESS;
}

inline static aclnnStatus CheckParams(ConvRotQuantParams& params)
{
    CHECK_COND(
        CheckNotNull(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_NULLPTR,
        "One of the required inputs is nullptr.");
    OP_LOGD("Ly debug Test11.");
    CHECK_COND(CheckDtype(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID, "invalid dtype.");
    OP_LOGD("Ly debug Test12.");
    CHECK_RET(CheckShape(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
}; // namespace

aclnnStatus aclnnConvRotQuantGetWorkspaceSize(
    const aclTensor* x, const aclTensor* rot,
    const aclTensor* yOut, const aclTensor* scaleOut,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    int64_t dstType = 2;
    OP_LOGD("Ly debug", "aclnnConvRotQuantGetWorkspaceSize");
    // L2_DFX_PHASE_1(aclnnConvRotQuant, DFX_IN(x, rot, dstType), DFX_OUT(yOut, scaleOut));
    OP_LOGD("Ly debug Test1.");

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    OP_LOGD("Ly debug Test2.");

    // 参数校验
    OP_LOGD("Ly debug, dstType:%d", dstType);

    OP_LOGD("Ly debug, yOut:%d", yOut);
    ConvRotQuantParams params{x, rot, dstType, yOut, scaleOut};
    auto outyShape = yOut->GetViewShape();
    int32_t outy_shapen = outyShape.GetDimNum();
    OP_LOGD("Ly debug scale shape11:%d", outy_shapen);
    auto scaleShape = scaleOut->GetViewShape();
    int32_t scaleshapen = scaleShape.GetDimNum();
    OP_LOGD("Ly debug scale shape11:%d", scaleshapen);
    aclnnStatus ret = CheckParams(params);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    OP_LOGD("Ly debug Test3.");

    // 空Tensor处理
    if (x->IsEmpty() || rot->IsEmpty() || yOut->IsEmpty() || scaleOut->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    OP_LOGD("Ly debug Test4.");

    // 输入contiguous处理
    const aclTensor* xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* rotContiguous = l0op::Contiguous(rot, uniqueExecutor.get());
    CHECK_RET(rotContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 根据dstType确定输出数据类型
    op::DataType yDtype = static_cast<op::DataType>(dstType);
    OP_LOGD("Ly debug Test5.");

    // 调用L0算子
    auto result = l0op::ConvRotQuant(xContiguous, rotContiguous, uniqueExecutor.get());
    auto y = std::get<0>(result);
    auto scale = std::get<1>(result);
    CHECK_RET(y != nullptr && scale != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 如果出参是非连续Tensor，需要把计算完的连续Tensor转非连续
    // auto viewCopyYResult = l0op::ViewCopy(y, yOut, uniqueExecutor.get());
    // CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // OP_LOGD("Ly debug Test6.");

    // auto viewCopyScaleResult = l0op::ViewCopy(scale, scaleOut, uniqueExecutor.get());
    // CHECK_RET(viewCopyScaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    OP_LOGD("Ly debug Test7.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnConvRotQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnConvRotQuant);
    auto ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "This is an error in ConvRotQuant launch aicore");
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif