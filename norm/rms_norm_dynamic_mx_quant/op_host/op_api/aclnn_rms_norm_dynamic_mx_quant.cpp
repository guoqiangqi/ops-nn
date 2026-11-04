/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn/aclnn_base.h"

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/format_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/aclnn_util.h"
#include "log/log.h"

#include "rms_norm_dynamic_mx_quant.h"
#include "aclnn_rms_norm_dynamic_mx_quant.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr int IDX_2 = 2;
constexpr int64_t MAX_X_RANK = 7;
constexpr int64_t MX_SCALE_PAIR_SIZE = 64;
constexpr int64_t MX_SCALE_PAIR_DIM = 2;
constexpr const char* OP_NAME = "aclnnRmsNormDynamicMxQuant";

static bool CheckEmptyTensorDtype(const aclTensor* tensor, const char* name,
                                  const std::initializer_list<op::DataType>& supported)
{
    if (!op::CheckType(tensor->GetDataType(), supported)) {
        OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, name, op::ToString(tensor->GetDataType()).GetString(),
                                  op::ToString(supported).GetString());
        return false;
    }
    return true;
}

static bool CheckEmptyTensorShape(const aclTensor* tensor, const char* name, const op::Shape& expected)
{
    if (tensor->GetViewShape() != expected) {
        OP_LOGE_FOR_INVALID_SHAPE(OP_NAME, name, op::ToString(tensor->GetViewShape()).GetString(),
                                  op::ToString(expected).GetString());
        return false;
    }
    return true;
}

static bool CheckEmptyAttrs(int64_t scaleAlg, const char* roundMode, int64_t dstType, op::DataType yDtype)
{
    if (dstType != static_cast<int64_t>(yDtype)) {
        OP_LOGE_FOR_INVALID_VALUE(OP_NAME, "dstType", std::to_string(dstType).c_str(),
                                  std::to_string(static_cast<int64_t>(yDtype)).c_str());
        return false;
    }
    const bool isFp4 = yDtype == op::DataType::DT_FLOAT4_E2M1 || yDtype == op::DataType::DT_FLOAT4_E1M2;
    if ((scaleAlg != 0 && scaleAlg != 1) || (isFp4 && scaleAlg != 0)) {
        OP_LOGE_FOR_INVALID_VALUE(OP_NAME, "scaleAlg", std::to_string(scaleAlg).c_str(), isFp4 ? "0" : "0 or 1");
        return false;
    }
    const std::string mode(roundMode);
    if (mode != "rint" && (!isFp4 || (mode != "round" && mode != "floor"))) {
        OP_LOGE_FOR_INVALID_VALUE(OP_NAME, "roundMode", roundMode, isFp4 ? "rint, round or floor" : "rint");
        return false;
    }
    return true;
}

static bool CheckEmptyShapes(const aclTensor* x, const aclTensor* gamma, const aclTensor* beta, const aclTensor* yOut,
                             const aclTensor* mxscaleOut, bool outputRstd, const aclTensor* rstdOut)
{
    const auto& xShape = x->GetViewShape();
    const auto rank = static_cast<int64_t>(xShape.GetDimNum());
    if (rank < 1 || rank > MAX_X_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(OP_NAME, "x", std::to_string(rank).c_str(), "1D to 7D");
        return false;
    }
    for (int64_t i = 0; i < rank; ++i) {
        if (xShape.GetDim(i) < 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(OP_NAME, "x", op::ToString(xShape).GetString(),
                                                  "all dimensions must be nonnegative");
            return false;
        }
    }
    const auto n = xShape.GetDim(rank - 1);
    const auto yDtype = yOut->GetDataType();
    if ((yDtype == op::DataType::DT_FLOAT4_E2M1 || yDtype == op::DataType::DT_FLOAT4_E1M2) && n % 2 != 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE(OP_NAME, "x", std::to_string(n).c_str(), "even last dimension for FP4 output");
        return false;
    }
    CHECK_RET(CheckEmptyTensorShape(gamma, "gamma", op::Shape({n})), false);
    if (beta != nullptr) {
        CHECK_RET(CheckEmptyTensorShape(beta, "beta", op::Shape({n})), false);
    }
    CHECK_RET(CheckEmptyTensorShape(yOut, "yOut", xShape), false);
    auto scaleShape = xShape;
    // ceil(ceil(N / 32) / 2), without overflowing N + 63.
    scaleShape.SetDim(rank - 1, n / MX_SCALE_PAIR_SIZE + (n % MX_SCALE_PAIR_SIZE != 0));
    scaleShape.AppendDim(MX_SCALE_PAIR_DIM);
    CHECK_RET(CheckEmptyTensorShape(mxscaleOut, "mxscaleOut", scaleShape), false);
    if (outputRstd) {
        auto rstdShape = xShape;
        rstdShape.SetDim(rank - 1, 1);
        CHECK_RET(CheckEmptyTensorShape(rstdOut, "rstdOut", rstdShape), false);
    }
    return true;
}

// The batch-empty path skips tiling. Validate its descriptors using the same
// constraints before returning without launching any computation.
static bool CheckEmptyParams(const aclTensor* x, const aclTensor* gamma, const aclTensor* beta, int64_t scaleAlg,
                             const char* roundMode, int64_t dstType, bool outputRstd, const aclTensor* yOut,
                             const aclTensor* mxscaleOut, const aclTensor* rstdOut)
{
    CHECK_RET(CheckEmptyTensorDtype(x, "x", {op::DataType::DT_FLOAT16, op::DataType::DT_BF16}), false);
    CHECK_RET(CheckEmptyTensorDtype(gamma, "gamma", {x->GetDataType(), op::DataType::DT_FLOAT}), false);
    if (beta != nullptr) {
        CHECK_RET(CheckEmptyTensorDtype(beta, "beta", {gamma->GetDataType()}), false);
    }
    CHECK_RET(CheckEmptyTensorDtype(yOut, "yOut",
                                    {op::DataType::DT_FLOAT8_E4M3FN, op::DataType::DT_FLOAT8_E5M2,
                                     op::DataType::DT_FLOAT4_E2M1, op::DataType::DT_FLOAT4_E1M2}),
              false);
    CHECK_RET(CheckEmptyTensorDtype(mxscaleOut, "mxscaleOut", {op::DataType::DT_FLOAT8_E8M0}), false);
    if (outputRstd) {
        CHECK_RET(CheckEmptyTensorDtype(rstdOut, "rstdOut", {op::DataType::DT_FLOAT}), false);
    }
    CHECK_RET(CheckEmptyAttrs(scaleAlg, roundMode, dstType, yOut->GetDataType()), false);
    return CheckEmptyShapes(x, gamma, beta, yOut, mxscaleOut, outputRstd, rstdOut);
}

static bool CheckNotNull(const aclTensor* x, const aclTensor* gamma, aclTensor* yOut, aclTensor* mxscaleOut,
                         const char* roundMode, bool outputRstd, aclTensor* rstdOut)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(gamma, return false);
    // beta 是可选输入，不校验nullptr
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(mxscaleOut, return false);
    CHECK_RET(roundMode != nullptr, false);
    // rstdOut 根据 outputRstd 决定是否校验
    if (outputRstd) {
        OP_CHECK_NULL(rstdOut, return false);
    }
    return true;
}

static aclnnStatus ComputeRmsNormDynamicMxQuant(const aclTensor* x, const aclTensor* gamma, const aclTensor* beta,
                                                double epsilon, int64_t scaleAlg, char* roundMode, int64_t dstType,
                                                bool outputRstd, aclTensor* yOut, aclTensor* mxscaleOut,
                                                aclTensor* rstdOut, aclOpExecutor* executor)
{
    // 创建输出Tensor
    aclTensor* y_output = executor->AllocTensor(yOut->GetViewShape(), yOut->GetDataType(), yOut->GetViewFormat());
    aclTensor* mxscale_output = executor->AllocTensor(mxscaleOut->GetViewShape(), mxscaleOut->GetDataType(),
                                                      mxscaleOut->GetViewFormat());
    aclTensor* rstd_output = (outputRstd) ?
                                 executor->AllocTensor(rstdOut->GetViewShape(), rstdOut->GetDataType(),
                                                       rstdOut->GetViewFormat()) :
                                 executor->AllocTensor(op::Shape({0}), op::DataType::DT_FLOAT, op::Format::FORMAT_ND);

    auto RmsNormDynamicMxQuantOuts = l0op::RmsNormDynamicMxQuant(x, gamma, beta, epsilon, scaleAlg, roundMode, dstType,
                                                                 outputRstd, y_output, mxscale_output, rstd_output,
                                                                 executor);

    auto yComputeOut = std::get<IDX_0>(RmsNormDynamicMxQuantOuts);
    auto mxscaleComputeOut = std::get<IDX_1>(RmsNormDynamicMxQuantOuts);
    auto rstdComputeOut = std::get<IDX_2>(RmsNormDynamicMxQuantOuts);

    // 校验输出不为空
    CHECK_RET(yComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(mxscaleComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将结果拷贝到输出tensor
    auto viewCopyYResult = l0op::ViewCopy(yComputeOut, yOut, executor);
    CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyMxscaleResult = l0op::ViewCopy(mxscaleComputeOut, mxscaleOut, executor);
    CHECK_RET(viewCopyMxscaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (outputRstd) {
        CHECK_RET(rstdComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyRstdResult = l0op::ViewCopy(rstdComputeOut, rstdOut, executor);
        CHECK_RET(viewCopyRstdResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRmsNormDynamicMxQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* gamma,
                                                       const aclTensor* beta, double epsilon, int64_t scaleAlg,
                                                       char* roundMode, int64_t dstType, bool outputRstd,
                                                       aclTensor* yOut, aclTensor* mxscaleOut, aclTensor* rstdOut,
                                                       uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("Enter aclnnRmsNormDynamicMxQuantGetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnRmsNormDynamicMxQuant,
                   DFX_IN(x, gamma, beta, epsilon, scaleAlg, roundMode, dstType, outputRstd),
                   DFX_OUT(yOut, mxscaleOut, rstdOut));

    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 检查必选输入/输出是否为空指针
    CHECK_RET(CheckNotNull(x, gamma, yOut, mxscaleOut, roundMode, outputRstd, rstdOut), ACLNN_ERR_PARAM_NULLPTR);

    // 外层空维无需计算；regbase在提前返回前校验不会进入tiling的参数。
    auto xShape = x->GetViewShape();
    auto gammaDimNum = gamma->GetViewShape().GetDimNum();
    for (int64_t i = 0; i < static_cast<int64_t>(xShape.GetDimNum() - gammaDimNum); ++i) {
        if (xShape.GetDim(i) == 0) {
            if (Ops::NN::AclnnUtil::IsRegbase()) {
                CHECK_RET(CheckEmptyParams(x, gamma, beta, scaleAlg, roundMode, dstType, outputRstd, yOut, mxscaleOut,
                                           rstdOut),
                          ACLNN_ERR_PARAM_INVALID);
            }
            OP_LOGW("Got empty tensor in aclnnRmsNormDynamicMxQuant!");
            *workspaceSize = 0;
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
    }

    // 固定写法，将输入转换成连续的tensor，可选输入不做判空校验
    auto xCont = l0op::Contiguous(x, uniqueExecutor.get());
    auto gammaCont = l0op::Contiguous(gamma, uniqueExecutor.get());

    CHECK_RET(xCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gammaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* betaCont = (beta == nullptr) ? nullptr : l0op::Contiguous(beta, uniqueExecutor.get());

    auto ret = ComputeRmsNormDynamicMxQuant(xCont, gammaCont, betaCont, epsilon, scaleAlg, roundMode, dstType,
                                            outputRstd, yOut, mxscaleOut, rstdOut, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    OP_LOGD("Finish aclnnRmsNormDynamicMxQuantGetWorkspaceSize.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRmsNormDynamicMxQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRmsNormDynamicMxQuant);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
