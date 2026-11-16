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

#include <initializer_list>
#include <string>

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

namespace RmsNormDynamicMxQuantACLNN {
// 空Tensor早返回场景的参数校验。dtype/shape/attr是静态约束，与tensor是否为空无关，
// 空Tensor不豁免校验：非法参数需返回错误码，不能因输入为空就静默返回成功。
// 规则与tiling层CheckDtype/CheckShape保持一致，仅校验不放松、不收紧。
constexpr const char* ACLNN_OP_NAME = "aclnnRmsNormDynamicMxQuant";
constexpr int64_t DST_TYPE_FLOAT8_E5M2 = 35;
constexpr int64_t DST_TYPE_FLOAT8_E4M3FN = 36;
constexpr int64_t DST_TYPE_FLOAT4_E2M1 = 40;
constexpr int64_t DST_TYPE_FLOAT4_E1M2 = 41;
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t ALIGN_TWO = 2;
constexpr int64_t RSTD_LAST_DIM = 1;
constexpr int64_t MXSCALE_LAST_DIM = 2;
constexpr size_t MIN_X_DIM_NUM = 1;
constexpr size_t MAX_X_DIM_NUM = 7;

static const std::initializer_list<op::DataType> X_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                         op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> Y_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT4_E2M1, op::DataType::DT_FLOAT4_E1M2, op::DataType::DT_FLOAT8_E4M3FN,
    op::DataType::DT_FLOAT8_E5M2};

static int64_t CeilDivInt(int64_t dividend, int64_t divisor)
{
    // 除法+余数实现，避免 (dividend + divisor - 1) 在 dividend 接近 int64 上限时先溢出
    if (dividend <= 0) {
        return 0;
    }
    int64_t quotient = dividend / divisor;
    return (dividend % divisor != 0) ? quotient + 1 : quotient;
}

static bool IsFp4Dtype(const aclTensor* yOut)
{
    auto dtype = yOut->GetDataType();
    return dtype == op::DataType::DT_FLOAT4_E2M1 || dtype == op::DataType::DT_FLOAT4_E1M2;
}

// dstType与yOut实际dtype的映射，和tiling层CheckDtype中的对应关系一致
static int64_t DstTypeOfYDtype(const aclTensor* yOut)
{
    switch (yOut->GetDataType()) {
        case op::DataType::DT_FLOAT4_E2M1:
            return DST_TYPE_FLOAT4_E2M1;
        case op::DataType::DT_FLOAT4_E1M2:
            return DST_TYPE_FLOAT4_E1M2;
        case op::DataType::DT_FLOAT8_E4M3FN:
            return DST_TYPE_FLOAT8_E4M3FN;
        case op::DataType::DT_FLOAT8_E5M2:
            return DST_TYPE_FLOAT8_E5M2;
        default:
            return -1;
    }
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* gamma, const aclTensor* beta, const aclTensor* yOut,
                            const aclTensor* mxscaleOut, bool outputRstd, const aclTensor* rstdOut)
{
    OP_CHECK_IF(!CheckType(x->GetDataType(), X_DTYPE_SUPPORT_LIST),
                OP_LOGE_FOR_INVALID_DTYPE(ACLNN_OP_NAME, "x", op::ToString(x->GetDataType()).GetString(),
                                          "float16 or bfloat16"),
                return false);
    // gamma dtype默认与x一致，不一致时须显式为FLOAT
    if (gamma->GetDataType() != x->GetDataType() && gamma->GetDataType() != op::DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(ACLNN_OP_NAME, "gamma", op::ToString(gamma->GetDataType()).GetString(),
                                              "dtype of gamma should be the same as x or float.");
        return false;
    }
    if (beta != nullptr && beta->GetDataType() != gamma->GetDataType()) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(ACLNN_OP_NAME, "beta", op::ToString(beta->GetDataType()).GetString(),
                                              "dtype of beta should be the same as gamma.");
        return false;
    }
    OP_CHECK_IF(!CheckType(yOut->GetDataType(), Y_DTYPE_SUPPORT_LIST),
                OP_LOGE_FOR_INVALID_DTYPE(ACLNN_OP_NAME, "yOut", op::ToString(yOut->GetDataType()).GetString(),
                                          "float4_e2m1, float4_e1m2, float8_e4m3fn or float8_e5m2"),
                return false);
    if (mxscaleOut->GetDataType() != op::DataType::DT_FLOAT8_E8M0) {
        OP_LOGE_FOR_INVALID_DTYPE(ACLNN_OP_NAME, "mxscaleOut", op::ToString(mxscaleOut->GetDataType()).GetString(),
                                  "float8_e8m0");
        return false;
    }
    if (outputRstd && rstdOut->GetDataType() != op::DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(ACLNN_OP_NAME, "rstdOut", op::ToString(rstdOut->GetDataType()).GetString(),
                                  "float");
        return false;
    }
    return true;
}

static bool CheckShapeValid(const aclTensor* x, const aclTensor* gamma, const aclTensor* beta, const aclTensor* yOut,
                            const aclTensor* mxscaleOut, bool outputRstd, const aclTensor* rstdOut)
{
    auto xShape = x->GetViewShape();
    size_t xDimNum = xShape.GetDimNum();
    if (xDimNum < MIN_X_DIM_NUM || xDimNum > MAX_X_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ACLNN_OP_NAME, "x", std::to_string(xDimNum),
                                                 "the dim num of x should be in range [1, 7].");
        return false;
    }
    int64_t xLastDim = xShape.GetDim(xDimNum - 1);
    // 负轴长是非法输入（-1为unknown dim标记，仅在shape推导场景出现），aclnn入参须各轴非负
    for (size_t i = 0; i < xDimNum; ++i) {
        if (xShape.GetDim(i) < 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ACLNN_OP_NAME, "x", std::to_string(xShape.GetDim(i)),
                                                  "each dim of x should be non-negative.");
            return false;
        }
    }

    if (gamma->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(ACLNN_OP_NAME, "gamma", std::to_string(gamma->GetViewShape().GetDimNum()).c_str(),
                                     "1");
        return false;
    }
    if (gamma->GetViewShape().GetDim(0) < 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ACLNN_OP_NAME, "gamma", std::to_string(gamma->GetViewShape().GetDim(0)),
                                              "the dim of gamma should be non-negative.");
        return false;
    }
    if (gamma->GetViewShape().GetDim(0) != xLastDim) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ACLNN_OP_NAME, "gamma", std::to_string(gamma->GetViewShape().GetDim(0)),
                                              "the dim of gamma should be the same as x's last dim.");
        return false;
    }
    if (beta != nullptr) {
        if (beta->GetViewShape().GetDimNum() != 1) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(ACLNN_OP_NAME, "beta",
                                         std::to_string(beta->GetViewShape().GetDimNum()).c_str(), "1");
            return false;
        }
        if (beta->GetViewShape().GetDim(0) < 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ACLNN_OP_NAME, "beta", std::to_string(beta->GetViewShape().GetDim(0)),
                                                  "the dim of beta should be non-negative.");
            return false;
        }
        if (beta->GetViewShape().GetDim(0) != xLastDim) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ACLNN_OP_NAME, "beta", std::to_string(beta->GetViewShape().GetDim(0)),
                                                  "the dim of beta should be the same as x's last dim.");
            return false;
        }
    }

    if (yOut->GetViewShape() != xShape) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            ACLNN_OP_NAME, "yOut, x",
            (op::ToString(yOut->GetViewShape()).GetString() + std::string(", ") +
             op::ToString(xShape).GetString()),
            "yOut shape should be the same as x shape.");
        return false;
    }

    // mxscale: rank = x rank + 1；前xDimNum-1维与x一致；倒数第二维=ceil(ceil(xLast/32)/2)；最后一维=2
    auto scaleShape = mxscaleOut->GetViewShape();
    if (scaleShape.GetDimNum() != xDimNum + 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ACLNN_OP_NAME, "mxscaleOut", std::to_string(scaleShape.GetDimNum()),
                                                 "the dim num of mxscaleOut should be one more than x's.");
        return false;
    }
    for (size_t i = 0; i < xDimNum - 1; ++i) {
        if (scaleShape.GetDim(i) != xShape.GetDim(i)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ACLNN_OP_NAME, "mxscaleOut", std::to_string(scaleShape.GetDim(i)),
                                                  "mxscaleOut dim[" + std::to_string(i) + "] mismatches x dim[" +
                                                      std::to_string(i) + "]=" + std::to_string(xShape.GetDim(i)) +
                                                      ".");
            return false;
        }
    }
    if (xLastDim >= 0) {
        // x各轴已确保非负，xLastDim >= 0 恒成立；保留判断与 unknown dim(-1) 防御语义
        int64_t expectScaleDim = CeilDivInt(CeilDivInt(xLastDim, MX_BLOCK_SIZE), ALIGN_TWO);
        if (scaleShape.GetDim(xDimNum - 1) != expectScaleDim || scaleShape.GetDim(xDimNum) != MXSCALE_LAST_DIM) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                ACLNN_OP_NAME, "mxscaleOut",
                std::string("(") + std::to_string(scaleShape.GetDim(xDimNum - 1)) + ", " +
                    std::to_string(scaleShape.GetDim(xDimNum)) + ")",
                "the last two dims of mxscaleOut should be (ceil(ceil(xLastDim / 32) / 2), 2).");
            return false;
        }
    }

    if (outputRstd) {
        auto rstdShape = rstdOut->GetViewShape();
        if (rstdShape.GetDimNum() != xDimNum) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ACLNN_OP_NAME, "rstdOut", std::to_string(rstdShape.GetDimNum()),
                                                     "the dim num of rstdOut should be the same as x's.");
            return false;
        }
        for (size_t i = 0; i < xDimNum - 1; ++i) {
            if (rstdShape.GetDim(i) != xShape.GetDim(i)) {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ACLNN_OP_NAME, "rstdOut", std::to_string(rstdShape.GetDim(i)),
                                                      "rstdOut dim[" + std::to_string(i) + "] mismatches x dim[" +
                                                          std::to_string(i) + "]=" + std::to_string(xShape.GetDim(i)) +
                                                          ".");
                return false;
            }
        }
        if (rstdShape.GetDim(xDimNum - 1) != RSTD_LAST_DIM) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ACLNN_OP_NAME, "rstdOut",
                                                  std::to_string(rstdShape.GetDim(xDimNum - 1)),
                                                  "the last dim of rstdOut should be 1.");
            return false;
        }
    }

    // yOut为fp4时x尾轴须为偶数（x各轴已确保非负）
    if (IsFp4Dtype(yOut) && xLastDim % 2 != 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ACLNN_OP_NAME, "x", std::to_string(xLastDim),
                                              "the last dim of x should be even when y dtype is fp4.");
        return false;
    }
    return true;
}

static bool CheckAttrValid(const aclTensor* yOut, int64_t scaleAlg, const char* roundMode, int64_t dstType)
{
    int64_t expectDstType = DstTypeOfYDtype(yOut);
    if (dstType != expectDstType) {
        OP_LOGE_FOR_INVALID_VALUE(ACLNN_OP_NAME, "dst_type", std::to_string(dstType).c_str(),
                                  std::to_string(expectDstType).c_str());
        return false;
    }
    if (scaleAlg != 0 && scaleAlg != 1) {
        OP_LOGE_FOR_INVALID_VALUE(ACLNN_OP_NAME, "scale_alg", std::to_string(scaleAlg).c_str(), "0 or 1");
        return false;
    }
    std::string roundModeStr(roundMode);
    if (roundModeStr != "rint" && roundModeStr != "round" && roundModeStr != "floor") {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ACLNN_OP_NAME, "round_mode", roundMode,
                                              "round_mode should be rint, round or floor.");
        return false;
    }
    if (IsFp4Dtype(yOut)) {
        // 暂不支持fp4的cublas方案，scale_alg只能为0
        if (scaleAlg != 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ACLNN_OP_NAME, "scale_alg", std::to_string(scaleAlg).c_str(),
                                                  "scale_alg should be 0 when y dtype is fp4.");
            return false;
        }
    } else {
        // y为fp8时仅支持rint
        if (roundModeStr != "rint") {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ACLNN_OP_NAME, "round_mode", roundMode,
                                                  "round_mode should be rint when y dtype is fp8.");
            return false;
        }
    }
    return true;
}
} // namespace RmsNormDynamicMxQuantACLNN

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

    // 空Tensor早返回：按输出有效性判定是否全输出为空，非尾轴空维与outputRstd=false的尾轴空维均触发；
    // 仅尾轴为0且outputRstd=true时（y/mxscale为空但rstd=(M,1)非空）不早返回，
    // 继续走kernel空模板（REDUCE_EMPTY）填充rstd为NaN。
    // 非regbase产品：判定条件与既有实现保持一致（仅非尾轴空维触发早返回，尾轴为0继续走计算链），
    // 参数校验仅对regbase产品生效。
    auto xShape = x->GetViewShape();
    auto xDimNum = xShape.GetDimNum();
    bool anyDimZero = false;
    bool nonLastDimZero = false;
    for (size_t i = 0; i < xDimNum; ++i) {
        if (xShape.GetDim(i) == 0) {
            anyDimZero = true;
            if (i < xDimNum - 1) {
                nonLastDimZero = true;
            }
        }
    }
    const bool isRegbase = Ops::NN::AclnnUtil::IsRegbase();
    // 空进空出：全输出为空。regbase下outputRstd=true时尾轴为0不算（rstd非空，走kernel空模板）；
    // 非regbase下仅按基线条件（非尾轴空维）判定，尾轴为0不触发早返回
    bool emptyInEmptyOut = isRegbase ? (anyDimZero && (nonLastDimZero || !outputRstd)) : nonLastDimZero;
    if (emptyInEmptyOut) {
        if (isRegbase) {
            // 空进空出直接返回前仍需校验参数：dtype/shape/attr是与tensor是否为空无关的静态约束，
            // 非法参数需报参数错误，不能因输入为空就静默返回成功。
            CHECK_RET(
                RmsNormDynamicMxQuantACLNN::CheckDtypeValid(x, gamma, beta, yOut, mxscaleOut, outputRstd, rstdOut),
                ACLNN_ERR_PARAM_INVALID);
            CHECK_RET(
                RmsNormDynamicMxQuantACLNN::CheckShapeValid(x, gamma, beta, yOut, mxscaleOut, outputRstd, rstdOut),
                ACLNN_ERR_PARAM_INVALID);
            CHECK_RET(RmsNormDynamicMxQuantACLNN::CheckAttrValid(yOut, scaleAlg, roundMode, dstType),
                      ACLNN_ERR_PARAM_INVALID);
        }
        // 非regbase：与基线一致，空输入直接成功（无参数校验，保持原有行为）
        OP_LOGW("Got empty tensor in aclnnRmsNormDynamicMxQuant!");
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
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
