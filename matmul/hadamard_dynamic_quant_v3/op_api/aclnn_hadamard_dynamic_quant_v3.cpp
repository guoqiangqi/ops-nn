/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_hadamard_dynamic_quant_v3.h"
#include "hadamard_dynamic_quant_v3.h"
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "matmul/common/op_host/log_format_util.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "log/log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/contiguous.h"

using namespace op;
using namespace Ops::NN;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
static const char* const kOpName = "aclnnHadamardDynamicQuantV3GetWorkspaceSize";
static constexpr uint32_t MAX_X_DIM_NUM = 7;
static constexpr uint32_t MIN_SIGN_H_DIM_NUM = 2;
static constexpr uint32_t MAX_SIGN_H_DIM_NUM = 3;
static constexpr uint32_t NZ_SIGN_H_DIM_NUM = 5;
static constexpr int64_t NZ_INNER_DIM = 16;
static constexpr int64_t MX_SCALE_CEIL_NUM = 64;
static constexpr int64_t BLOCK_SIZE_32 = 32;
static constexpr int64_t BLOCK_SIZE_64 = 64;
static constexpr int64_t BLOCK_SIZE_128 = 128;

static const std::initializer_list<op::DataType> IN_DTYPE_SUPPORT_LIST = {op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> OUT_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT4_E2M1,
                                                                           op::DataType::DT_FLOAT8_E4M3FN};

static bool CheckNotNull(const aclTensor* x, const aclTensor* signH, const aclTensor* yOut, const aclTensor* scaleOut,
                         const uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK(x != nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "x", "nullptr",
                                                   FormatString("The value of %s cannot be %s", "x", "null").c_str()),
             return false);
    OP_CHECK(signH != nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "sign_h", "nullptr",
                                                   FormatString("The value of %s cannot be %s", "sign_h", "null").c_str()),
             return false);
    OP_CHECK(yOut != nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                 kOpName, "yOut", "nullptr", FormatString("The value of %s cannot be %s", "yOut", "null").c_str()),
             return false);
    OP_CHECK(
        scaleOut != nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "scaleOut", "nullptr",
                                              FormatString("The value of %s cannot be %s", "scaleOut", "null").c_str()),
        return false);
    OP_CHECK(workspaceSize != nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "workspaceSize", "nullptr",
                                                   FormatString("The value of %s cannot be %s", "workspaceSize", "null")
                                                       .c_str()),
             return false);
    OP_CHECK(executor != nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "executor", "nullptr",
                                                   FormatString("The value of %s cannot be %s", "executor", "null")
                                                       .c_str()),
             return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* signH, const aclTensor* yOut,
                            const aclTensor* scaleOut, int64_t dstType)
{
    OP_CHECK(CheckType(x->GetDataType(), IN_DTYPE_SUPPORT_LIST),
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                 kOpName, "x", op::ToString(x->GetDataType()).GetString(),
                 FormatString("The dtype of %s must be %s", "x", "BF16").c_str()),
             return false);
    OP_CHECK(CheckType(signH->GetDataType(), IN_DTYPE_SUPPORT_LIST),
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                 kOpName, "sign_h", op::ToString(signH->GetDataType()).GetString(),
                 FormatString("The dtype of %s must be %s", "sign_h", "BF16").c_str()),
             return false);
    OP_CHECK(std::find(OUT_DTYPE_SUPPORT_LIST.begin(), OUT_DTYPE_SUPPORT_LIST.end(), yOut->GetDataType()) !=
                 OUT_DTYPE_SUPPORT_LIST.end(),
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                 kOpName, "yOut", op::ToString(yOut->GetDataType()).GetString(),
                 FormatString("The dtype of %s must be in %s", "yOut", "[FLOAT4_E2M1, FLOAT8_E4M3FN]").c_str()),
             return false);
    OP_CHECK(scaleOut->GetDataType() == op::DataType::DT_FLOAT8_E8M0,
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                 kOpName, "scaleOut", op::ToString(scaleOut->GetDataType()).GetString(),
                 FormatString("The dtype of %s must be %s", "scaleOut", "FLOAT8_E8M0").c_str()),
             return false);
    if (dstType != static_cast<int64_t>(ge::DT_FLOAT4_E2M1) && dstType != static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "dstType", FormatString("%ld", dstType).c_str(),
                                              FormatString("The value of %s must be in %s", "dstType",
                                                           "[FLOAT4_E2M1, FLOAT8_E4M3FN]")
                                                  .c_str());
        return false;
    }
    OP_CHECK(static_cast<int64_t>(yOut->GetDataType()) == dstType,
             OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                 kOpName, "dstType, yOut",
                 FormatString("%ld, %s", dstType, op::ToString(yOut->GetDataType()).GetString()).c_str(),
                 FormatString("The dtypes of %s must be the same", "dstType and yOut").c_str()),
             return false);
    return true;
}

static bool CheckSignHShape(const aclTensor* x, const aclTensor* signH, int64_t blockSize, bool isSignHNz)
{
    auto xShape = x->GetViewShape();
    auto signHShape = signH->GetViewShape();

    auto xDimNum = xShape.GetDimNum();
    OP_CHECK(xDimNum >= 1 && xDimNum <= MAX_X_DIM_NUM,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 kOpName, "x", FormatString("%zu", xDimNum).c_str(),
                 FormatString("The shape dim of %s must be in range [%d, %d]", "x", 1, MAX_X_DIM_NUM).c_str()),
             return false);
    for (size_t i = 0; i < xDimNum; i++) {
        OP_CHECK(
            xShape.GetDim(i) >= 0,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                kOpName, "x", op::ToString(xShape).GetString(),
                FormatString("The dim[%zu] of %s must be non-negative, got %ld", i, "x", xShape.GetDim(i)).c_str()),
            return false);
    }

    OP_CHECK(blockSize == BLOCK_SIZE_32 || blockSize == BLOCK_SIZE_64 || blockSize == BLOCK_SIZE_128,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                 kOpName, "block_size", FormatString("%ld", blockSize).c_str(),
                 FormatString("The value of %s must be in %s", "block_size", "[32, 64, 128]").c_str()),
             return false);

    int64_t N = xShape.GetDim(xDimNum - 1);
    OP_CHECK(N % blockSize == 0,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                 kOpName, "N", FormatString("%ld", N).c_str(),
                 FormatString("The value of %s must be divisible by %s", "N", "block_size").c_str()),
             return false);

    int64_t nKRatio = N / blockSize;
    int64_t signHDimNum = static_cast<int64_t>(signHShape.GetDimNum());
    if (signHDimNum == MIN_SIGN_H_DIM_NUM) {
        OP_CHECK(signHShape.GetDim(0) == blockSize && signHShape.GetDim(1) == blockSize,
                 OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                     kOpName, "sign_h", op::ToString(signHShape).GetString(),
                     FormatString("The shape of %s must be (%ld, %ld)", "sign_h", blockSize, blockSize).c_str()),
                 return false);
    } else if (signHDimNum == MAX_SIGN_H_DIM_NUM) {
        OP_CHECK(signHShape.GetDim(0) == nKRatio && signHShape.GetDim(1) == blockSize &&
                     signHShape.GetDim(2) == blockSize,
                 OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                     kOpName, "sign_h", op::ToString(signHShape).GetString(),
                     FormatString("The shape of %s must be (%ld, %ld, %ld)", "sign_h", nKRatio, blockSize, blockSize)
                         .c_str()),
                 return false);
    } else if (isSignHNz && signHDimNum == NZ_SIGN_H_DIM_NUM) {
        int64_t nzOuterDim = blockSize / NZ_INNER_DIM;
        OP_CHECK(signHShape.GetDim(0) == nKRatio && signHShape.GetDim(1) == nzOuterDim &&
                     signHShape.GetDim(2) == nzOuterDim && signHShape.GetDim(3) == NZ_INNER_DIM &&
                     signHShape.GetDim(4) == NZ_INNER_DIM,
                 OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                     kOpName, "sign_h", op::ToString(signHShape).GetString(),
                     FormatString("The NZ shape of %s must be (%ld, %ld, %ld, %ld, %ld)", "sign_h", nKRatio,
                                  nzOuterDim, nzOuterDim, NZ_INNER_DIM, NZ_INNER_DIM)
                         .c_str()),
                 return false);
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            kOpName, "sign_h", FormatString("%ld", signHDimNum).c_str(),
            FormatString("The shape dim of %s is invalid when is_sign_h_nz is %d", "sign_h",
                         static_cast<int32_t>(isSignHNz))
                .c_str());
        return false;
    }
    return true;
}

static bool CheckOutputShape(const aclTensor* x, const aclTensor* yOut, const aclTensor* scaleOut)
{
    auto xShape = x->GetViewShape();
    int64_t N = xShape.GetDim(xShape.GetDimNum() - 1);

    if (yOut->GetViewShape() != xShape) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            kOpName, "yOut", op::ToString(yOut->GetViewShape()).GetString(),
            FormatString("The shape of %s must be %s", "yOut", op::ToString(xShape).GetString()).c_str());
        return false;
    }
    op::Shape expectScaleShape = xShape;
    expectScaleShape.SetDim(expectScaleShape.GetDimNum() - 1, (N + MX_SCALE_CEIL_NUM - 1) / MX_SCALE_CEIL_NUM);
    expectScaleShape.AppendDim(2);
    if (scaleOut->GetViewShape() != expectScaleShape) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            kOpName, "scaleOut", op::ToString(scaleOut->GetViewShape()).GetString(),
            FormatString("The shape of %s must be %s", "scaleOut", op::ToString(expectScaleShape).GetString()).c_str());
        return false;
    }
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* signH, const aclTensor* yOut, const aclTensor* scaleOut)
{
    auto xFormat = x->GetStorageFormat();
    auto signHFormat = signH->GetStorageFormat();
    auto yFormat = yOut->GetStorageFormat();
    auto scaleFormat = scaleOut->GetStorageFormat();
    bool noSupportFormat = ((xFormat == Format::FORMAT_FRACTAL_NZ) || (signHFormat == Format::FORMAT_FRACTAL_NZ) ||
                            (yFormat == Format::FORMAT_FRACTAL_NZ) || (scaleFormat == Format::FORMAT_FRACTAL_NZ));
    if (noSupportFormat) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            kOpName, "x, sign_h, yOut, scaleOut",
            FormatString("%s, %s, %s, %s", op::ToString(xFormat).GetString(), op::ToString(signHFormat).GetString(),
                         op::ToString(yFormat).GetString(), op::ToString(scaleFormat).GetString())
                .c_str(),
            FormatString("The formats of %s cannot be %s", "x, sign_h, yOut, scaleOut", "FRACTAL_NZ").c_str());
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* signH, int64_t blockSize, int64_t dstType,
                               bool isSignHNz, const aclTensor* yOut, const aclTensor* scaleOut)
{
    CHECK_RET(CheckDtypeValid(x, signH, yOut, scaleOut, dstType), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckSignHShape(x, signH, blockSize, isSignHNz), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOutputShape(x, yOut, scaleOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, signH, yOut, scaleOut), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

}; // namespace

aclnnStatus aclnnHadamardDynamicQuantV3GetWorkspaceSize(const aclTensor* x, const aclTensor* signH, int64_t blockSize,
                                                        int64_t dstType, bool isSignHNz, aclTensor* yOut,
                                                        aclTensor* scaleOut, uint64_t* workspaceSize,
                                                        aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnHadamardDynamicQuantV3, DFX_IN(x, signH, blockSize, dstType, isSignHNz),
                   DFX_OUT(yOut, scaleOut));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    CHECK_RET(CheckNotNull(x, signH, yOut, scaleOut, workspaceSize, executor), ACLNN_ERR_PARAM_NULLPTR);

    auto ret = CheckParams(x, signH, blockSize, dstType, isSignHNz, yOut, scaleOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty() || signH->IsEmpty() || yOut->IsEmpty() || scaleOut->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto signHContiguous = l0op::Contiguous(signH, uniqueExecutor.get());
    CHECK_RET(signHContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    std::tuple<aclTensor*, aclTensor*> result = l0op::HadamardDynamicQuantV3(
        xContiguous, signHContiguous, blockSize, dstType, isSignHNz, yOut, scaleOut, uniqueExecutor.get());

    const aclTensor* y = std::get<0>(result);
    const aclTensor* scale = std::get<1>(result);
    CHECK_RET(y != nullptr && scale != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto yResult = l0op::ViewCopy(y, yOut, uniqueExecutor.get());
    CHECK_RET(yResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto scaleResult = l0op::ViewCopy(scale, scaleOut, uniqueExecutor.get());
    CHECK_RET(scaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnHadamardDynamicQuantV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnHadamardDynamicQuantV3);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
