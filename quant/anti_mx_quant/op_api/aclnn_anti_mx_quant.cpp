/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_anti_mx_quant.h"
#include "aclnn_anti_mx_quant_v2.h"
#include "anti_mx_quant.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "log/log.h"
#include <string>
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "op_api/aclnn_util.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

static constexpr size_t MIN_DIM_LEN_MXSCALE = 2;
static constexpr size_t MAX_DIM_LEN = 7;
static constexpr size_t MAX_DIM_LEN_MXSCALE = 8;
static constexpr int64_t FP4_NUMS_IN_UINT8 = 2;
static constexpr int64_t NUM_FLOAT32 = 0;
static constexpr int64_t NUM_FLOAT16 = 1;
static constexpr int64_t NUM_BFLOAT16 = 27;
static constexpr int64_t MX_BLOCK_SIZE = 32;
static constexpr int64_t NVFP4_BLOCK_SIZE = 16;
static constexpr int64_t MXSCALE_TAIL_DIM = 2;

static const std::initializer_list<DataType> X_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT4_E2M1, op::DataType::DT_FLOAT4_E1M2, op::DataType::DT_FLOAT8_E5M2,
    op::DataType::DT_FLOAT8_E4M3FN};

static const std::initializer_list<DataType> MXSCALE_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT8_E8M0,
                                                                         op::DataType::DT_FLOAT8_E4M3FN};

static const std::initializer_list<DataType> Y_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16, op::DataType::DT_BF16,
                                                                     op::DataType::DT_FLOAT};

static inline bool CheckNotNull(const aclTensor* x, const aclTensor* mxscale, const aclTensor* y)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(mxscale, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* mxscale, const aclTensor* y, int64_t dstType)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mxscale, MXSCALE_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(y, Y_DTYPE_SUPPORT_LIST, return false);

    if (static_cast<int64_t>(y->GetDataType()) != dstType) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnAntiMxQuant", "y", op::ToString(y->GetDataType()).GetString(),
                                              "The dtype of y must be the same as dstType " + std::to_string(dstType));
        return false;
    }

    // FLOAT8_E4M3FN mxscale is the NVFP4 (block16) format and only pairs with E2M1 x.
    if (mxscale->GetDataType() == op::DataType::DT_FLOAT8_E4M3FN &&
        x->GetDataType() != op::DataType::DT_FLOAT4_E2M1) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnAntiMxQuant", "mxscale",
                                              op::ToString(mxscale->GetDataType()).GetString(),
                                              "FLOAT8_E4M3FN mxscale is only supported with FLOAT4_E2M1 x");
        return false;
    }

    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* y, const aclTensor* mxscale, int64_t axis,
                       int64_t blockSize)
{
    OP_LOGD("CheckShape begin");

    auto xShape = x->GetViewShape();
    auto yShape = y->GetViewShape();
    size_t xDimNum = static_cast<size_t>(xShape.GetDimNum());
    size_t yDimNum = static_cast<size_t>(yShape.GetDimNum());
    if (xDimNum != yDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON("aclnnAntiMxQuant", "x, y",
                                                  (std::to_string(xDimNum) + ", " + std::to_string(yDimNum)).c_str(),
                                                  "dim num of x and y should be the same");
        return false;
    }

    // y和x的shape必须一致
    OP_CHECK(xShape == yShape,
             OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                 "aclnnAntiMxQuant", "y,x",
                 (std::string(op::ToString(yShape).GetString()) + ", " + op::ToString(xShape).GetString()).c_str(),
                 "shapes of y and x should be the same"),
             return false);

    // x dim num check
    OP_CHECK_MAX_DIM(x, MAX_DIM_LEN, return false);

    // mxscale dim num check
    auto mxscaleShape = mxscale->GetViewShape();
    size_t mxscaleDimNum = static_cast<size_t>(mxscaleShape.GetDimNum());
    if (mxscaleDimNum < MIN_DIM_LEN_MXSCALE || mxscaleDimNum > MAX_DIM_LEN_MXSCALE) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnAntiMxQuant", "mxscale", std::to_string(mxscaleDimNum).c_str(),
                                                 "mxscale dim num must be in [2, 8]");
        return false;
    }

    if (mxscaleDimNum != xDimNum + 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            "aclnnAntiMxQuant", "mxscale, x", (std::to_string(mxscaleDimNum) + ", " + std::to_string(xDimNum)).c_str(),
            "mxscale dim num must be x dim num + 1");
        return false;
    }

    // axis check
    int64_t axisChange = axis >= 0 ? axis : axis + static_cast<int64_t>(xDimNum);
    if (axisChange < 0 || axisChange >= static_cast<int64_t>(xDimNum)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnAntiMxQuant", "axis", std::to_string(axis).c_str(),
                                              "axis is out of range for x rank " + std::to_string(xDimNum));
        return false;
    }

    // Construct expected mxscale shape:
    // mxscale.shape[axis] = (ceil(x.shape[axis] / blocksize) + 2 - 1) / 2
    // mxscale.shape[-1] = 2
    // mxscale rank = x rank + 1
    auto expectedMxscaleShape = xShape;
    int64_t axisScaledSize = (xShape.GetDim(axisChange) + blockSize - 1) / blockSize;
    axisScaledSize = (axisScaledSize + 1) / MXSCALE_TAIL_DIM;
    expectedMxscaleShape.SetDim(axisChange, axisScaledSize);
    expectedMxscaleShape.AppendDim(MXSCALE_TAIL_DIM);
    // mxscale与期望形状必须一致
    const std::string expectedShapeStr = op::ToString(expectedMxscaleShape).GetString();
    OP_CHECK(
        mxscaleShape == expectedMxscaleShape,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnAntiMxQuant", "mxscale", op::ToString(mxscaleShape).GetString(),
                                              ("shape of mxscale should be " + expectedShapeStr).c_str()),
        return false);

    OP_LOGD("CheckShape end");
    return true;
}

static bool CheckAttrValid(int64_t dstType)
{
    if (dstType != NUM_FLOAT32 && dstType != NUM_FLOAT16 && dstType != NUM_BFLOAT16) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnAntiMxQuant", "dstType", std::to_string(dstType).c_str(),
                                              "dstType only supports 0(FLOAT32), 1(FLOAT16) or 27(BFLOAT16)");
        return false;
    }
    return true;
}

static bool CheckBlockSize(const aclTensor* x, const aclTensor* mxscale, int64_t blockSize)
{
    const bool isNvfp4 = mxscale->GetDataType() == op::DataType::DT_FLOAT8_E4M3FN;
    const bool isFp4 = x->GetDataType() == op::DataType::DT_FLOAT4_E2M1 ||
                       x->GetDataType() == op::DataType::DT_FLOAT4_E1M2;
    if (isNvfp4) {
        return blockSize == NVFP4_BLOCK_SIZE && x->GetDataType() == op::DataType::DT_FLOAT4_E2M1;
    }
    if (isFp4) {
        return blockSize == MX_BLOCK_SIZE;
    }
    return blockSize == MX_BLOCK_SIZE || blockSize == 64;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* mxscale, int64_t axis, int64_t dstType,
                               int64_t blockSize, const aclTensor* y)
{
    // 1. Check null ptr
    CHECK_RET(CheckNotNull(x, mxscale, y), ACLNN_ERR_PARAM_NULLPTR);

    // 2. Check attr
    CHECK_RET(CheckAttrValid(dstType), ACLNN_ERR_PARAM_INVALID);
    if (!CheckBlockSize(x, mxscale, blockSize)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnAntiMxQuant", "blockSize", std::to_string(blockSize).c_str(),
                                              "NVFP4 requires 16; FP4 with E8M0 requires 32; FP8 supports 32/64");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 3. Check dtype
    CHECK_RET(CheckDtypeValid(x, mxscale, y, dstType), ACLNN_ERR_PARAM_INVALID);

    // 4. Check shape
    CHECK_RET(CheckShape(x, y, mxscale, axis, blockSize), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAntiMxQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* mxscale, int64_t axis,
                                             int64_t dstType, const aclTensor* y, uint64_t* workspaceSize,
                                             aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnAntiMxQuant, DFX_IN(x, mxscale, axis, dstType), DFX_OUT(y));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // V1 keeps the legacy block size: 16 for E4M3FN mxscale, 32 for E8M0.
    int64_t blockSize = (mxscale->GetDataType() == op::DataType::DT_FLOAT8_E4M3FN) ? NVFP4_BLOCK_SIZE :
                                                                                     MX_BLOCK_SIZE;
    // 固定写法，参数检查
    auto ret = CheckParams(x, mxscale, axis, dstType, blockSize, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空Tensor处理，CheckShape已保证mxscale为空时x必为空
    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // input参数如果非连续，需要转连续
    if ((x->GetDataType() == op::DataType::DT_FLOAT4_E2M1 || x->GetDataType() == op::DataType::DT_FLOAT4_E1M2) &&
        !IsContiguous(x)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnAntiMxQuant", "x", "non-contiguous",
                                              "When the data type of x is float4, x must be contiguous");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto mxscaleContiguous = l0op::Contiguous(mxscale, uniqueExecutor.get());
    CHECK_RET(mxscaleContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用l0算子AntiMxQuant进行计算
    auto antiMxQuantResult = l0op::AntiMxQuant(xContiguous, mxscaleContiguous, axis, dstType, blockSize, uniqueExecutor.get());
    CHECK_RET(antiMxQuantResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 如果出参y是非连续Tensor，需要把计算完的连续Tensor转非连续
    auto viewCopyResult = l0op::ViewCopy(antiMxQuantResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // 需要把 uniqueExecutor持有executor转移给executor
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAntiMxQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAntiMxQuant);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnAntiMxQuantV2GetWorkspaceSize(const aclTensor* x, const aclTensor* mxscale, int64_t axis,
                                               int64_t dstType, int64_t blockSize, const aclTensor* y,
                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnAntiMxQuantV2, DFX_IN(x, mxscale, axis, dstType, blockSize), DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, mxscale, axis, dstType, blockSize, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    if ((x->GetDataType() == op::DataType::DT_FLOAT4_E2M1 || x->GetDataType() == op::DataType::DT_FLOAT4_E1M2) &&
        !IsContiguous(x)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnAntiMxQuantV2", "x", "non-contiguous",
                                              "When the data type of x is float4, x must be contiguous");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto mxscaleContiguous = l0op::Contiguous(mxscale, uniqueExecutor.get());
    CHECK_RET(mxscaleContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto antiMxQuantResult = l0op::AntiMxQuant(xContiguous, mxscaleContiguous, axis, dstType, blockSize,
                                               uniqueExecutor.get());
    CHECK_RET(antiMxQuantResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(antiMxQuantResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAntiMxQuantV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAntiMxQuantV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
