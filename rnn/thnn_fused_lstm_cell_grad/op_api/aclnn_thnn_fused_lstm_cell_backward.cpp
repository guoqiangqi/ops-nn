/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_thnn_fused_lstm_cell_backward.cpp
 * \brief
 */
#include "aclnn_thnn_fused_lstm_cell_backward.h"
#include "thnn_fused_lstm_cell_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "log/log.h"
using namespace op;

// 说明：extern "C" 块需放在本文件的匿名命名空间之后，否则匿名命名空间内的
// helper 会因 C 语言链接而获得外部链接，与本仓其他 op_api 编译单元（如
// aclnn_thnn_fused_lstm_cell.cpp）的同名 helper 产生重复定义。

namespace {
constexpr int64_t DIM_TWO = 2;
constexpr int64_t GATE_COUNT = 4; // i, f, j, o 四个门
constexpr int64_t BATCH_DIM = 0;
constexpr int64_t HIDDEN_DIM = 1;
constexpr int64_t OUT_DC_PREV_INDEX = 1;
constexpr int64_t OUT_DGATES_INDEX = 0;
constexpr int64_t OUT_DB_INDEX = 2;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT,
                                                                       op::DataType::DT_FLOAT16};
} // namespace

namespace {
// 公开接口名，作为正式错误码的 entityName 字段
constexpr const char* THNN_FUSED_LSTM_CELL_BACKWARD_API_NAME = "aclnnThnnFusedLstmCellBackward";

// EZ1011 自建入口：op_api 编译单元定义了 OP_LOG_LIBOPAPI_ONLY，op_common 版的
// OP_LOGE_WITHOUT_REPORT 不可见，故 PLOG 使用始终可见的 OP_LOGE_LIBOPAPI_REPORT，
// 上报字段与 nnopbase_error_msg.h 中 EZ1011 的 Arglist 保持一致。
void ReportNullPointerError(const char* functionName, const char* paraName)
{
    std::string funcName = functionName;
    std::string paramName = paraName;
    std::string msg = funcName + " failed because " + paramName + " cannot be a NULL pointer.";
    OP_LOGE_LIBOPAPI_REPORT(funcName.c_str(), "%s", msg.c_str());
    const std::vector<const char*> msgKey = {"functionName", "paraName"};
    const std::vector<const char*> msgValue = {funcName.c_str(), paramName.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1011", msgKey, msgValue);
}

// 期望维度列表转字符串，用于错误消息中的 reason 字段
std::string DimsToString(const std::vector<int64_t>& dims)
{
    std::string result = "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        result += (i == 0U ? "" : ", ") + std::to_string(dims[i]);
    }
    result += "]";
    return result;
}

// 空指针参数检查：命中时上报 EZ1011 并返回 false
bool CheckOneNotNull(const aclTensor* tensor, const char* paramName)
{
    if (tensor == nullptr) {
        ReportNullPointerError(THNN_FUSED_LSTM_CELL_BACKWARD_API_NAME, paramName);
        return false;
    }
    return true;
}

// 格式校验：命中时上报 EZ0035 并返回 false
bool CheckFormatND(const aclTensor* tensor, const char* paramName)
{
    if (tensor->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(THNN_FUSED_LSTM_CELL_BACKWARD_API_NAME, paramName,
                                               op::ToString(tensor->GetStorageFormat()).GetString(),
                                               "only support ND format");
        return false;
    }
    return true;
}

// dtype 支持性校验：命中时上报 EZ0019 并返回 false
bool CheckDtypeSupport(const aclTensor* tensor, const char* paramName)
{
    auto dtype = tensor->GetDataType();
    bool supported = false;
    for (auto supportedDtype : DTYPE_SUPPORT_LIST) {
        if (supportedDtype == dtype) {
            supported = true;
            break;
        }
    }
    if (!supported) {
        OP_LOGE_FOR_INVALID_DTYPE(THNN_FUSED_LSTM_CELL_BACKWARD_API_NAME, paramName, op::ToString(dtype).GetString(),
                                  "FLOAT, FLOAT16");
        return false;
    }
    return true;
}

// dtype 一致性校验：命中时上报 EZ0020 并返回 false
bool CheckDtypeMatch(const aclTensor* tensor, const char* paramName, op::DataType expectedDtype)
{
    auto dtype = tensor->GetDataType();
    if (dtype != expectedDtype) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(THNN_FUSED_LSTM_CELL_BACKWARD_API_NAME, paramName,
                                              op::ToString(dtype).GetString(),
                                              "the dtype must be the same as gradHy");
        return false;
    }
    return true;
}

// 维度数校验：命中时上报 EZ0011 并返回 false
bool CheckDimNumEquals(const aclTensor* tensor, const char* paramName, size_t expectedDimNum)
{
    auto dimNum = tensor->GetViewShape().GetDimNum();
    if (dimNum != expectedDimNum) {
        std::string actualDim = std::to_string(dimNum) + "D";
        std::string expectedDimStr = std::to_string(expectedDimNum) + "D";
        OP_LOGE_FOR_INVALID_SHAPEDIM(THNN_FUSED_LSTM_CELL_BACKWARD_API_NAME, paramName, actualDim.c_str(),
                                     expectedDimStr.c_str());
        return false;
    }
    return true;
}

// shape 校验：命中时上报 EZ0009 并返回 false
bool CheckShapeMatches(const aclTensor* tensor, const char* paramName, const std::vector<int64_t>& expectedDims)
{
    std::string reason = "the expected shape is " + DimsToString(expectedDims);
    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(THNN_FUSED_LSTM_CELL_BACKWARD_API_NAME, paramName,
                                          op::ToString(tensor->GetViewShape()).GetString(), reason.c_str());
    return false;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

static bool CheckNotNull(const aclTensor* gradHyOptional, const aclTensor* gradCOptional, const aclTensor* cx,
                         const aclTensor* cy, const aclTensor* storage, const aclTensor* gradGates,
                         const aclTensor* gradCx, const aclTensor* gradBias)
{
    if (!CheckOneNotNull(gradHyOptional, "gradHyOptional") || !CheckOneNotNull(gradCOptional, "gradCOptional") ||
        !CheckOneNotNull(cx, "cx") || !CheckOneNotNull(cy, "cy") || !CheckOneNotNull(storage, "storage") ||
        !CheckOneNotNull(gradGates, "gradGatesOut") || !CheckOneNotNull(gradCx, "gradCxOut") ||
        !CheckOneNotNull(gradBias, "gradBiasOut")) {
        return false;
    }
    return true;
}

static bool CheckFormatValid(const aclTensor* gradHyOptional, const aclTensor* gradCOptional, const aclTensor* cx,
                             const aclTensor* cy, const aclTensor* storage, const aclTensor* gradGates,
                             const aclTensor* gradCx, const aclTensor* gradBias)
{
    if (!CheckFormatND(gradHyOptional, "gradHyOptional") || !CheckFormatND(gradCOptional, "gradCOptional") ||
        !CheckFormatND(cx, "cx") || !CheckFormatND(cy, "cy") || !CheckFormatND(storage, "storage") ||
        !CheckFormatND(gradGates, "gradGatesOut") || !CheckFormatND(gradCx, "gradCxOut") ||
        !CheckFormatND(gradBias, "gradBiasOut")) {
        return false;
    }
    return true;
}

// 检查单个张量的数据类型支持和一致性
static bool CheckSingleTensorDtype(const aclTensor* tensor, const char* tensorName, ge::DataType baseDtype)
{
    // 检查是否在支持的数据类型列表中
    if (!CheckDtypeSupport(tensor, tensorName)) {
        return false;
    }
    // 检查数据类型一致性
    if (!CheckDtypeMatch(tensor, tensorName, baseDtype)) {
        return false;
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* gradHyOptional, const aclTensor* gradCOptional, const aclTensor* cx,
                            const aclTensor* cy, const aclTensor* storage, const aclTensor* gradGates,
                            const aclTensor* gradCx, const aclTensor* gradBias)
{
    ge::DataType baseDtype = gradHyOptional->GetDataType();
    // 检查所有单个张量
    if (!CheckSingleTensorDtype(gradCOptional, "gradCOptional", baseDtype))
        return false;
    if (!CheckSingleTensorDtype(cx, "cx", baseDtype))
        return false;
    if (!CheckSingleTensorDtype(cy, "cy", baseDtype))
        return false;
    if (!CheckSingleTensorDtype(storage, "storage", baseDtype))
        return false;
    if (!CheckSingleTensorDtype(gradGates, "gradGates", baseDtype))
        return false;
    if (!CheckSingleTensorDtype(gradBias, "gradBias", baseDtype))
        return false;
    if (!CheckSingleTensorDtype(gradCx, "gradCx", baseDtype))
        return false;
    return true;
}

static bool ValidateInputShape(const aclTensor* input, const std::vector<int64_t>& expectedDims,
                               const char* tensorName)
{
    if (!CheckDimNumEquals(input, tensorName, expectedDims.size())) {
        return false;
    }
    auto shape = input->GetViewShape();
    for (size_t i = 0; i < expectedDims.size(); ++i) {
        if (expectedDims[i] != shape.GetDim(i)) {
            return CheckShapeMatches(input, tensorName, expectedDims);
        }
    }
    return true;
};

static bool CheckShapeValid(const aclTensor* gradHyOptional, const aclTensor* gradCOptional, const aclTensor* cx,
                            const aclTensor* cy, const aclTensor* storage, bool hasBias, const aclTensor* gradGates,
                            const aclTensor* gradCx, const aclTensor* gradBias)
{
    if (!CheckDimNumEquals(gradHyOptional, "gradHyOptional", static_cast<size_t>(DIM_TWO))) {
        return false;
    }
    auto dhyShape = gradHyOptional->GetViewShape();
    int64_t hiddenSize = dhyShape[HIDDEN_DIM];
    int64_t batch = dhyShape[BATCH_DIM];
    if (hiddenSize <= 0 || batch <= 0) {
        std::string reason = "batch and hiddenSize of gradHyOptional must be positive, but got [" +
                             std::to_string(batch) + ", " + std::to_string(hiddenSize) + "]";
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(THNN_FUSED_LSTM_CELL_BACKWARD_API_NAME, "gradHyOptional",
                                              op::ToString(dhyShape).GetString(), reason.c_str());
        return false;
    }
    std::vector<int64_t> biasDim = {GATE_COUNT * hiddenSize};
    std::vector<int64_t> storageDim = {batch, GATE_COUNT * hiddenSize};
    std::vector<int64_t> hiddenDim = {batch, hiddenSize};

    bool ret = ValidateInputShape(gradCOptional, hiddenDim, "gradCOptional") &&
               ValidateInputShape(cx, hiddenDim, "cx") && ValidateInputShape(cy, hiddenDim, "cy") &&
               ValidateInputShape(storage, storageDim, "storage") &&
               ValidateInputShape(gradGates, storageDim, "gradGates") &&
               ValidateInputShape(gradCx, hiddenDim, "gradCx");
    ret = hasBias ? ValidateInputShape(gradBias, biasDim, "gradBias") && ret : ret;
    return ret;
}

static aclnnStatus CheckParams(const aclTensor* gradHyOptional, const aclTensor* gradCOptional, const aclTensor* cx,
                               const aclTensor* cy, const aclTensor* storage, bool hasBias, const aclTensor* gradGates,
                               const aclTensor* gradCx, const aclTensor* gradBias)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(gradHyOptional, gradCOptional, cx, cy, storage, gradGates, gradCx, gradBias),
              ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    CHECK_RET(CheckDtypeValid(gradHyOptional, gradCOptional, cx, cy, storage, gradGates, gradCx, gradBias),
              ACLNN_ERR_PARAM_INVALID);

    // 3. 检查shape是否满足约束
    CHECK_RET(CheckShapeValid(gradHyOptional, gradCOptional, cx, cy, storage, hasBias, gradGates, gradCx, gradBias),
              ACLNN_ERR_PARAM_INVALID);

    // 4. 检查format是否满足约束
    CHECK_RET(CheckFormatValid(gradHyOptional, gradCOptional, cx, cy, storage, gradGates, gradCx, gradBias),
              ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

static bool CheckInputsNotEmpty(const aclTensor* gradHyOptional, const aclTensor* gradCOptional, const aclTensor* cx,
                                const aclTensor* cy, const aclTensor* storage)
{
    if (gradHyOptional->IsEmpty() || gradCOptional->IsEmpty() || cx->IsEmpty() || cy->IsEmpty() || storage->IsEmpty()) {
        return false;
    }
    return true;
}

aclnnStatus aclnnThnnFusedLstmCellBackwardGetWorkspaceSize(const aclTensor* gradHyOptional,
                                                           const aclTensor* gradCOptional, const aclTensor* cx,
                                                           const aclTensor* cy, const aclTensor* storage, bool hasBias,
                                                           aclTensor* gradGatesOut, aclTensor* gradCxOut,
                                                           aclTensor* gradBiasOut, uint64_t* workspaceSize,
                                                           aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnThnnFusedLstmCellBackward, DFX_IN(gradHyOptional, gradCOptional, cx, cy, storage, hasBias),
                   DFX_OUT(gradGatesOut, gradCxOut, gradBiasOut));
    auto uniqueExecutor = CREATE_EXECUTOR();
    auto ret = CheckParams(gradHyOptional, gradCOptional, cx, cy, storage, hasBias, gradGatesOut, gradCxOut,
                           gradBiasOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    if (!CheckInputsNotEmpty(gradHyOptional, gradCOptional, cx, cy, storage)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto gradHyOptionalContiguous = l0op::Contiguous(gradHyOptional, uniqueExecutor.get());
    CHECK_RET(gradHyOptionalContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gradCOptionalContiguous = l0op::Contiguous(gradCOptional, uniqueExecutor.get());
    CHECK_RET(gradCOptionalContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto cxContiguous = l0op::Contiguous(cx, uniqueExecutor.get());
    CHECK_RET(cxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto cyContiguous = l0op::Contiguous(cy, uniqueExecutor.get());
    CHECK_RET(cyContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto storageContiguous = l0op::Contiguous(storage, uniqueExecutor.get());
    CHECK_RET(storageContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto out = l0op::ThnnFusedLstmCellGrad(gradHyOptionalContiguous, gradCOptionalContiguous, cxContiguous,
                                           cyContiguous, storageContiguous, hasBias, uniqueExecutor.get());
    CHECK_RET(out[OUT_DGATES_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(out[OUT_DC_PREV_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gradGatesCopyResult = l0op::ViewCopy(out[OUT_DGATES_INDEX], gradGatesOut, uniqueExecutor.get());
    CHECK_RET(gradGatesCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gradCxCopyResult = l0op::ViewCopy(out[OUT_DC_PREV_INDEX], gradCxOut, uniqueExecutor.get());
    CHECK_RET(gradCxCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (hasBias) {
        CHECK_RET(out[OUT_DB_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto gradBiasCopyResult = l0op::ViewCopy(out[OUT_DB_INDEX], gradBiasOut, uniqueExecutor.get());
        CHECK_RET(gradBiasCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnThnnFusedLstmCellBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnThnnFusedLstmCellBackward);
    //  固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
