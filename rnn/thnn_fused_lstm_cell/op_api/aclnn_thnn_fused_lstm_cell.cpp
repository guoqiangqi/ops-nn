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
 * \file aclnn_thnn_fused_lstm_cell.cpp
 * \brief
 */
#include "aclnn_thnn_fused_lstm_cell.h"
#include "thnn_fused_lstm_cell.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn/aclnn_base.h"
#include "level0/zero_op.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "log/log.h"
using namespace op;

// 说明：extern "C" 块需放在本文件的匿名命名空间之后，否则匿名命名空间内的
// helper 会因 C 语言链接而获得外部链接，与本仓其他 op_api 编译单元（如
// aclnn_thnn_fused_lstm_cell_backward.cpp）的同名 helper 产生重复定义。

namespace {

struct AclnnParams {
    const aclTensor* inputGates;
    const aclTensor* hiddenGates;
    const aclTensor* cx;
    const aclTensor* inputBiasOptional;
    const aclTensor* hiddenBiasOptional;
    aclTensor* hyOut;
    aclTensor* cyOut;
    aclTensor* storageOut;
} aclnnParams;

struct AclnnInfo {
    int64_t B;
    int64_t H;
    ge::DataType dtype;
    aclOpExecutor* executor;
} info;

struct BaseOpOutputs {
    aclTensor* hy;
    aclTensor* cy;
    aclTensor* storage;
} baseOuts;

static const std::initializer_list<op::DataType> DTYPE_COMMON_SUPPORT_LIST = {op::DataType::DT_FLOAT,
                                                                              op::DataType::DT_FLOAT16};
// ascend950 def 新增 bfloat16
static const std::initializer_list<op::DataType> DTYPE_950_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> GetDtypeSupportList()
{
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        return DTYPE_950_SUPPORT_LIST;
    }
    return DTYPE_COMMON_SUPPORT_LIST;
}

const int64_t INDEX_2 = 2;
const int64_t INDEX_4 = 4;

} // namespace

namespace {
// 公开接口名，作为正式错误码的 entityName 字段
constexpr const char* THNN_FUSED_LSTM_CELL_API_NAME = "aclnnThnnFusedLstmCell";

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

// 空指针参数检查：命中时上报 EZ1011 并返回 false，供 && 链式短路使用
bool CheckOneNotNull(const void* tensor, const char* paramName)
{
    if (tensor == nullptr) {
        ReportNullPointerError(THNN_FUSED_LSTM_CELL_API_NAME, paramName);
        return false;
    }
    return true;
}

// 维度校验：命中时上报 EZ0011 并返回 ACLNN_ERR_PARAM_INVALID
aclnnStatus CheckDimEquals(const aclTensor* tensor, const char* paramName, size_t expectedDim)
{
    auto dimNum = tensor->GetViewShape().GetDimNum();
    if (dimNum != expectedDim) {
        std::string actualDim = std::to_string(dimNum) + "D";
        std::string expectedDimStr = std::to_string(expectedDim) + "D";
        OP_LOGE_FOR_INVALID_SHAPEDIM(THNN_FUSED_LSTM_CELL_API_NAME, paramName, actualDim.c_str(),
                                     expectedDimStr.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

// shape 校验：命中时上报 EZ0009 并返回 ACLNN_ERR_PARAM_INVALID
aclnnStatus CheckShapeEquals(const aclTensor* tensor, const char* paramName, const op::Shape& expectedShape)
{
    auto actualShape = tensor->GetViewShape();
    if (actualShape != expectedShape) {
        std::string reason = "the expected shape is " + std::string(op::ToString(expectedShape).GetString());
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(THNN_FUSED_LSTM_CELL_API_NAME, paramName,
                                              op::ToString(actualShape).GetString(), reason.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

// dtype 支持性校验：命中时上报 EZ0019 并返回 ACLNN_ERR_PARAM_INVALID
aclnnStatus CheckDtypeSupport(const aclTensor* tensor, const char* paramName)
{
    auto dtype = tensor->GetDataType();
    bool supported = false;
    std::string supportedList;
    for (auto supportedDtype : GetDtypeSupportList()) {
        if (supportedDtype == dtype) {
            supported = true;
        }
        if (!supportedList.empty()) {
            supportedList += ", ";
        }
        supportedList += op::ToString(supportedDtype).GetString();
    }
    if (!supported) {
        OP_LOGE_FOR_INVALID_DTYPE(THNN_FUSED_LSTM_CELL_API_NAME, paramName, op::ToString(dtype).GetString(),
                                  supportedList.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

// dtype 一致性校验：命中时上报 EZ0020 并返回 ACLNN_ERR_PARAM_INVALID
aclnnStatus CheckDtypeMatch(const aclTensor* tensor, const char* paramName, op::DataType expectedDtype)
{
    auto dtype = tensor->GetDataType();
    if (dtype != expectedDtype) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(THNN_FUSED_LSTM_CELL_API_NAME, paramName,
                                              op::ToString(dtype).GetString(),
                                              "the dtype must be the same as inputGates");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

static aclnnStatus CheckParamsNullptr()
{
    if (!CheckOneNotNull(aclnnParams.inputGates, "inputGates") ||
        !CheckOneNotNull(aclnnParams.hiddenGates, "hiddenGates") ||
        !CheckOneNotNull(aclnnParams.cx, "cx")) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (aclnnParams.inputBiasOptional != nullptr && aclnnParams.hiddenBiasOptional == nullptr) {
        ReportNullPointerError(THNN_FUSED_LSTM_CELL_API_NAME, "hiddenBias");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (aclnnParams.inputBiasOptional == nullptr && aclnnParams.hiddenBiasOptional != nullptr) {
        ReportNullPointerError(THNN_FUSED_LSTM_CELL_API_NAME, "inputBias");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (!CheckOneNotNull(aclnnParams.hyOut, "hyOut") || !CheckOneNotNull(aclnnParams.cyOut, "cyOut") ||
        !CheckOneNotNull(aclnnParams.storageOut, "storageOut")) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDimsAndListLength()
{
    if (CheckDimEquals(aclnnParams.inputGates, "inputGates", static_cast<size_t>(INDEX_2)) != ACLNN_SUCCESS ||
        CheckDimEquals(aclnnParams.hiddenGates, "hiddenGates", static_cast<size_t>(INDEX_2)) != ACLNN_SUCCESS ||
        CheckDimEquals(aclnnParams.cx, "cx", static_cast<size_t>(INDEX_2)) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (aclnnParams.inputBiasOptional != nullptr) {
        if (CheckDimEquals(aclnnParams.inputBiasOptional, "inputBias", 1) != ACLNN_SUCCESS ||
            CheckDimEquals(aclnnParams.hiddenBiasOptional, "hiddenBias", 1) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (CheckDimEquals(aclnnParams.hyOut, "hyOut", static_cast<size_t>(INDEX_2)) != ACLNN_SUCCESS ||
        CheckDimEquals(aclnnParams.cyOut, "cyOut", static_cast<size_t>(INDEX_2)) != ACLNN_SUCCESS ||
        CheckDimEquals(aclnnParams.storageOut, "storageOut", static_cast<size_t>(INDEX_2)) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShapes()
{
    auto cxShape = aclnnParams.cx->GetViewShape();
    info.B = cxShape.GetDim(0);
    info.H = cxShape.GetDim(1);
    op::Shape gatesShape = {info.B, info.H * INDEX_4};
    op::Shape commonShape = {info.B, info.H};
    op::Shape biasShape = {info.H * INDEX_4};

    if (CheckShapeEquals(aclnnParams.inputGates, "inputGates", gatesShape) != ACLNN_SUCCESS ||
        CheckShapeEquals(aclnnParams.hiddenGates, "hiddenGates", gatesShape) != ACLNN_SUCCESS ||
        CheckShapeEquals(aclnnParams.cx, "cx", commonShape) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (aclnnParams.inputBiasOptional != nullptr) {
        if (CheckShapeEquals(aclnnParams.inputBiasOptional, "inputBias", biasShape) != ACLNN_SUCCESS ||
            CheckShapeEquals(aclnnParams.hiddenBiasOptional, "hiddenBias", biasShape) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (CheckShapeEquals(aclnnParams.hyOut, "hyOut", commonShape) != ACLNN_SUCCESS ||
        CheckShapeEquals(aclnnParams.cyOut, "cyOut", commonShape) != ACLNN_SUCCESS ||
        CheckShapeEquals(aclnnParams.storageOut, "storageOut", gatesShape) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtypes()
{
    if (CheckDtypeSupport(aclnnParams.inputGates, "inputGates") != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    info.dtype = aclnnParams.inputGates->GetDataType();
    if (CheckDtypeMatch(aclnnParams.hiddenGates, "hiddenGates", info.dtype) != ACLNN_SUCCESS ||
        CheckDtypeMatch(aclnnParams.cx, "cx", info.dtype) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (aclnnParams.inputBiasOptional != nullptr) {
        if (CheckDtypeMatch(aclnnParams.inputBiasOptional, "inputBias", info.dtype) != ACLNN_SUCCESS ||
            CheckDtypeMatch(aclnnParams.hiddenBiasOptional, "hiddenBias", info.dtype) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (CheckDtypeMatch(aclnnParams.hyOut, "hyOut", info.dtype) != ACLNN_SUCCESS ||
        CheckDtypeMatch(aclnnParams.cyOut, "cyOut", info.dtype) != ACLNN_SUCCESS ||
        CheckDtypeMatch(aclnnParams.storageOut, "storageOut", info.dtype) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParamsValid()
{
    aclnnStatus ret;

    // 空指针校验
    ret = CheckParamsNullptr();
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ret, "CheckParamsNullptr failed, propagate lower-layer first error.");
        return ret;
    }

    if (aclnnParams.inputGates->IsEmpty())
        return ACLNN_SUCCESS; // 跳至空Tensor处理流程

    // tensor dim校验
    ret = CheckDimsAndListLength();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // shape关系校验
    ret = CheckShapes();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // dtype校验
    ret = CheckDtypes();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    return ACLNN_SUCCESS;
}

static void MakeParamsContig()
{
    aclnnParams.inputGates = l0op::Contiguous(aclnnParams.inputGates, info.executor);
    aclnnParams.hiddenGates = l0op::Contiguous(aclnnParams.hiddenGates, info.executor);
    aclnnParams.cx = l0op::Contiguous(aclnnParams.cx, info.executor);
    if (aclnnParams.inputBiasOptional) {
        aclnnParams.inputBiasOptional = l0op::Contiguous(aclnnParams.inputBiasOptional, info.executor);
        aclnnParams.hiddenBiasOptional = l0op::Contiguous(aclnnParams.hiddenBiasOptional, info.executor);
    }
}

static aclnnStatus HandleParams()
{
    if (!aclnnParams.inputBiasOptional) {
        op::Shape biasShape = {info.H * INDEX_4};
        auto biasTmp = info.executor->AllocTensor(biasShape, info.dtype, op::Format::FORMAT_ND);
        CHECK_RET(biasTmp != nullptr, ACLNN_ERR_INNER_NULLPTR);
        aclnnParams.inputBiasOptional = l0op::ZerosLike(biasTmp, info.executor);
        aclnnParams.hiddenBiasOptional = l0op::ZerosLike(biasTmp, info.executor);
        CHECK_RET(aclnnParams.inputBiasOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(aclnnParams.hiddenBiasOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus RunBaseOp()
{
    op::Shape gatesShape = {info.B, info.H * INDEX_4};
    op::Shape commonShape = {info.B, info.H};
    baseOuts.hy = info.executor->AllocTensor(commonShape, info.dtype, op::Format::FORMAT_ND);
    baseOuts.cy = info.executor->AllocTensor(commonShape, info.dtype, op::Format::FORMAT_ND);
    baseOuts.storage = info.executor->AllocTensor(gatesShape, info.dtype, op::Format::FORMAT_ND);
    auto ret = l0op::ThnnFusedLstmCell(aclnnParams.inputGates, aclnnParams.hiddenGates, aclnnParams.cx,
                                       aclnnParams.inputBiasOptional, aclnnParams.hiddenBiasOptional, baseOuts.hy,
                                       baseOuts.cy, baseOuts.storage, info.executor);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ret, "Run l0op::ThnnFusedLstmCell failed, propagate lower-layer first error.");
        return ret;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus ViewCopyResults()
{
    const aclTensor* res = nullptr;
    res = l0op::ViewCopy(baseOuts.hy, aclnnParams.hyOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(baseOuts.cy, aclnnParams.cyOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    res = l0op::ViewCopy(baseOuts.storage, aclnnParams.storageOut, info.executor);
    CHECK_RET(res != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnThnnFusedLstmCellGetWorkspaceSize(const aclTensor* inputGates, const aclTensor* hiddenGates,
                                                   const aclTensor* cx, const aclTensor* inputBiasOptional,
                                                   const aclTensor* hiddenBiasOptional, aclTensor* hyOut,
                                                   aclTensor* cyOut, aclTensor* storageOut, uint64_t* workspaceSize,
                                                   aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnThnnFusedLstmCell, DFX_IN(inputGates, hiddenGates, cx, inputBiasOptional, hiddenBiasOptional),
                   DFX_OUT(hyOut, cyOut, storageOut));

    aclnnParams = AclnnParams{inputGates,         hiddenGates, cx,    inputBiasOptional,
                              hiddenBiasOptional, hyOut,       cyOut, storageOut};

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    info.executor = uniqueExecutor.get();

    aclnnStatus ret;

    // 参数校验，顺便填充info
    ret = CheckParamsValid();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 预处理
    // 空tensor处理
    if (aclnnParams.inputGates->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    // 转连续
    MakeParamsContig();

    // bias处理
    ret = HandleParams();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 运行底层算子
    ret = RunBaseOp();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // ViewCopy输出
    ret = ViewCopyResults();
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 获取workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnThnnFusedLstmCell(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnThnnFusedLstmCell);
    //  固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
