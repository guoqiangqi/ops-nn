/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "adaptive_avg_pool3d.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/reshape.h"
#include "op_common/log/log.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/reduce_mean.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_adaptive_avg_pool3d.h"
#include "op_api/aclnn_util.h"
#include <string>

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const int64_t INDEX_DIM0 = 0;
static const int64_t INDEX_DIM1 = 1;
static const int64_t INDEX_DIM2 = 2;
static const int64_t INDEX_DIM3 = 3;
static const int64_t INDEX_DIM4 = 4;
static const int64_t cdhwShapeSize = 4;
static const int64_t ncdhwShapeSize = 5;
static const int64_t outputSizeLimit = 3;
static const int64_t INDEX_W = 2;
static const std::initializer_list<op::DataType> dtypeSupportList310P = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};
static const std::initializer_list<op::DataType> dtypeSupportListOrigin = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};
static constexpr const char* ACLNN_ADAPTIVE_AVG_POOL3D_NAME = "aclnnAdaptiveAvgPool3dGetWorkspaceSize";

static std::string ShapeToString(const op::Shape& shape)
{
    return op::ToString(shape).GetString();
}

static std::string ParamDimName(const char* paramName, size_t index)
{
    return std::string(paramName) + " dim[" + std::to_string(index + 1) + "]";
}

static std::string ParamElementName(const char* paramName, size_t index)
{
    return std::string(paramName) + "[" + std::to_string(index) + "]";
}

static bool CheckNotNull(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(outputSize, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

// 校验输入Tensor维度，AdaptiveAvgPool3d支持4维或5维
static bool CheckInputOutputDims(const aclTensor* self, const aclTensor* out)
{
    auto inputShape = self->GetViewShape();
    auto outputShape = out->GetViewShape();
    size_t inputDimNum = inputShape.GetDimNum();
    size_t outputDimNum = outputShape.GetDimNum();
    if (inputDimNum != static_cast<size_t>(cdhwShapeSize) && inputDimNum != static_cast<size_t>(ncdhwShapeSize)) {
        std::string dimNum = std::to_string(inputDimNum);
        OP_LOGE_FOR_INVALID_SHAPEDIM(ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self", dimNum.c_str(), "4 or 5");
        return false;
    }
    if (inputDimNum != outputDimNum) {
        std::string dimMsg = std::to_string(inputDimNum) + " and " + std::to_string(outputDimNum);
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self and out", dimMsg.c_str(), "self and out must have the same rank");
        return false;
    }
    // ncdhw n = 0, cdhw c= 0 is ok!
    for (size_t i = Ops::NN::AclnnUtil::IsRegbase() ? 1 : 0 ; i < inputDimNum; i++) {
        if (inputShape.GetDim(i) <= 0) {
            std::string reason = ParamDimName("self", i) + " must be greater than 0";
            std::string inputShapeStr = ShapeToString(inputShape);
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self", inputShapeStr.c_str(), reason.c_str());
            return false;
        }
    }

    size_t offset = outputDimNum - outputSizeLimit;
    for (size_t i = 0; i < offset; i++) {
        if (inputShape.GetDim(i) != outputShape.GetDim(i)) {
            std::string shapeMsg = ShapeToString(inputShape) + " and " + ShapeToString(outputShape);
            std::string reason = ParamDimName("out", i) + " must match " + ParamDimName("self", i);
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self and out", shapeMsg.c_str(), reason.c_str());
            return false;
        }
    }
    for (size_t i = offset; i < outputDimNum; i++) {
        if (outputShape.GetDim(i) <= 0) {
            std::string reason = ParamDimName("out", i) + " must be greater than 0";
            std::string outputShapeStr = ShapeToString(outputShape);
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "out", outputShapeStr.c_str(), reason.c_str());
            return false;
        }
    }
    return true;
}

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    if (GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
        GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E) {
        return dtypeSupportListOrigin;
    } else {
        return dtypeSupportList310P;
    }
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* out)
{
    const auto& dtypeSupportList = GetDtypeSupportList();
    std::string supportDtypes = op::ToString(dtypeSupportList).GetString();
    if (!CheckType(self->GetDataType(), dtypeSupportList)) {
        OP_LOGE_FOR_INVALID_DTYPE(
            ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self", op::ToString(self->GetDataType()).GetString(),
            supportDtypes.c_str());
        return false;
    }
    if (!CheckType(out->GetDataType(), dtypeSupportList)) {
        OP_LOGE_FOR_INVALID_DTYPE(
            ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "out", op::ToString(out->GetDataType()).GetString(),
            supportDtypes.c_str());
        return false;
    }
    // 检查out和self数据类型是否一致
    if (out->GetDataType() != self->GetDataType()) {
        std::string dtypeMsg = std::string(op::ToString(self->GetDataType()).GetString()) + " and " +
            op::ToString(out->GetDataType()).GetString();
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self and out", dtypeMsg.c_str(),
            "self and out must have the same dtype");
        return false;
    }
    return true;
}

// 校验输入输出格式
static bool CheckFormat(const aclTensor* self, const aclTensor* out)
{
    if (self->GetStorageFormat() != out->GetStorageFormat()) {
        std::string formatMsg = std::string(op::ToString(self->GetStorageFormat()).GetString()) + " and " +
            op::ToString(out->GetStorageFormat()).GetString();
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self and out", formatMsg.c_str(), "self and out must have same format");
        return false;
    }

    if (Ops::NN::AclnnUtil::IsRegbase()) {
        if (self->GetStorageFormat() != ge::FORMAT_NCDHW && self->GetStorageFormat() != ge::FORMAT_NCHW && self->GetStorageFormat() != ge::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_FORMAT(
                ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self", op::ToString(self->GetStorageFormat()).GetString(),
                "NCDHW, NCHW or ND");
            return false;
        }
    }else {
        // 如果输入格式是私有格式，记录日志，直接报错
        if (op::IsPrivateFormat(self->GetStorageFormat())) {
            OP_LOGE_FOR_INVALID_FORMAT(
                ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self", op::ToString(self->GetStorageFormat()).GetString(),
                "non-private format");
            return false;
        }
    }
    return true;
}

static bool CheckOutShape(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out)
{
    uint64_t size = outputSize->Size();
    if (size != static_cast<size_t>(outputSizeLimit)) {
        std::string actualSize = std::to_string(size);
        OP_LOGE_FOR_INVALID_LISTSIZE(ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "outputSize", actualSize.c_str(), "3");
        return false;
    }
    auto selfShape = self->GetViewShape();
    auto outputShape = out->GetViewShape();
    size_t outputDimNum = outputShape.GetDimNum();
    size_t offset = outputDimNum == static_cast<size_t>(cdhwShapeSize) ? 1UL : 2UL;
    for (size_t i = 0; i < offset; ++i) {
        if (selfShape.GetDim(i) != outputShape.GetDim(i)) {
            std::string shapeMsg = ShapeToString(selfShape) + " and " + ShapeToString(outputShape);
            std::string reason = ParamDimName("out", i) + " must match " + ParamDimName("self", i);
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                ACLNN_ADAPTIVE_AVG_POOL3D_NAME, "self and out", shapeMsg.c_str(), reason.c_str());
            return false;
        }
    }
    for (size_t i = 0; i < size; ++i) {
        int64_t outputSizeValue = (*outputSize)[i];
        if (outputSizeValue <= 0) {
            std::string outputSizeName = ParamElementName("outputSize", i);
            std::string actualValue = std::to_string(outputSizeValue);
            OP_LOGE_FOR_INVALID_VALUE(
                ACLNN_ADAPTIVE_AVG_POOL3D_NAME, outputSizeName.c_str(), actualValue.c_str(), "> 0");
            return false;
        }
        if (outputSizeValue != outputShape.GetDim(i + offset)) {
            std::string outputSizeName = ParamElementName("outputSize", i);
            std::string actualValue = std::to_string(outputSizeValue);
            std::string expectedValue = std::to_string(outputShape.GetDim(i + offset));
            OP_LOGE_FOR_INVALID_VALUE(
                ACLNN_ADAPTIVE_AVG_POOL3D_NAME, outputSizeName.c_str(), actualValue.c_str(), expectedValue.c_str());
            return false;
        }
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, outputSize, out), ACLNN_ERR_PARAM_NULLPTR);
    // 2. 校验输入tensor维度/校验是否为空tensor
    CHECK_RET(CheckInputOutputDims(self, out), ACLNN_ERR_PARAM_INVALID);
    // 3. 检查输入输出数据类型
    CHECK_RET(CheckDtypeValid(self, out), ACLNN_ERR_PARAM_INVALID);
    // 4. 检查数据格式是否支持
    CHECK_RET(CheckFormat(self, out), ACLNN_ERR_PARAM_INVALID);
    // 5. 校验outputSize是否合法
    CHECK_RET(CheckOutShape(self, outputSize, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

// NCDHW --->  NC111
static aclnnStatus DoReduceMean(const aclTensor* self, aclTensor* out, aclOpExecutor* executor)
{
    int64_t dimNum = self->GetViewShape().GetDimNum();
    int64_t reduceAxes[] = {dimNum - 3, dimNum - 2, dimNum - 1};
    aclIntArray* axes = executor->AllocIntArray(reduceAxes, 3);

    auto reduceMeanResult = l0op::ReduceMean(self, axes, true, executor);
    CHECK_RET(reduceMeanResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用viewCopy将ReduceMean的结果拷贝到out上
    auto viewCopyResult = l0op::ViewCopy(reduceMeanResult, out, executor);
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

// InputSize不为[1,1,1]
static aclnnStatus DoAdaptiveAvgPool3D(
    const aclTensor* self, const aclIntArray* outputSize, aclTensor* out, aclOpExecutor* executor)
{
    auto inputReshape = self;
    if(Ops::NN::AclnnUtil::IsRegbase()){
 	         auto pool3dResult950 = l0op::AdaptiveAvgPool3d(self, outputSize, executor);
             CHECK_RET(pool3dResult950 != nullptr, ACLNN_ERR_INNER_NULLPTR);
 	         auto viewCopyResult = l0op::ViewCopy(pool3dResult950, out, executor);
 	         CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
 	         return ACLNN_SUCCESS;
 	}else {
        // 将CDHW格式reshape为1CDHW
        if (self->GetViewShape().GetDimNum() == cdhwShapeSize) {
            op::Shape inputShape = self->GetViewShape();
            std::vector<int64_t> valueShape(ncdhwShapeSize);
            valueShape[0] = 1;
            for (int64_t i = 1; i < ncdhwShapeSize; i++) {
                valueShape[i] = inputShape.GetDim(i - 1);
            }
            auto reshapeShape = executor->AllocIntArray(valueShape.data(), ncdhwShapeSize);
            CHECK_RET(reshapeShape != nullptr, ACLNN_ERR_INNER_NULLPTR);
            inputReshape = l0op::Reshape(self, reshapeShape, executor);
        }
        CHECK_RET(inputReshape != nullptr, ACLNN_ERR_INNER_NULLPTR);
        // 将C维度转置到最后
        std::vector<int64_t> valuePerm{INDEX_DIM0, INDEX_DIM2, INDEX_DIM3, INDEX_DIM4, INDEX_DIM1};
        auto tranPerm = executor->AllocIntArray(valuePerm.data(), ncdhwShapeSize);
        CHECK_RET(tranPerm != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto inputReshapeTran = l0op::Transpose(inputReshape, tranPerm, executor);
        CHECK_RET(inputReshapeTran != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto pool3dResult = l0op::AdaptiveAvgPool3d(inputReshapeTran, outputSize, executor);
        CHECK_RET(pool3dResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        // 将C维度转置到原位置
        std::vector<int64_t> valuePermRes{INDEX_DIM0, INDEX_DIM4, INDEX_DIM1, INDEX_DIM2, INDEX_DIM3};
        auto resPerm = executor->AllocIntArray(valuePermRes.data(), ncdhwShapeSize);
        CHECK_RET(resPerm != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto resTran = l0op::Transpose(pool3dResult, resPerm, executor);
        CHECK_RET(resTran != nullptr, ACLNN_ERR_INNER_NULLPTR);
        // 将1CDHW格式reshape回CDHW
        auto resTranReshape = resTran;
        if (self->GetViewShape().GetDimNum() == cdhwShapeSize) {
            auto outShapeVector = op::ToShapeVector(out->GetViewShape());
            aclIntArray* outShapeArray = executor->AllocIntArray(outShapeVector.data(), outShapeVector.size());
            CHECK_RET(outShapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
            resTranReshape = l0op::Reshape(resTran, outShapeArray, executor);
        }
        CHECK_RET(resTranReshape != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyResult = l0op::ViewCopy(resTranReshape, out, executor);
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    }
}

static aclnnStatus SelectAdaptiveAvgPool3D(
    const aclTensor* self, const aclIntArray* outputSize, aclTensor* out, aclOpExecutor* executor)
{
    int64_t dValue = (*outputSize)[0];
    int64_t hValue = (*outputSize)[1];
    int64_t wValue = (*outputSize)[INDEX_W];
    if (dValue == 1 && hValue == 1 && wValue == 1) {
        return DoReduceMean(self, out, executor);
    }
    return DoAdaptiveAvgPool3D(self, outputSize, out, executor);
}

aclnnStatus aclnnAdaptiveAvgPool3dGetWorkspaceSize(
    const aclTensor* self, const aclIntArray* outputSize, aclTensor* out, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnAdaptiveAvgPool3d, DFX_IN(self, outputSize), DFX_OUT(out));
    // 固定写法，参数检查
    auto ret = CheckParams(self, outputSize, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (self->IsEmpty()) {
        *workspaceSize = 0UL;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    ret = SelectAdaptiveAvgPool3D(selfContiguous, outputSize, out, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAdaptiveAvgPool3d(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAdaptiveAvgPool3d);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
