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
static const int64_t OUTPUT_SIZE_NONE = 0;
static const int64_t OUTPUT_SIZE_ONE = 1;
static const int64_t OUTPUT_SIZE_THREE = 3;
static const int64_t DHW_DIMS = 3;
static const int64_t outputSizeLimit = 3;
static const std::initializer_list<op::DataType> dtypeSupportList310P = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};
static const std::initializer_list<op::DataType> dtypeSupportListOrigin = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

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
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Self dims %zu should be in 4 or 5.", inputDimNum);
        return false;
    }
    if (inputDimNum != outputDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Out dims %zu should equal to self dims %zu.", outputDimNum, inputDimNum);
        return false;
    }

    for (size_t i = 0; i < inputDimNum; i++) {
        if (inputShape.GetDim(i) <= 0) {
            OP_LOGE(
                ACLNN_ERR_PARAM_INVALID, "self'dims is invalid, self No.[%lu] dim is not bigger than [%d].", i + 1, 0);
            return false;
        }
    }

    size_t offset = outputDimNum - outputSizeLimit;
    for (size_t i = 0; i < offset; i++) {
        if (inputShape.GetDim(i) != outputShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Out dims No.[%lu] must match self dims.", i + 1);
            return false;
        }
    }
    for (size_t i = offset; i < outputDimNum; i++) {
        if (outputShape.GetDim(i) <= 0) {
            OP_LOGE(
                ACLNN_ERR_PARAM_INVALID, "Out dims is invalid, out No.[%lu] dim is not bigger than [%d].",
                i + 1, 0);
            return false;
        }
    }
    return true;
}

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    // wxw 应该是包含的，不用改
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
    OP_CHECK_DTYPE_NOT_SUPPORT(self, dtypeSupportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, dtypeSupportList, return false);
    // 检查out和self数据类型是否一致
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return false);
    return true;
}

// 校验输入输出格式
static bool CheckFormat(const aclTensor* self, const aclTensor* out)
{
    // wxw 是否要加具体的format判断
    if (self->GetStorageFormat() != out->GetStorageFormat()) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Format of input and out should be equal, input [%s], out [%s].",
            op::ToString(self->GetStorageFormat()).GetString(), op::ToString(out->GetStorageFormat()).GetString());
        return false;
    }

    // 如果输入格式是私有格式，记录日志，直接报错
    if (op::IsPrivateFormat(self->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format don't support private format.");
        return false;
    }
    return true;
}

static bool CheckOutShape(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out)
{
    uint64_t size = outputSize->Size();
    // 校验outputSize长度的合法性（仅允许0/1/3）
    if (Ops::NN::AclnnUtil::IsRegbase() &&
         size != static_cast<uint64_t>(OUTPUT_SIZE_NONE) && size != static_cast<uint64_t>(OUTPUT_SIZE_ONE) && size != static_cast<uint64_t>(OUTPUT_SIZE_THREE)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "outputSize length should be 0, 1 or 3.");
            return false;
    } else if (!Ops::NN::AclnnUtil::IsRegbase() && size != static_cast<uint64_t>(OUTPUT_SIZE_THREE)) {
            // 非Regbase模式下仍保持原有规则：仅允许长度3
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "outputSize length should be 3.");
            return false;
    }
    auto selfShape = self->GetViewShape();
    auto outputShape = out->GetViewShape();
    size_t outputDimNum = outputShape.GetDimNum();
    size_t offset = outputDimNum == static_cast<size_t>(cdhwShapeSize) ? 1UL : 2UL;
    // 第一步：校验batch/channel维度（前offset个维度）必须与输入一致
    for (size_t i = 0; i < offset; ++i) {
        if (selfShape.GetDim(i) != outputShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The [%lu] dim of outShape value should match the selfShape's.", i);
            return false;
        }
    }

    // 第二步：根据outputSize的长度，分别校验3D池化维度（D/H/W）
    size_t poolDimCount = 3; // AdaptiveAvgPool3d固定处理3个维度：D/H/W
    if (size == static_cast<uint64_t>(OUTPUT_SIZE_NONE)) {
        // 参考PyTorch：outputSize=None时，输出3D维度必须与输入完全一致
        for (size_t i = 0; i < poolDimCount; ++i) {
            size_t selfDimIdx = i + offset;
            size_t outDimIdx = i + offset;
            if (selfShape.GetDim(selfDimIdx) != outputShape.GetDim(outDimIdx)) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                        "When outputSize is None, outShape's [%lu] dim (D/H/W) should match selfShape's [%lu] dim, but got %lu vs %lu.",
                        outDimIdx, selfDimIdx, outputShape.GetDim(outDimIdx), selfShape.GetDim(selfDimIdx));
                return false;
            }
        }
    } else if (size == static_cast<uint64_t>(OUTPUT_SIZE_ONE)) {
        // 参考PyTorch：outputSize长度为1时，3D维度都等于该值且>0
        if ((*outputSize)[0] <= 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "outputSize value should be greater than 0, but got %d.", (*outputSize)[0]);
            return false;
        }
        for (size_t i = 0; i < poolDimCount; ++i) {
            size_t outDimIdx = i + offset;
            if (outputShape.GetDim(outDimIdx) != static_cast<size_t>((*outputSize)[0])) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                        "When outputSize length is 1, outShape's [%lu] dim (D/H/W) should be %d, but got %lu.",
                        outDimIdx, (*outputSize)[0], outputShape.GetDim(outDimIdx));
                return false;
            }
        }
    } else if (size == static_cast<uint64_t>(OUTPUT_SIZE_THREE)) {
        // 原有逻辑：3个维度分别匹配且>0
        for (size_t i = 0; i < poolDimCount; ++i) {
            size_t outDimIdx = i + offset;
            if ((*outputSize)[i] <= 0 || outputShape.GetDim(outDimIdx) != static_cast<size_t>((*outputSize)[i])) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                        "outShape's [%lu] dim should match outputSize[%lu] (%d) and greater than 0, but got %lu.",
                        outDimIdx, i, (*outputSize)[i], outputShape.GetDim(outDimIdx));
                return false;
            }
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
    auto selfShape = self->GetViewShape();
    size_t outputDimNum = out->GetViewShape().GetDimNum();
    size_t offset = outputDimNum == static_cast<size_t>(cdhwShapeSize) ? 1UL : 2UL;
    int64_t dValue = (*outputSize)[0];
    int64_t hValue = (*outputSize)[1];
    int64_t wValue = (*outputSize)[2];

    // if inputShape == inputShape, self -> out,maxpool 窗口大小不变
    // if(dValue == selfShape.GetDim(offset + 0) && hValue == selfShape.GetDim(offset + 1) && wValue == selfShape.GetDim(offset + 2)){
    //     auto viewCopyResult = l0op::ViewCopy(self, out, executor);
    //     CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    //     return ACLNN_SUCCESS;
    // }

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
    // wxw 空Tensor处理
    if (self->IsEmpty()) {
        *workspaceSize = 0UL;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // outputSize -> outputSize3
    uint64_t size = outputSize->Size();
    size_t outputDimNum = out->GetViewShape().GetDimNum();
    size_t offset = outputDimNum == static_cast<size_t>(cdhwShapeSize) ? 1UL : 2UL;
    if (Ops::NN::AclnnUtil::IsRegbase() && size != OUTPUT_SIZE_THREE) {
        auto selfShape = self->GetViewShape();
        int64_t  outputD = 1;
        int64_t  outputH = 1;
        int64_t  outputW = 1;
        if (size == static_cast<uint64_t>(OUTPUT_SIZE_NONE)) {
            outputD = selfShape.GetDim(offset + 0);
            outputH = selfShape.GetDim(offset + 1);
            outputW = selfShape.GetDim(offset + 2);
        } else if (size == static_cast<uint64_t>(OUTPUT_SIZE_ONE)) {
            // 1维情况：d/h/w统一为outputSize[0]
            outputD = outputH = outputW = (*outputSize)[0];
        }
        FVector<int64_t> outputSizeData{outputD, outputH, outputW};
        aclIntArray* outputSize3 = uniqueExecutor->AllocIntArray(outputSizeData.data(), DHW_DIMS);
        ret = SelectAdaptiveAvgPool3D(selfContiguous, outputSize3, out, uniqueExecutor.get());
    } else {
        ret = SelectAdaptiveAvgPool3D(selfContiguous, outputSize, out, uniqueExecutor.get());
    }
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