/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fallback_opapi_stub.h"

#include <initializer_list>
#include <utility>

#include "aclnn/acl_meta.h"
#include "matmul/quant_batch_matmul_v4/op_host/op_api/aclnn_quant_matmul_v5.h"
#include "matmul/weight_quant_batch_matmul_v2/op_host/op_api/aclnn_weight_quant_batch_matmul_v2.h"
#include "matmul/weight_quant_batch_matmul_v2/op_host/op_api/aclnn_weight_quant_batch_matmul_v3.h"

struct aclTensor {
    fallback_opapi_stub::TensorInfo info;
};

namespace fallback_opapi_stub {
namespace {
CallRecord g_record;
int g_executeStatus = 0;
aclOpExecutor* const g_executor = reinterpret_cast<aclOpExecutor*>(0x1234);

TensorInfo GetTensorInfo(const aclTensor* tensor)
{
    return tensor == nullptr ? TensorInfo{} : tensor->info;
}

void SetTensors(std::initializer_list<std::pair<const char*, const aclTensor*>> tensors)
{
    for (const auto& [name, tensor] : tensors) {
        g_record.tensors[name] = GetTensorInfo(tensor);
    }
}

aclnnStatus FinishWorkspaceCall(uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (workspaceSize != nullptr) {
        *workspaceSize = 0;
    }
    if (executor != nullptr) {
        *executor = g_executor;
    }
    return 0;
}

aclnnStatus RecordExecute(void* workspace, uint64_t workspaceSize, aclOpExecutor*, aclrtStream stream)
{
    g_record.workspace = workspace;
    g_record.workspaceSize = workspaceSize;
    g_record.stream = stream;
    return g_executeStatus;
}
} // namespace

void Reset()
{
    g_record = {};
    g_executeStatus = 0;
}

void SetExecuteStatus(int status)
{
    g_executeStatus = status;
}

CallRecord GetCallRecord()
{
    return g_record;
}
} // namespace fallback_opapi_stub

extern "C" {

void ResetCacheThreadLocal()
{}

aclTensor* aclCreateTensor(const int64_t* viewDims, uint64_t viewDimsNum, aclDataType, const int64_t* stride,
                           int64_t, aclFormat, const int64_t*, uint64_t, void* tensorData)
{
    auto* tensor = new aclTensor;
    tensor->info.data = tensorData;
    if (viewDims != nullptr) {
        tensor->info.viewDims.assign(viewDims, viewDims + viewDimsNum);
    }
    if (stride != nullptr) {
        tensor->info.strides.assign(stride, stride + viewDimsNum);
    }
    ++fallback_opapi_stub::g_record.createCount;
    return tensor;
}

aclnnStatus aclDestroyTensor(const aclTensor* tensor)
{
    if (tensor != nullptr) {
        delete tensor;
        ++fallback_opapi_stub::g_record.destroyCount;
    }
    return 0;
}

aclnnStatus aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, const aclTensor* antiquantScale,
    const aclTensor* antiquantOffsetOptional, const aclTensor* quantScaleOptional, const aclTensor* quantOffsetOptional,
    const aclTensor* biasOptional, int antiquantGroupSize, const aclTensor* y, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    using namespace fallback_opapi_stub;
    g_record.api = "aclnnWeightQuantBatchMatmulV2";
    SetTensors({{"x", x}, {"weight", weight}, {"antiquantScale", antiquantScale},
                {"antiquantOffset", antiquantOffsetOptional}, {"quantScale", quantScaleOptional},
                {"quantOffset", quantOffsetOptional}, {"bias", biasOptional}, {"y", y}});
    g_record.intArgs["antiquantGroupSize"] = antiquantGroupSize;
    return FinishWorkspaceCall(workspaceSize, executor);
}

aclnnStatus aclnnWeightQuantBatchMatmulV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream)
{
    return fallback_opapi_stub::RecordExecute(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnWeightQuantBatchMatmulV3GetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, const aclTensor* antiquantScale,
    const aclTensor* antiquantOffsetOptional, const aclTensor* quantScaleOptional, const aclTensor* quantOffsetOptional,
    const aclTensor* biasOptional, int antiquantGroupSize, int innerPrecise, const aclTensor* y,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    using namespace fallback_opapi_stub;
    g_record.api = "aclnnWeightQuantBatchMatmulV3";
    SetTensors({{"x", x}, {"weight", weight}, {"antiquantScale", antiquantScale},
                {"antiquantOffset", antiquantOffsetOptional}, {"quantScale", quantScaleOptional},
                {"quantOffset", quantOffsetOptional}, {"bias", biasOptional}, {"y", y}});
    g_record.intArgs["antiquantGroupSize"] = antiquantGroupSize;
    g_record.intArgs["innerPrecise"] = innerPrecise;
    return FinishWorkspaceCall(workspaceSize, executor);
}

aclnnStatus aclnnWeightQuantBatchMatmulV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream)
{
    return fallback_opapi_stub::RecordExecute(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnQuantMatmulV5GetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale, const aclTensor* x2Scale,
    const aclTensor* yScale, const aclTensor* x1Offset, const aclTensor* x2Offset, const aclTensor* yOffset,
    const aclTensor* bias, bool transposeX1, bool transposeX2, int64_t groupSize, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    using namespace fallback_opapi_stub;
    g_record.api = "aclnnQuantMatmulV5";
    SetTensors({{"x1", x1}, {"x2", x2}, {"x1Scale", x1Scale}, {"x2Scale", x2Scale}, {"yScale", yScale},
                {"x1Offset", x1Offset}, {"x2Offset", x2Offset}, {"yOffset", yOffset}, {"bias", bias}, {"out", out}});
    g_record.boolArgs["transposeX1"] = transposeX1;
    g_record.boolArgs["transposeX2"] = transposeX2;
    g_record.intArgs["groupSize"] = groupSize;
    return FinishWorkspaceCall(workspaceSize, executor);
}

aclnnStatus aclnnQuantMatmulV5(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return fallback_opapi_stub::RecordExecute(workspace, workspaceSize, executor, stream);
}

} // extern "C"
