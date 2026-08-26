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

struct aclTensor {
    fallback_opapi_stub::TensorInfo info;
};

namespace fallback_opapi_stub {
namespace {
CallRecord g_record;
int g_executeStatus = 0;
char g_executorToken;
aclOpExecutor* const g_executor = reinterpret_cast<aclOpExecutor*>(&g_executorToken);

TensorInfo GetTensorInfo(const aclTensor* tensor)
{
    return tensor == nullptr ? TensorInfo{} : tensor->info;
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

aclnnStatus RecordWorkspaceCall(const char* api, std::initializer_list<NamedTensor> tensors,
                                std::initializer_list<NamedInt> intArgs, std::initializer_list<NamedBool> boolArgs,
                                uint64_t* workspaceSize, aclOpExecutor** executor)
{
    g_record.api = api;
    for (const auto& [name, tensor] : tensors) {
        g_record.tensors[name] = GetTensorInfo(tensor);
    }
    for (const auto& [name, value] : intArgs) {
        g_record.intArgs[name] = value;
    }
    for (const auto& [name, value] : boolArgs) {
        g_record.boolArgs[name] = value;
    }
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

} // extern "C"
