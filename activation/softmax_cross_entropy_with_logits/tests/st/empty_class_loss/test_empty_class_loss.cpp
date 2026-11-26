/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>

#include "acl/acl.h"
#include "aclnnop/aclnn_softmax_cross_entropy_with_logits.h"

namespace {
void Check(int status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed: %d\n", operation, status);
        throw std::runtime_error(operation);
    }
}

using DeviceBuffer = std::unique_ptr<void, decltype(&aclrtFree)>;
using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

DeviceBuffer Allocate(size_t size)
{
    void* address = nullptr;
    Check(aclrtMalloc(&address, size, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    return DeviceBuffer(address, aclrtFree);
}

Tensor MakeTensor(const int64_t* shape, const int64_t* strides, size_t rank, int64_t offset,
                  const int64_t* storageShape, void* address)
{
    Tensor tensor(aclCreateTensor(shape, rank, ACL_FLOAT, strides, offset, ACL_FORMAT_ND, storageShape, rank, address),
                  aclDestroyTensor);
    if (!tensor) {
        throw std::runtime_error("aclCreateTensor");
    }
    return tensor;
}

void TestStridedLossForEmptyClassDimension(aclrtStream stream)
{
    constexpr int64_t batch = 4;
    constexpr int64_t lossStride = 2;
    constexpr int64_t lossOffset = 1;
    constexpr int64_t lossStorageSize = 10;
    constexpr float sentinel = 8.0f;
    const int64_t emptyShape[] = {batch, 0};
    const int64_t emptyStrides[] = {0, 1};

    std::array<float, lossStorageSize> lossHost;
    lossHost.fill(sentinel);
    auto lossBuffer = Allocate(sizeof(lossHost));
    Check(aclrtMemcpy(lossBuffer.get(), sizeof(lossHost), lossHost.data(), sizeof(lossHost), ACL_MEMCPY_HOST_TO_DEVICE),
          "initialize loss");
    auto loss = MakeTensor(&batch, &lossStride, 1, lossOffset, &lossStorageSize, lossBuffer.get());

    auto emptyInputBuffer = Allocate(sizeof(float));
    auto features = MakeTensor(emptyShape, emptyStrides, 2, 0, emptyShape, emptyInputBuffer.get());
    auto labels = MakeTensor(emptyShape, emptyStrides, 2, 0, emptyShape, emptyInputBuffer.get());

    // The logical [4, 0] output has no elements; even its dummy storage must not be written.
    auto backpropBuffer = Allocate(sizeof(float));
    Check(aclrtMemcpy(backpropBuffer.get(), sizeof(sentinel), &sentinel, sizeof(sentinel), ACL_MEMCPY_HOST_TO_DEVICE),
          "initialize backprop sentinel");
    auto backprop = MakeTensor(emptyShape, emptyStrides, 2, 0, emptyShape, backpropBuffer.get());

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize(features.get(), labels.get(), loss.get(), backprop.get(),
                                                             &workspaceSize, &executor),
          "GetWorkspaceSize");
    auto workspace = workspaceSize == 0 ? DeviceBuffer(nullptr, aclrtFree) : Allocate(workspaceSize);
    Check(aclnnSoftmaxCrossEntropyWithLogits(workspace.get(), workspaceSize, executor, stream), "execute");
    Check(aclrtSynchronizeStream(stream), "synchronize stream");

    Check(aclrtMemcpy(lossHost.data(), sizeof(lossHost), lossBuffer.get(), sizeof(lossHost), ACL_MEMCPY_DEVICE_TO_HOST),
          "read loss storage");
    const std::array<float, lossStorageSize> expected = {sentinel, 0.0f,     sentinel, 0.0f,     sentinel,
                                                         0.0f,     sentinel, 0.0f,     sentinel, sentinel};
    for (size_t i = 0; i < lossHost.size(); ++i) {
        if (lossHost[i] != expected[i]) {
            std::fprintf(stderr, "loss storage[%zu]: expected %g, got %g\n", i, expected[i], lossHost[i]);
            throw std::runtime_error("unexpected loss contents");
        }
    }

    float backpropHost = 0;
    Check(aclrtMemcpy(&backpropHost, sizeof(backpropHost), backpropBuffer.get(), sizeof(backpropHost),
                      ACL_MEMCPY_DEVICE_TO_HOST),
          "read backprop sentinel");
    if (backpropHost != sentinel) {
        throw std::runtime_error("empty backprop storage was modified");
    }
}
} // namespace

int main()
{
    constexpr int deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    int result = 0;
    try {
        Check(aclInit(nullptr), "aclInit");
        initialized = true;
        Check(aclrtSetDevice(deviceId), "aclrtSetDevice");
        deviceSet = true;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        TestStridedLossForEmptyClassDimension(stream);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Empty class loss regression: %s\n", error.what());
        result = 1;
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    if (deviceSet) {
        aclrtResetDevice(deviceId);
    }
    if (initialized) {
        aclFinalize();
    }
    return result;
}
