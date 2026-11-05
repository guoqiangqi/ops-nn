/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn_batch_norm_reduce.h"

namespace {
constexpr float kSentinel = -12345.0F;

void Check(int code, const char* operation)
{
    if (code != 0) {
        std::printf("%s failed: %d\n", operation, code);
        throw std::runtime_error(operation);
    }
}

int64_t Elements(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

struct Tensor {
    void* device = nullptr;
    aclTensor* tensor = nullptr;
    std::vector<float> storage;

    Tensor() = default;
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    ~Tensor()
    {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
        if (device != nullptr) {
            aclrtFree(device);
        }
    }

    void Create(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides, int64_t offset,
                const std::vector<int64_t>& storageShape, aclFormat format)
    {
        const size_t bytes = std::max<size_t>(storage.size(), 1) * sizeof(float);
        Check(aclrtMalloc(&device, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        if (!storage.empty()) {
            Check(aclrtMemcpy(device, bytes, storage.data(), storage.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE),
                  "copy input");
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), offset, format,
                                 storageShape.data(), storageShape.size(), device);
        if (tensor == nullptr) {
            throw std::runtime_error("aclCreateTensor");
        }
    }

    void Read()
    {
        Check(aclrtMemcpy(storage.data(), storage.size() * sizeof(float), device, storage.size() * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              "copy output storage");
    }
};

struct Workspace {
    void* device = nullptr;
    ~Workspace()
    {
        if (device != nullptr) {
            aclrtFree(device);
        }
    }
};

void RunCase(const char* name, aclrtStream stream, const std::vector<int64_t>& shape, int64_t sumStride,
             int64_t sumOffset, int64_t squareStride, int64_t squareOffset, bool stridedInput = false)
{
    const int64_t channels = shape[1];
    auto storageShape = shape;
    if (stridedInput) {
        storageShape[3] = 2 * shape[3] + 1;
    }
    const int64_t inputOffset = stridedInput ? 1 : 0;
    const std::vector<int64_t> inputStrides = {storageShape[1] * storageShape[2] * storageShape[3],
                                               storageShape[2] * storageShape[3], storageShape[3],
                                               stridedInput ? 2 : 1};
    Tensor input;
    input.storage.assign(Elements(storageShape), kSentinel);
    for (int64_t n = 0; n < shape[0]; ++n) {
        for (int64_t c = 0; c < channels; ++c) {
            for (int64_t h = 0; h < shape[2]; ++h) {
                for (int64_t w = 0; w < shape[3]; ++w) {
                    const int64_t index = inputOffset + n * inputStrides[0] + c * inputStrides[1] +
                                          h * inputStrides[2] + w * inputStrides[3];
                    input.storage[index] = static_cast<float>(c + 1);
                }
            }
        }
    }
    input.Create(shape, inputStrides, inputOffset, storageShape, ACL_FORMAT_NCHW);

    Tensor sum;
    Tensor square;
    const int64_t sumCapacity = sumOffset + std::max<int64_t>(channels, 1) * sumStride + 4;
    const int64_t squareCapacity = squareOffset + std::max<int64_t>(channels, 1) * squareStride + 4;
    sum.storage.assign(sumCapacity, kSentinel);
    square.storage.assign(squareCapacity, kSentinel);
    sum.Create({channels}, {sumStride}, sumOffset, {sumCapacity}, ACL_FORMAT_ND);
    square.Create({channels}, {squareStride}, squareOffset, {squareCapacity}, ACL_FORMAT_ND);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnBatchNormReduceGetWorkspaceSize(input.tensor, sum.tensor, square.tensor, &workspaceSize, &executor),
          "aclnnBatchNormReduceGetWorkspaceSize");
    Workspace workspace;
    if (workspaceSize != 0) {
        Check(aclrtMalloc(&workspace.device, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "allocate workspace");
    }
    Check(aclnnBatchNormReduce(workspace.device, workspaceSize, executor, stream), "aclnnBatchNormReduce");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    sum.Read();
    square.Read();

    // Check the entire allocation, including gaps, prefix and suffix sentinels.
    // Small integer inputs keep the expected reduction exactly representable.
    const int64_t reduceSize = shape[0] * shape[2] * shape[3];
    std::vector<float> expectedSum(sumCapacity, kSentinel);
    std::vector<float> expectedSquare(squareCapacity, kSentinel);
    for (int64_t c = 0; c < channels; ++c) {
        expectedSum[sumOffset + c * sumStride] = static_cast<float>(reduceSize * (c + 1));
        expectedSquare[squareOffset + c * squareStride] = static_cast<float>(reduceSize * (c + 1) * (c + 1));
    }
    if (sum.storage != expectedSum || square.storage != expectedSquare) {
        std::printf("FAIL %s: output or untouched storage differs\n", name);
        throw std::runtime_error("output storage mismatch");
    }
    std::printf("PASS %s\n", name);
}
} // namespace

int main()
{
    aclrtStream stream = nullptr;
    int result = 0;
    try {
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(0), "aclrtSetDevice");
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        RunCase("sum_strided", stream, {2, 5, 3, 4}, 2, 0, 1, 0);
        RunCase("square_strided", stream, {2, 5, 3, 4}, 1, 0, 3, 0);
        RunCase("both_strided_with_offsets", stream, {2, 5, 3, 4}, 2, 1, 3, 2);
        RunCase("strided_input_and_outputs", stream, {2, 5, 3, 4}, 2, 1, 3, 2, true);
        RunCase("empty_reduce_strided_outputs", stream, {0, 5, 3, 4}, 2, 1, 3, 2);
        RunCase("empty_channel_preserves_storage", stream, {2, 0, 3, 4}, 2, 1, 3, 2);
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        result = 1;
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(0);
    aclFinalize();
    return result;
}
