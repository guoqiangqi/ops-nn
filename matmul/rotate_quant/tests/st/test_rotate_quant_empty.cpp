/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Run against the built opapi library on an Atlas A2/A3 device.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "../../op_api/aclnn_rotate_quant.h"

namespace {
void Check(int status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct DeviceMemory {
    void* ptr = nullptr;
    explicit DeviceMemory(size_t bytes)
    {
        Check(aclrtMalloc(&ptr, std::max(bytes, size_t(1)), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }
    ~DeviceMemory() { if (ptr != nullptr) { aclrtFree(ptr); } }
    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;
};

using TensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
TensorPtr Tensor(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides,
                 aclDataType dtype, void* data, int64_t offset = 0,
                 const std::vector<int64_t>& storage = {})
{
    const auto& storageShape = storage.empty() ? shape : storage;
    auto* tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), offset,
                                  ACL_FORMAT_ND, storageShape.data(), storageShape.size(), data);
    if (tensor == nullptr) { throw std::runtime_error("aclCreateTensor failed"); }
    return TensorPtr(tensor, aclDestroyTensor);
}

void RunCase(aclrtStream stream, aclDataType inputType, aclDataType outputType,
             int64_t rows, int64_t columns, int64_t stride, int64_t offset)
{
    constexpr float CANARY = 1.0e30f;
    const int64_t storageSize = std::max(int64_t(1), offset + rows * stride + 1);
    std::vector<float> scaleHost(storageSize, CANARY);
    DeviceMemory xData(1), yData(1), rotationData(64 * 64 * sizeof(uint16_t));
    DeviceMemory scaleData(scaleHost.size() * sizeof(float));
    Check(aclrtMemset(rotationData.ptr, 64 * 64 * sizeof(uint16_t), 0, 64 * 64 * sizeof(uint16_t)),
          "initialize rotation");
    Check(aclrtMemcpy(scaleData.ptr, scaleHost.size() * sizeof(float), scaleHost.data(),
                      scaleHost.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "prefill scaleOut");
    auto x = Tensor({rows, columns}, {columns, 1}, inputType, xData.ptr);
    auto rotation = Tensor({64, 64}, {64, 1}, inputType, rotationData.ptr);
    const int64_t outColumns = outputType == ACL_INT32 ? columns / 8 : columns;
    auto y = Tensor({rows, outColumns}, {outColumns, 1}, outputType, yData.ptr);
    auto scale = Tensor({rows}, {stride}, ACL_FLOAT, scaleData.ptr, offset, {storageSize});
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnRotateQuantGetWorkspaceSize(x.get(), rotation.get(), nullptr, -1, nullptr, 0, 0.0, false,
                                           y.get(), scale.get(), &workspaceSize, &executor), "GetWorkspaceSize");
    DeviceMemory workspace(workspaceSize);
    Check(aclnnRotateQuant(workspaceSize == 0 ? nullptr : workspace.ptr, workspaceSize, executor, stream),
          "aclnnRotateQuant");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    Check(aclrtMemcpy(scaleHost.data(), scaleHost.size() * sizeof(float), scaleData.ptr,
                      scaleHost.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "read scaleOut");
    for (int64_t i = 0; i < storageSize; ++i) {
        const bool isOutput = i >= offset && (i - offset) % stride == 0 && (i - offset) / stride < rows;
        const float expected = isOutput ? 0.0f : CANARY;
        if (scaleHost[i] != expected) {
            throw std::runtime_error("scaleOut or guard mismatch at storage index " + std::to_string(i));
        }
    }
    std::cout << "PASS input=" << inputType << " output=" << outputType << " x=(" << rows << ","
              << columns << ") stride=" << stride << " offset=" << offset
              << " workspace=" << workspaceSize << std::endl;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <idle A2/A3 device id>" << std::endl;
        return 1;
    }
    int device = 0;
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    int result = 0;
    try {
        device = std::stoi(argv[1]);
        Check(aclInit(nullptr), "aclInit");
        initialized = true;
        Check(aclrtSetDevice(device), "aclrtSetDevice");
        deviceSet = true;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        for (auto inputType : {ACL_FLOAT16, ACL_BF16}) {
            for (auto outputType : {ACL_INT8, ACL_INT32}) {
                RunCase(stream, inputType, outputType, 4, 0, 1, 0);
                RunCase(stream, inputType, outputType, 4, 0, 2, 1);
                RunCase(stream, inputType, outputType, 0, 128, 1, 0);
                RunCase(stream, inputType, outputType, 0, 0, 1, 0);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        result = 1;
    }
    if (stream != nullptr) { aclrtDestroyStream(stream); }
    if (deviceSet) { aclrtResetDevice(device); }
    if (initialized) { aclFinalize(); }
    return result;
}
