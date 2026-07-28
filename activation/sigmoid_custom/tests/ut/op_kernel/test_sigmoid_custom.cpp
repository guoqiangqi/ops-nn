/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../op_kernel/sigmoid_custom.cpp"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "aclnn_sigmoid_custom.h"

constexpr uint32_t BUF_SIZE = 1024;

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto dim : shape) {
        shapeSize *= dim;
    }
    return shapeSize;
}

int32_t ReadFile(const std::string &filePath, size_t &fileSize, void *buffer, size_t bufSize)
{
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        return -1;
    }
    file.seekg(0, std::ios::end);
    fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    if (fileSize > bufSize) {
        return -1;
    }
    file.read(static_cast<char *>(buffer), fileSize);
    file.close();
    return 0;
}

int32_t WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    std::ofstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        return -1;
    }
    file.write(static_cast<const char *>(buffer), size);
    file.close();
    return 0;
}

int RunKernelTest(const std::string &caseName, const std::vector<int64_t> &shape, aclDataType dtype,
                  int32_t deviceId = 0)
{
    std::cout << "Testcase: " << caseName << " start ======" << std::endl;

    int64_t elementCount = GetShapeSize(shape);
    size_t typeSize = (dtype == ACL_FLOAT) ? sizeof(float) : sizeof(uint16_t);
    size_t dataSize = elementCount * typeSize;

    std::string srcFile = "./sigmoid_custom_data/input_" + caseName + ".bin";
    std::string dstFile = "./sigmoid_custom_data/output_" + caseName + ".bin";
    std::string goldenFile = "./sigmoid_custom_data/golden_" + caseName + ".bin";

    aclrtStream stream = nullptr;
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);

    uint8_t *xHost = nullptr;
    uint8_t *xDevice = nullptr;
    aclrtMallocHost((void **)(&xHost), dataSize);
    aclrtMalloc((void **)&xDevice, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);

    size_t readSize = 0;
    ReadFile(srcFile, readSize, xHost, dataSize);
    aclrtMemcpy(xDevice, dataSize, xHost, dataSize, ACL_MEMCPY_HOST_TO_DEVICE);

    uint8_t *yHost = nullptr;
    uint8_t *yDevice = nullptr;
    aclrtMallocHost((void **)(&yHost), dataSize);
    aclrtMalloc((void **)&yDevice, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);

    aclTensor *xTensor = aclCreateTensor(shape.data(), shape.size(), dtype, nullptr, 0,
                                          ACL_FORMAT_ND, shape.data(), shape.size(), xDevice);
    aclTensor *yTensor = aclCreateTensor(shape.data(), shape.size(), dtype, nullptr, 0,
                                          ACL_FORMAT_ND, shape.data(), shape.size(), yDevice);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto ret = aclnnSigmoidCustomGetWorkspaceSize(xTensor, yTensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclnnSigmoidCustomGetWorkspaceSize failed: " << ret << std::endl;
        return -1;
    }

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnSigmoidCustom(workspace, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    aclrtMemcpy(yHost, dataSize, yDevice, dataSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(dstFile, yHost, dataSize);

    aclrtFree(xDevice);
    aclrtFree(yDevice);
    aclrtFreeHost(xHost);
    aclrtFreeHost(yHost);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);

    std::cout << "Testcase: " << caseName << " done ======" << std::endl;
    return 0;
}

int main(int32_t argc, char *argv[])
{
    aclInit(nullptr);
    RunKernelTest("fp32_8x2048", {8, 2048}, ACL_FLOAT);
    RunKernelTest("fp16_4x1024", {4, 1024}, ACL_FLOAT16);
    aclFinalize();
    return 0;
}
