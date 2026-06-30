/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file main.cpp
 * @brief aclnn invocation of SoftmaxCrossEntropyWithLogits (features, labels) -> (loss, backprop).
 *        Reads ./input/{features,labels}.bin, writes ./output/npu_{loss,backprop}.bin.
 *        This example uses float16 shape [4096, 1024].
 */
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <fcntl.h>

#include "acl/acl.h"
#include "aclnnop/aclnn_softmax_cross_entropy_with_logits.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)     \
    do {                            \
        printf(message, ##__VA_ARGS__); \
    } while (0)

bool ReadFile(const std::string &filePath, size_t fileSize, void *buffer, size_t bufferSize)
{
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        printf("[ERROR] open file failed: %s\n", filePath.c_str());
        return false;
    }
    std::filebuf *buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size == 0 || size > bufferSize) {
        printf("[ERROR] bad file size for %s\n", filePath.c_str());
        file.close();
        return false;
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
    file.close();
    return true;
}

bool WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWRITE);
    if (fd < 0) {
        printf("[ERROR] open file for write failed: %s\n", filePath.c_str());
        return false;
    }
    auto writeSize = write(fd, buffer, size);
    (void)close(fd);
    return writeSize == static_cast<ssize_t>(size);
}

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t s = 1;
    for (auto i : shape) {
        s *= i;
    }
    return s;
}

int Init(int32_t deviceId, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // [N, C] inputs; loss is [N], backprop is [N, C]. float16 shape [4096, 1024] in this example.
    const int64_t N = 4096;
    const int64_t C = 1024;
    std::vector<int64_t> featuresShape = {N, C};
    std::vector<int64_t> labelsShape = {N, C};
    std::vector<int64_t> lossShape = {N};
    std::vector<int64_t> backpropShape = {N, C};

    void *featuresDeviceAddr = nullptr;
    void *labelsDeviceAddr = nullptr;
    void *lossDeviceAddr = nullptr;
    void *backpropDeviceAddr = nullptr;
    aclTensor *features = nullptr;
    aclTensor *labels = nullptr;
    aclTensor *loss = nullptr;
    aclTensor *backprop = nullptr;

    size_t featuresSize = static_cast<size_t>(N * C);
    size_t lossSize = static_cast<size_t>(N);

    std::vector<uint16_t> featuresHost(featuresSize);
    std::vector<uint16_t> labelsHost(featuresSize);
    std::vector<uint16_t> lossHost(lossSize, 0);
    std::vector<uint16_t> backpropHost(featuresSize, 0);

    size_t fileSize = 0;
    ReadFile("../input/features.bin", fileSize, featuresHost.data(), featuresSize * sizeof(uint16_t));
    ReadFile("../input/labels.bin", fileSize, labelsHost.data(), featuresSize * sizeof(uint16_t));

    ret = CreateAclTensor(featuresHost, featuresShape, &featuresDeviceAddr, aclDataType::ACL_FLOAT16, &features);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(labelsHost, labelsShape, &labelsDeviceAddr, aclDataType::ACL_FLOAT16, &labels);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(lossHost, lossShape, &lossDeviceAddr, aclDataType::ACL_FLOAT16, &loss);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(backpropHost, backpropShape, &backpropDeviceAddr, aclDataType::ACL_FLOAT16, &backprop);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor;

    // First phase: query workspace size.
    ret = aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize(features, labels, loss, backprop,
                                                             &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnSoftmaxCrossEntropyWithLogitsGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Second phase: execute.
    ret = aclnnSoftmaxCrossEntropyWithLogits(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSoftmaxCrossEntropyWithLogits failed. ERROR: %d\n", ret);
              return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // Copy results back and dump for verify_result.py.
    auto lossElems = GetShapeSize(lossShape);
    auto bpElems = GetShapeSize(backpropShape);
    std::vector<uint16_t> lossResult(lossElems, 0);
    std::vector<uint16_t> bpResult(bpElems, 0);
    ret = aclrtMemcpy(lossResult.data(), lossResult.size() * sizeof(uint16_t), lossDeviceAddr,
                      lossElems * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy loss failed. ERROR: %d\n", ret); return ret);
    WriteFile("../output/npu_loss.bin", lossResult.data(), lossElems * sizeof(uint16_t));

    ret = aclrtMemcpy(bpResult.data(), bpResult.size() * sizeof(uint16_t), backpropDeviceAddr,
                      bpElems * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy backprop failed. ERROR: %d\n", ret); return ret);
    WriteFile("../output/npu_backprop.bin", bpResult.data(), bpElems * sizeof(uint16_t));

    // Cleanup.
    aclDestroyTensor(features);
    aclDestroyTensor(labels);
    aclDestroyTensor(loss);
    aclDestroyTensor(backprop);
    aclrtFree(featuresDeviceAddr);
    aclrtFree(labelsDeviceAddr);
    aclrtFree(lossDeviceAddr);
    aclrtFree(backpropDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
