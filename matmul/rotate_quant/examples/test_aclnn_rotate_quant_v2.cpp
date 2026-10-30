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
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_rotate_quant_v2.h"

static void Check(int code, const char* api)
{
    if (code != ACL_SUCCESS) {
        throw std::runtime_error(std::string(api) + " failed, code=" + std::to_string(code));
    }
}

struct Resources {
    int32_t deviceId = 0; // 选择 Ascend950 设备。
    bool aclReady = false;
    bool deviceReady = false;
    aclrtStream stream = nullptr;
    void* workspace = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> buffers;

    ~Resources()
    {
        // 异常退出时也先等待已提交任务结束，再释放其引用的内存。
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        for (auto tensor : tensors) {
            aclDestroyTensor(tensor);
        }
        for (auto buffer : buffers) {
            aclrtFree(buffer);
        }
        if (workspace != nullptr) {
            aclrtFree(workspace);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceReady) {
            aclrtResetDevice(deviceId);
        }
        if (aclReady) {
            aclFinalize();
        }
    }
};

static aclTensor* CreateDeviceTensor(Resources& resources, const std::vector<int64_t>& shape, aclDataType dtype,
                                     const void* hostData, size_t bytes, void** deviceData)
{
    Check(aclrtMalloc(deviceData, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    resources.buffers.push_back(*deviceData);
    Check(aclrtMemcpy(*deviceData, bytes, hostData, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");

    // stride 按逻辑元素计算；Device 存储字节数由调用方按 dtype 显式提供。
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = strides[i - 1] * shape[i - 1];
    }
    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                        shape.data(), shape.size(), *deviceData);
    if (tensor == nullptr) {
        throw std::runtime_error("aclCreateTensor failed");
    }
    resources.tensors.push_back(tensor);
    return tensor;
}

int main()
{
    Resources resources;
    try {
        resources.tensors.reserve(5);
        resources.buffers.reserve(5);
        Check(aclInit(nullptr), "aclInit");
        resources.aclReady = true;
        Check(aclrtSetDevice(resources.deviceId), "aclrtSetDevice");
        resources.deviceReady = true;
        Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream");

        const int64_t M = 10;
        const int64_t N = 96;
        const int64_t K = 32;
        const int64_t E = 3;
        const int64_t Q = N / K;
        const int64_t effectiveM = 7;
        const int64_t scaleSlots = 2 * ((N + 63) / 64);
        const bool usePerNRotation = true;
        const int64_t rotationsPerGroup = usePerNRotation ? Q : 1;
        const int64_t groupListType = 1; // 1=count；改为 0 时使用下方 cumsum 数据。

        std::vector<int64_t> xShape = {M, N};
        std::vector<int64_t> rotShape = usePerNRotation ? std::vector<int64_t>{E, Q, K, K} :
                                                          std::vector<int64_t>{E, K, K};
        std::vector<int64_t> groupShape = {E};
        std::vector<int64_t> yShape = {M, N};
        std::vector<int64_t> scaleShape = {M, (N + 63) / 64, 2};

        // uint16_t 存储 FP16 原始位：0x3800=0.5；下方三组对角值为 1、2、3。
        std::vector<uint16_t> xHost(M * N, 0x3800);
        std::vector<uint16_t> rotHost(E * rotationsPerGroup * K * K, 0);
        for (int64_t g = 0; g < E; ++g) {
            for (int64_t b = 0; b < rotationsPerGroup; ++b) {
                const uint16_t magnitudes[] = {0x3c00, 0x4000, 0x4200};
                uint16_t diagonal = magnitudes[g] | ((b % 2 == 0) ? 0 : 0x8000);
                for (int64_t j = 0; j < K; ++j) {
                    rotHost[((g * rotationsPerGroup + b) * K + j) * K + j] = diagonal;
                }
            }
        }
        std::vector<int64_t> groupHost = groupListType == 1 ? std::vector<int64_t>{2, 0, 5} :
                                                              std::vector<int64_t>{2, 2, 7};

        // FP8 和 E8M0 每元素一字节。使用已知初值验证未覆盖行的保留行为。
        const uint8_t yInitByte = 0x5a;
        const uint8_t initialScale = 0x7f;
        std::vector<uint8_t> yHost(M * N, yInitByte);
        std::vector<uint8_t> scaleHost(M * scaleSlots, initialScale);
        void* xDevice = nullptr;
        void* rotDevice = nullptr;
        void* groupDevice = nullptr;
        void* yDevice = nullptr;
        void* scaleDevice = nullptr;

        aclTensor* x = CreateDeviceTensor(resources, xShape, ACL_FLOAT16, xHost.data(), xHost.size() * sizeof(uint16_t),
                                          &xDevice);
        aclTensor* rotation = CreateDeviceTensor(resources, rotShape, ACL_FLOAT16, rotHost.data(),
                                                 rotHost.size() * sizeof(uint16_t), &rotDevice);
        aclTensor* groupList = CreateDeviceTensor(resources, groupShape, ACL_INT64, groupHost.data(),
                                                  groupHost.size() * sizeof(int64_t), &groupDevice);
        aclTensor* yOut = CreateDeviceTensor(resources, yShape, ACL_FLOAT8_E4M3FN, yHost.data(), yHost.size(),
                                             &yDevice);
        aclTensor* scaleOut = CreateDeviceTensor(resources, scaleShape, ACL_FLOAT8_E8M0, scaleHost.data(),
                                                 scaleHost.size(), &scaleDevice);

        int64_t axis = -1;
        char roundMode[] = "rint";
        int64_t scaleAlg = 0;
        double dstTypeMax = 0.0;
        bool trans = false;
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;

        Check(
            aclnnRotateQuantV2GetWorkspaceSize(x, rotation, nullptr, groupList, groupListType, axis, roundMode,
                                               scaleAlg, dstTypeMax, trans, yOut, scaleOut, &workspaceSize, &executor),
            "aclnnRotateQuantV2GetWorkspaceSize");
        if (workspaceSize != 0) {
            Check(aclrtMalloc(&resources.workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
        }
        Check(aclnnRotateQuantV2(resources.workspace, workspaceSize, executor, resources.stream), "aclnnRotateQuantV2");
        Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream");

        Check(aclrtMemcpy(yHost.data(), yHost.size(), yDevice, yHost.size(), ACL_MEMCPY_DEVICE_TO_HOST),
              "aclrtMemcpy Y D2H");
        Check(aclrtMemcpy(scaleHost.data(), scaleHost.size(), scaleDevice, scaleHost.size(), ACL_MEMCPY_DEVICE_TO_HOST),
              "aclrtMemcpy scale D2H");

        bool yTailPreserved = std::all_of(yHost.begin() + effectiveM * N, yHost.end(),
                                          [](uint8_t code) { return code == yInitByte; });
        bool scaleTailPreserved = std::all_of(scaleHost.begin() + effectiveM * scaleSlots, scaleHost.end(),
                                              [](uint8_t code) { return code == initialScale; });
        if (!yTailPreserved || !scaleTailPreserved) {
            throw std::runtime_error("Uncovered output rows changed");
        }
        // 打印原始编码，不能把 FP8/E8M0 的字节直接当作整数数值结果解释。
        std::printf("Y first code=0x%02x, scale first code=0x%02x; rows [7,10) preserved\n",
                    static_cast<unsigned>(yHost[0]), static_cast<unsigned>(scaleHost[0]));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
