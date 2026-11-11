/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnn_chunk_loss_backward.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#define LOG_PRINT(...) std::printf(__VA_ARGS__)
#define CHECK_RET(cond, action) \
    do {                        \
        if (!(cond)) {          \
            action;             \
        }                       \
    } while (0)

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> allocations;
    ~Resources()
    {
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        for (auto t : tensors) {
            aclDestroyTensor(t);
        }
        for (auto address : allocations) {
            aclrtFree(address);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            aclrtResetDevice(0);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

bool Init(Resources& resources)
{
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return false);
    resources.initialized = true;
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, return false);
    resources.deviceSet = true;
    return aclrtCreateStream(&resources.stream) == ACL_SUCCESS;
}

template <typename T>
aclTensor* CreateAclTensor(const std::vector<T>& data, const std::vector<int64_t>& shape, aclDataType dtype,
                           Resources& resources, void** deviceAddress = nullptr)
{
    auto bytes = GetShapeSize(shape) * sizeof(T);
    void* address = nullptr;
    CHECK_RET(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return nullptr);
    resources.allocations.push_back(address);
    CHECK_RET(aclrtMemcpy(address, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              return nullptr);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                  shape.size(), address);
    if (tensor != nullptr) {
        resources.tensors.push_back(tensor);
    }
    if (deviceAddress != nullptr) {
        *deviceAddress = address;
    }
    return tensor;
}

template <class T>
std::vector<T> Read(const std::string& path, size_t count)
{
    std::vector<T> result(count);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(result.data()), count * sizeof(T))) {
        throw std::runtime_error("Cannot read " + path);
    }
    return result;
}

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s CASE_DIRECTORY\n", argv[0]);
        return 2;
    }
    try {
        const std::string directory = argv[1];
        int64_t n = 0, h = 0, v = 0;
        std::string dtype;
        float a = 0, upstream = 0;
        std::ifstream meta(directory + "/case.txt");
        if (!(meta >> n >> h >> v >> dtype >> a >> upstream) || n <= 0 || h <= 0 || v <= 0 ||
            (dtype != "fp16" && dtype != "bf16")) {
            throw std::runtime_error("Invalid case metadata");
        }
        auto hiddenData = Read<uint16_t>(directory + "/hidden.bin", n * h);
        auto weightData = Read<uint16_t>(directory + "/weight.bin", v * h);
        auto labelData = Read<int64_t>(directory + "/labels.bin", n);
        auto maxData = Read<float>(directory + "/maximum.bin", n);
        auto sumData = Read<float>(directory + "/denominator.bin", n);
        auto golden = Read<float>(directory + "/golden.bin", v * h);
        Resources resources;
        CHECK_RET(Init(resources), throw std::runtime_error("ACL initialization failed"));
        auto type = dtype == "fp16" ? ACL_FLOAT16 : ACL_BF16;
        auto hidden = CreateAclTensor(hiddenData, {n, h}, type, resources);
        auto weight = CreateAclTensor(weightData, {v, h}, type, resources);
        auto labels = CreateAclTensor(labelData, {n}, ACL_INT64, resources);
        auto alpha = CreateAclTensor<float>({a}, {1}, ACL_FLOAT, resources);
        auto maximum = CreateAclTensor(maxData, {n}, ACL_FLOAT, resources);
        auto denominator = CreateAclTensor(sumData, {n}, ACL_FLOAT, resources);
        auto grad = CreateAclTensor<float>({upstream}, {1}, ACL_FLOAT, resources);
        void* outputAddress = nullptr;
        auto output = CreateAclTensor(std::vector<uint16_t>(v * h, 0xffff), {v, h}, type, resources, &outputAddress);
        CHECK_RET(hidden && weight && labels && alpha && maximum && denominator && grad && output,
                  throw std::runtime_error("Tensor construction failed"));
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnChunkLossBackwardGetWorkspaceSize(hidden, weight, labels, alpha, maximum, denominator, grad,
                                                             output, &bytes, &executor);
        if (status) {
            throw std::runtime_error("GetWorkspaceSize: " + std::to_string(status));
        }
        void* scratch = nullptr;
        if (bytes) {
            CHECK_RET(aclrtMalloc(&scratch, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
                      throw std::runtime_error("Workspace allocation failed"));
            resources.allocations.push_back(scratch);
        }
        status = aclnnChunkLossBackward(scratch, bytes, executor, resources.stream);
        if (status) {
            throw std::runtime_error("Backward: " + std::to_string(status));
        }
        CHECK_RET(aclrtSynchronizeStream(resources.stream) == ACL_SUCCESS,
                  throw std::runtime_error("Stream synchronization failed"));
        std::vector<uint16_t> raw(v * h);
        CHECK_RET(aclrtMemcpy(raw.data(), raw.size() * 2, outputAddress, raw.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST) ==
                      ACL_SUCCESS,
                  throw std::runtime_error("Output copy failed"));
        // Smoke tolerances only; formal dual-reference precision is a separate gate.
        float atol = dtype == "fp16" ? 2e-5f : 2e-4f;
        float rtol = dtype == "fp16" ? 0.02f : 0.08f;
        float maxError = 0;
        size_t failures = 0;
        std::vector<float> decoded(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            float actual;
            if (dtype == "fp16") {
                actual = aclFloat16ToFloat(raw[i]);
            } else {
                uint32_t bits = uint32_t(raw[i]) << 16;
                std::memcpy(&actual, &bits, sizeof(actual));
            }
            decoded[i] = actual;
            float error = std::abs(actual - golden[i]);
            maxError = std::fmax(maxError, error);
            if (!std::isfinite(actual) || error > atol + rtol * std::abs(golden[i])) {
                if (failures < 5) {
                    std::fprintf(stderr, "mismatch[%zu]: %.9g vs %.9g\n", i, actual, golden[i]);
                }
                ++failures;
            }
        }
        std::ofstream(directory + "/actual.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(decoded.data()), decoded.size() * sizeof(float));
        std::printf("%s %s N=%ld H=%ld V=%ld workspace=%lu max_abs=%.9g failures=%zu\n", failures ? "FAIL" : "PASS",
                    dtype.c_str(), n, h, v, bytes, maxError, failures);
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\nACL: %s\n", error.what(), aclGetRecentErrMsg());
        return 1;
    }
}
