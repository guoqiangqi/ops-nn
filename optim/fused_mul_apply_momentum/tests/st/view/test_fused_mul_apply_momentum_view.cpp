/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn_fused_mul_apply_momentum.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void Check(int status, const char* stage)
{
    if (status != 0)
        throw std::runtime_error(std::string(stage) + ": " + std::to_string(status));
}

struct Buffer {
    void* device = nullptr;
    aclTensor* tensor = nullptr;
    aclDataType dtype;
    int bytes;
    std::vector<int64_t> indices;
    std::vector<uint8_t> initial;
    Buffer(aclDataType type, bool scalar, int layout, bool empty = false) : dtype(type)
    {
        bytes = type == ACL_FLOAT ? 4 : 2;
        std::vector<int64_t> shape = scalar ? std::vector<int64_t>{1} : std::vector<int64_t>{2, 3};
        std::vector<int64_t> stride = scalar ? std::vector<int64_t>{1} : std::vector<int64_t>{3, 1};
        int64_t offset = 0;
        if (layout == 1 && !scalar)
            stride = {1, 2};
        if (layout == 2 && !scalar)
            stride = {6, 2};
        if (layout == 3)
            offset = 5;
        if (layout == 4 && scalar) {
            shape = {1, 1};
            stride = {13, 3};
            offset = 5;
        }
        if (empty)
            shape[0] = 0;
        int64_t storage = 64;
        initial.resize(storage * bytes);
        for (int64_t i = 0; i < storage; ++i)
            Set(initial, i, -31);
        if (!empty) {
            if (scalar)
                indices.push_back(offset);
            else
                for (int64_t i = 0; i < 2; ++i)
                    for (int64_t j = 0; j < 3; ++j)
                        indices.push_back(offset + i * stride[0] + j * stride[1]);
        }
        Check(aclrtMalloc(&device, initial.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc");
        tensor = aclCreateTensor(shape.data(), shape.size(), type, stride.data(), offset, ACL_FORMAT_ND, &storage, 1,
                                 device);
        if (!tensor)
            throw std::runtime_error("aclCreateTensor");
    }
    void Set(std::vector<uint8_t>& data, int64_t index, float value) const
    {
        if (dtype == ACL_FLOAT)
            std::memcpy(data.data() + index * bytes, &value, bytes);
        else {
            uint16_t v = aclFloatToFloat16(value);
            std::memcpy(data.data() + index * bytes, &v, bytes);
        }
    }
    void Fill(float value)
    {
        for (auto index : indices)
            Set(initial, index, value);
        Check(aclrtMemcpy(device, initial.size(), initial.data(), initial.size(), ACL_MEMCPY_HOST_TO_DEVICE), "H2D");
    }
    void Verify(float value, bool writable)
    {
        auto expected = initial;
        if (writable)
            for (auto index : indices)
                Set(expected, index, value);
        std::vector<uint8_t> actual(initial.size());
        Check(aclrtMemcpy(actual.data(), actual.size(), device, actual.size(), ACL_MEMCPY_DEVICE_TO_HOST), "D2H");
        if (actual != expected)
            throw std::runtime_error("full parent-storage mismatch");
    }
    ~Buffer()
    {
        if (tensor)
            aclDestroyTensor(tensor);
        if (device)
            aclrtFree(device);
    }
};

void Run(aclDataType dtype, bool nesterov, const std::string& scenario, aclrtStream stream)
{
    std::array<int, 6> layouts{};
    bool empty = scenario == "empty";
    if (scenario == "all_views")
        layouts = {1, 2, 4, 3, 4, 4};
    for (int i = 0; i < 6; ++i) {
        if (scenario == "offset_" + std::to_string(i))
            layouts[i] = 3;
        if (scenario == "transpose_" + std::to_string(i))
            layouts[i] = 1;
        if (scenario == "step_" + std::to_string(i))
            layouts[i] = 2;
    }
    Buffer var(dtype, false, layouts[0], empty), accum(dtype, false, layouts[1], empty);
    Buffer lr(dtype, true, layouts[2]), x1(dtype, false, layouts[3], empty);
    Buffer momentum(dtype, true, layouts[4]), x2(dtype, true, layouts[5]);
    var.Fill(2);
    accum.Fill(2);
    lr.Fill(0.5);
    x1.Fill(2);
    momentum.Fill(0.5);
    x2.Fill(2);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnFusedMulApplyMomentumGetWorkspaceSize(var.tensor, accum.tensor, lr.tensor, x1.tensor, momentum.tensor,
                                                     x2.tensor, nesterov, false, &workspaceSize, &executor),
          "workspace");
    void* workspace = nullptr;
    if (workspaceSize)
        Check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "workspace malloc");
    Check(aclnnFusedMulApplyMomentum(workspace, workspaceSize, executor, stream), "execute");
    Check(aclrtSynchronizeStream(stream), "synchronize");
    var.Verify(nesterov ? -1.25 : -0.5, true);
    accum.Verify(5, true);
    lr.Verify(0.5, false);
    x1.Verify(2, false);
    momentum.Verify(0.5, false);
    x2.Verify(2, false);
    if (workspace)
        aclrtFree(workspace);
    std::cout << "PASS dtype=" << dtype << " nesterov=" << nesterov << " case=" << scenario
              << " workspace=" << workspaceSize << " whole_parent_storage_checked=1\n";
}

int RunRejections(aclDataType dtype)
{
    Buffer var(dtype, false, 0), accum(dtype, false, 0), lr(dtype, true, 0);
    Buffer x1(dtype, false, 0), momentum(dtype, true, 0), x2(dtype, true, 0);
    Buffer other(dtype == ACL_FLOAT ? ACL_FLOAT16 : ACL_FLOAT, false, 0);
    Buffer emptyVar(dtype, false, 0, true), emptyAccum(dtype, false, 0, true), emptyX1(dtype, false, 0, true);
    for (auto buffer : {&var, &accum, &lr, &x1, &momentum, &x2, &other, &emptyVar, &emptyAccum, &emptyX1})
        buffer->Fill(2);
    std::array<aclTensor*, 6> base{var.tensor, accum.tensor, lr.tensor, x1.tensor, momentum.tensor, x2.tensor};
    int count = 0;
    auto reject = [&](const std::string& name, std::array<aclTensor*, 6> inputs, bool nullSize = false,
                      bool nullExecutor = false) {
        uint64_t size = 99;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnFusedMulApplyMomentumGetWorkspaceSize(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                                                                 inputs[5], false, false, nullSize ? nullptr : &size,
                                                                 nullExecutor ? nullptr : &executor);
        if (status == 0)
            throw std::runtime_error("unexpected acceptance: " + name);
        if (executor != nullptr)
            throw std::runtime_error("executor leaked on rejection: " + name);
        ++count;
        std::cout << "EXPECTED_REJECTION dtype=" << dtype << " case=" << name << " status=" << status << '\n';
    };
    for (int i = 0; i < 6; ++i) {
        auto inputs = base;
        inputs[i] = nullptr;
        reject("null_" + std::to_string(i), inputs);
    }
    for (int i : {2, 4, 5}) {
        auto inputs = base;
        inputs[i] = x1.tensor;
        reject("nonscalar_" + std::to_string(i), inputs);
        inputs = base;
        inputs[0] = emptyVar.tensor;
        inputs[1] = emptyAccum.tensor;
        inputs[3] = emptyX1.tensor;
        inputs[i] = x1.tensor;
        reject("empty_with_nonscalar_" + std::to_string(i), inputs);
    }
    auto inputs = base;
    inputs[3] = other.tensor;
    reject("mixed_dtype", inputs);
    inputs = base;
    inputs[3] = lr.tensor;
    reject("shape_mismatch", inputs);
    inputs = base;
    inputs[1] = var.tensor;
    reject("outputs_overlap", inputs);
    for (int i : {0, 1}) {
        int64_t shape[] = {2, 3}, stride[] = {0, 1}, storage = 64;
        auto tensor = aclCreateTensor(shape, 2, dtype, stride, 0, ACL_FORMAT_ND, &storage, 1, var.device);
        if (!tensor)
            throw std::runtime_error("self-overlap descriptor creation failed");
        inputs = base;
        inputs[i] = tensor;
        reject("self_overlap_" + std::to_string(i), inputs);
        aclDestroyTensor(tensor);
    }
    int64_t shape[] = {2, 3}, stride[] = {3, 1}, storage = 64;
    auto tensor = aclCreateTensor(shape, 2, dtype, stride, 63, ACL_FORMAT_ND, &storage, 1, var.device);
    if (!tensor)
        throw std::runtime_error("out-of-bounds descriptor creation failed");
    inputs = base;
    inputs[0] = tensor;
    reject("view_out_of_storage", inputs);
    aclDestroyTensor(tensor);
    reject("null_workspace_size", base, true, false);
    reject("null_executor", base, false, true);
    return count;
}

int main()
{
    try {
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(6), "device");
        aclrtStream stream = nullptr;
        Check(aclrtCreateStream(&stream), "stream");
        std::vector<std::string> cases{"dense", "all_views", "empty"};
        for (int i = 0; i < 6; ++i)
            cases.push_back("offset_" + std::to_string(i));
        for (int i : {0, 1, 3}) {
            cases.push_back("transpose_" + std::to_string(i));
            cases.push_back("step_" + std::to_string(i));
        }
        int count = 0;
        for (auto dtype : {ACL_FLOAT16, ACL_FLOAT})
            for (bool nest : {false, true})
                for (auto& scenario : cases) {
                    Run(dtype, nest, scenario, stream);
                    ++count;
                }
        std::cout << "TOTAL_PASS=" << count << std::endl;
        int rejected = RunRejections(ACL_FLOAT16) + RunRejections(ACL_FLOAT);
        std::cout << "TOTAL_EXPECTED_REJECTION=" << rejected << std::endl;
        aclrtDestroyStream(stream);
        aclrtResetDevice(6);
        aclFinalize();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
