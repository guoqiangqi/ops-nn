/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnn_hinge_loss.h"

#define CHECK_RET(expr)              \
    do {                             \
        if ((expr) != ACL_SUCCESS) { \
            return 1;                \
        }                            \
    } while (0)

static aclTensor* CreateTensor(const std::vector<float>& values, const std::vector<int64_t>& shape, void** device)
{
    const size_t bytes = values.size() * sizeof(float);
    if (aclrtMalloc(device, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return nullptr;
    }
    if (aclrtMemcpy(*device, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return nullptr;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                           shape.size(), *device);
}

static void PrintVector(const std::string& name, const std::vector<float>& values)
{
    std::ostringstream output;
    output << name << ": [";
    output << std::fixed << std::setprecision(4);
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            output << ", ";
        }
        output << values[i];
    }
    output << "]";
    std::cout << output.str() << "\n";
}

int main()
{
    CHECK_RET(aclInit(nullptr));
    CHECK_RET(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtCreateStream(&stream));
    const std::vector<int64_t> shape = {2, 3};
    const std::vector<float> predict = {2.0F, 1.0F, 0.5F, -1.0F, 0.0F, -2.0F};
    const std::vector<float> target = {1.0F, 1.0F, 1.0F, -1.0F, -1.0F, -1.0F};
    std::vector<float> golden(predict.size());
    for (size_t i = 0; i < predict.size(); ++i) {
        golden[i] = std::max(0.0F, 1.0F - target[i] * predict[i]);
    }
    const std::vector<float> zero(predict.size(), 0.0F);
    void *predictDevice = nullptr, *targetDevice = nullptr, *lossDevice = nullptr;
    aclTensor* predictTensor = CreateTensor(predict, shape, &predictDevice);
    aclTensor* targetTensor = CreateTensor(target, shape, &targetDevice);
    aclTensor* lossTensor = CreateTensor(zero, shape, &lossDevice);
    if (predictTensor == nullptr || targetTensor == nullptr || lossTensor == nullptr) {
        return 1;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_RET(aclnnHingeLossGetWorkspaceSize(predictTensor, targetTensor, lossTensor, &workspaceSize, &executor));
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK_RET(aclnnHingeLoss(workspace, workspaceSize, executor, stream));
    CHECK_RET(aclrtSynchronizeStream(stream));
    std::vector<float> result(predict.size());
    CHECK_RET(aclrtMemcpy(result.data(), result.size() * sizeof(float), lossDevice, result.size() * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST));
    float maxError = 0.0F;
    for (size_t i = 0; i < result.size(); ++i) {
        maxError = std::max(maxError, std::fabs(result[i] - golden[i]));
    }
    constexpr float tolerance = 1e-5F;
    PrintVector("输入 predict", predict);
    PrintVector("输入 target", target);
    PrintVector("Golden loss", golden);
    PrintVector("NPU loss", result);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "最大误差（loss）: " << maxError << "\n";
    std::cout << "验证结果: " << ((maxError <= tolerance) ? "PASS" : "FAIL") << "\n";
    std::cout << "------------------------------------------------------------\n";

    aclDestroyTensor(predictTensor);
    aclDestroyTensor(targetTensor);
    aclDestroyTensor(lossTensor);
    aclrtFree(predictDevice);
    aclrtFree(targetDevice);
    aclrtFree(lossDevice);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return (maxError <= tolerance) ? 0 : 1;
}
