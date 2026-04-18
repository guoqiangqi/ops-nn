/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_adam_apply_one_with_decay_bf16.cpp
 * \brief AdamApplyOneWithDecay ACLNN API test example for bfloat16
 */

#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_adam_apply_one_with_decay.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclInit failed. ERROR: " << ret << std::endl;
        return ret;
    }
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtSetDevice failed. ERROR: " << ret << std::endl;
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtCreateStream failed. ERROR: " << ret << std::endl;
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtMalloc failed. ERROR: " << ret << std::endl;
        return ret;
    }

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtMemcpy failed. ERROR: " << ret << std::endl;
        return ret;
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

template <typename T>
int CreateAclScalar(const T& value, aclDataType dataType, aclScalar** scalar)
{
    *scalar = aclCreateScalar((void*)&value, dataType);
    if (*scalar == nullptr) {
        std::cout << "aclCreateScalar failed for dataType=" << dataType << std::endl;
        return -1;
    }
    return 0;
}

int main()
{
    std::cout << "=== Testing AdamApplyOneWithDecay with BFLOAT16 ===" << std::endl;

    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    if (ret != 0) {
        std::cout << "Init acl failed. ERROR: " << ret << std::endl;
        return ret;
    }

    std::vector<int64_t> tensorShape = {32, 64};
    int64_t tensorSize = GetShapeSize(tensorShape);

    // 准备 bfloat16 数据
    std::vector<uint16_t> input0HostData(tensorSize);
    std::vector<uint16_t> input1HostData(tensorSize, 0);
    std::vector<uint16_t> input2HostData(tensorSize, 0);
    std::vector<uint16_t> input3HostData(tensorSize);

    // 使用简单的值初始化
    for (int64_t i = 0; i < tensorSize; i++) {
        // 将 float 值转换为 bfloat16 (这里简化处理)
        input0HostData[i] = 0x3F80;  // 1.0 in bfloat16
        input3HostData[i] = 0x3FA0;  // 1.25 in bfloat16
    }

    uint16_t input4HostData = 0x3F80;     // lr = 1.0 in bfloat16
    uint16_t mul0_xHostData = 0x3F66;     // beta1 = 0.9 in bfloat16
    uint16_t mul1_xHostData = 0x3E4D;     // 1-beta1 = 0.1 in bfloat16
    uint16_t mul2_xHostData = 0x3F80;     // coefficient = 1.0 in bfloat16
    uint16_t mul3_xHostData = 0x3F7F;     // beta2 = 0.999 in bfloat16
    uint16_t mul4_xHostData = 0x3C23;     // weight_decay = 0.01 in bfloat16
    uint16_t add2_yHostData = 0x0080;     // epsilon (small value) in bfloat16

    aclTensor* input0 = nullptr;
    aclTensor* input1 = nullptr;
    aclTensor* input2 = nullptr;
    aclTensor* input3 = nullptr;
    aclTensor* output0 = nullptr;
    aclTensor* output1 = nullptr;
    aclTensor* output2 = nullptr;

    void* input0DeviceAddr = nullptr;
    void* input1DeviceAddr = nullptr;
    void* input2DeviceAddr = nullptr;
    void* input3DeviceAddr = nullptr;
    void* output0DeviceAddr = nullptr;
    void* output1DeviceAddr = nullptr;
    void* output2DeviceAddr = nullptr;

    ret = CreateAclTensor(input0HostData, tensorShape, &input0DeviceAddr, aclDataType::ACL_BF16, &input0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input1HostData, tensorShape, &input1DeviceAddr, aclDataType::ACL_BF16, &input1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input2HostData, tensorShape, &input2DeviceAddr, aclDataType::ACL_BF16, &input2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input3HostData, tensorShape, &input3DeviceAddr, aclDataType::ACL_BF16, &input3);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclScalar* input4 = nullptr;
    aclScalar* mul0_x = nullptr;
    aclScalar* mul1_x = nullptr;
    aclScalar* mul2_x = nullptr;
    aclScalar* mul3_x = nullptr;
    aclScalar* mul4_x = nullptr;
    aclScalar* add2_y = nullptr;

    ret = CreateAclScalar(input4HostData, aclDataType::ACL_BF16, &input4);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul0_xHostData, aclDataType::ACL_BF16, &mul0_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul1_xHostData, aclDataType::ACL_BF16, &mul1_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul2_xHostData, aclDataType::ACL_BF16, &mul2_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul3_xHostData, aclDataType::ACL_BF16, &mul3_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul4_xHostData, aclDataType::ACL_BF16, &mul4_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(add2_yHostData, aclDataType::ACL_BF16, &add2_y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<uint16_t> output0HostData(tensorSize, 0);
    std::vector<uint16_t> output1HostData(tensorSize, 0);
    std::vector<uint16_t> output2HostData(tensorSize, 0);

    ret = CreateAclTensor(output0HostData, tensorShape, &output0DeviceAddr, aclDataType::ACL_BF16, &output0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(output1HostData, tensorShape, &output1DeviceAddr, aclDataType::ACL_BF16, &output1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(output2HostData, tensorShape, &output2DeviceAddr, aclDataType::ACL_BF16, &output2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnAdamApplyOneWithDecayGetWorkspaceSize(
        input0, input1, input2, input3, input4,
        mul0_x, mul1_x, mul2_x, mul3_x, mul4_x, add2_y,
        output0, output1, output2,
        &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::cout << "GetWorkspaceSize failed. ERROR: " << ret << std::endl;
        return ret;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    ret = aclnnAdamApplyOneWithDecay(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclnnAdamApplyOneWithDecay failed. ERROR: " << ret << std::endl;
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<uint16_t> resultData0(tensorSize, 0);
    std::vector<uint16_t> resultData1(tensorSize, 0);
    std::vector<uint16_t> resultData2(tensorSize, 0);

    ret = aclrtMemcpy(
        resultData0.data(), resultData0.size() * sizeof(uint16_t),
        output0DeviceAddr, tensorSize * sizeof(uint16_t),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(
        resultData1.data(), resultData1.size() * sizeof(uint16_t),
        output1DeviceAddr, tensorSize * sizeof(uint16_t),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(
        resultData2.data(), resultData2.size() * sizeof(uint16_t),
        output2DeviceAddr, tensorSize * sizeof(uint16_t),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::cout << "=== AdamApplyOneWithDecay BFLOAT16 Test Results ===" << std::endl;
    std::cout << "Tensor shape: [" << tensorShape[0] << ", " << tensorShape[1] << "], total elements: " << tensorSize << std::endl;

    std::cout << "\nSample results (first 5 elements):" << std::endl;
    for (int i = 0; i < 5 && i < tensorSize; i++) {
        std::cout << "  [" << i << "] grad_raw=0x" << std::hex << input0HostData[i] << std::dec
                  << ", param_raw=0x" << std::hex << input3HostData[i] << "->0x" << resultData2[i] << std::dec
                  << ", m_new_raw=0x" << std::hex << resultData1[i] << ", v_new_raw=0x" << resultData0[i] << std::endl;
    }

    bool paramUpdated = false;
    for (int i = 0; i < tensorSize; i++) {
        if (resultData2[i] != input3HostData[i]) {
            paramUpdated = true;
            break;
        }
    }
    std::cout << "\nValidation: " << (paramUpdated ? "PASS - Parameters were updated" : "FAIL - Parameters not updated") << std::endl;

    aclDestroyTensor(input0);
    aclDestroyTensor(input1);
    aclDestroyTensor(input2);
    aclDestroyTensor(input3);
    aclDestroyScalar(input4);
    aclDestroyScalar(mul0_x);
    aclDestroyScalar(mul1_x);
    aclDestroyScalar(mul2_x);
    aclDestroyScalar(mul3_x);
    aclDestroyScalar(mul4_x);
    aclDestroyScalar(add2_y);
    aclDestroyTensor(output0);
    aclDestroyTensor(output1);
    aclDestroyTensor(output2);

    aclrtFree(input0DeviceAddr);
    aclrtFree(input1DeviceAddr);
    aclrtFree(input2DeviceAddr);
    aclrtFree(input3DeviceAddr);
    aclrtFree(output0DeviceAddr);
    aclrtFree(output1DeviceAddr);
    aclrtFree(output2DeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    std::cout << "\n=== AdamApplyOneWithDecay BFLOAT16 Test Completed Successfully ===" << std::endl;
    return 0;
}
