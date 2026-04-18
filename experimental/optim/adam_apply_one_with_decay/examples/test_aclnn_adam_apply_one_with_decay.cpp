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
 * \file test_aclnn_adam_apply_one_with_decay.cpp
 * \brief AdamApplyOneWithDecay ACLNN API test example
 *
 * Formula (from kernel implementation):
 *   output0 = input0^2 * mul3_x + input1 * mul2_x
 *   output1 = input2 * mul0_x + input0 * mul1_x
 *   output2 = input3 - ((output1 / sqrt(output0) + add2_y) + input3 * mul4_x) * input4
 *
 * Adam optimizer mapping:
 *   input0: gradient (梯度)
 *   input1: v (second moment, 二阶矩)
 *   input2: m (first moment, 一阶矩)
 *   input3: param (参数)
 *   input4: lr (learning rate, 学习率)
 *   mul0_x: beta1 (一阶矩衰减率)
 *   mul1_x: 1 - beta1
 *   mul2_x: 1 (for second moment update)
 *   mul3_x: beta2 (二阶矩衰减率)
 *   mul4_x: weight_decay (权重衰减)
 *   add2_y: epsilon (防止除零的小常数)
 *   output0: v_new (updated second moment)
 *   output1: m_new (updated first moment)
 *   output2: param_new (updated parameter)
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

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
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
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

// 创建标量aclScalar
template <typename T>
int CreateAclScalar(const T& value, aclDataType dataType, void** deviceAddr, aclScalar** scalar)
{
    // 申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for scalar failed. ERROR: %d\n", ret); return ret);

    // 拷贝数据到device侧
    ret = aclrtMemcpy(*deviceAddr, sizeof(T), &value, sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for scalar failed. ERROR: %d\n", ret); return ret);

    // 创建aclScalar (注意参数顺序：value, dataType)
    *scalar = aclCreateScalar(*deviceAddr, dataType);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    // adam_apply_one_with_decay 算子输入参数说明：
    // input0: 梯度张量 (gradient)
    // input1: 二阶矩张量 (v, second moment)
    // input2: 一阶矩张量 (m, first moment)
    // input3: 参数张量 (param)
    // input4: 学习率 (lr = 0.001), 标量
    // mul0_x: beta1 = 0.9, 标量
    // mul1_x: 1 - beta1 = 0.1, 标量
    // mul2_x: coefficient for v = 1.0, 标量
    // mul3_x: beta2 = 0.999, 标量
    // mul4_x: weight_decay = 0.01, 标量
    // add2_y: epsilon = 1e-8, 标量

    std::vector<int64_t> tensorShape = {32, 64};  // 张量shape
    std::vector<int64_t> scalarShape = {1};        // 标量shape

    void* input0DeviceAddr = nullptr;  // gradient
    void* input1DeviceAddr = nullptr;  // v
    void* input2DeviceAddr = nullptr;  // m
    void* input3DeviceAddr = nullptr;  // param

    void* input4DeviceAddr = nullptr;  // lr
    void* mul0_xDeviceAddr = nullptr;  // beta1
    void* mul1_xDeviceAddr = nullptr;  // 1-beta1
    void* mul2_xDeviceAddr = nullptr;  // v coefficient
    void* mul3_xDeviceAddr = nullptr;  // beta2
    void* mul4_xDeviceAddr = nullptr;  // weight_decay
    void* add2_yDeviceAddr = nullptr;  // epsilon

    void* output0DeviceAddr = nullptr; // v_new
    void* output1DeviceAddr = nullptr; // m_new
    void* output2DeviceAddr = nullptr; // param_new

    aclTensor* input0 = nullptr;  // gradient
    aclTensor* input1 = nullptr;  // v
    aclTensor* input2 = nullptr;  // m
    aclTensor* input3 = nullptr;  // param

    aclScalar* input4 = nullptr;  // lr
    aclScalar* mul0_x = nullptr;  // beta1
    aclScalar* mul1_x = nullptr;  // 1-beta1
    aclScalar* mul2_x = nullptr;  // v coefficient
    aclScalar* mul3_x = nullptr;  // beta2
    aclScalar* mul4_x = nullptr;  // weight_decay
    aclScalar* add2_y = nullptr;  // epsilon

    aclTensor* output0 = nullptr; // v_new
    aclTensor* output1 = nullptr; // m_new
    aclTensor* output2 = nullptr; // param_new

    int64_t tensorSize = GetShapeSize(tensorShape);

    // 构造输入数据（使用 float 作为示例）
    // input0: 梯度 gradient
    std::vector<float> input0HostData(tensorSize);
    for (size_t i = 0; i < input0HostData.size(); i++) {
        input0HostData[i] = 0.01f * (1 + sin(i * 0.1f));  // 模拟变化的梯度值
    }

    // input1: 二阶矩 v (初始化为0或小值)
    std::vector<float> input1HostData(tensorSize, 0.0f);

    // input2: 一阶矩 m (初始化为0或小值)
    std::vector<float> input2HostData(tensorSize, 0.0f);

    // input3: 参数 param (初始化为随机值)
    std::vector<float> input3HostData(tensorSize);
    for (size_t i = 0; i < input3HostData.size(); i++) {
        input3HostData[i] = 0.5f + 0.1f * sin(i * 0.2f);  // 模拟参数值
    }

    // input4: 学习率 lr = 0.001
    std::vector<float> input4HostData = {0.001f};

    // mul0_x: beta1 = 0.9
    std::vector<float> mul0_xHostData = {0.9f};

    // mul1_x: 1 - beta1 = 0.1
    std::vector<float> mul1_xHostData = {0.1f};

    // mul2_x: coefficient for v update = 1.0
    std::vector<float> mul2_xHostData = {1.0f};

    // mul3_x: beta2 = 0.999
    std::vector<float> mul3_xHostData = {0.999f};

    // mul4_x: weight_decay = 0.01
    std::vector<float> mul4_xHostData = {0.01f};

    // add2_y: epsilon = 1e-8
    std::vector<float> add2_yHostData = {1e-8f};

    // 输出数据（初始化为0）
    std::vector<float> output0HostData(tensorSize, 0.0f);  // v_new
    std::vector<float> output1HostData(tensorSize, 0.0f);  // m_new
    std::vector<float> output2HostData(tensorSize, 0.0f);  // param_new

    // 创建输入 aclTensor
    ret = CreateAclTensor(input0HostData, tensorShape, &input0DeviceAddr, aclDataType::ACL_FLOAT, &input0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input1HostData, tensorShape, &input1DeviceAddr, aclDataType::ACL_FLOAT, &input1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input2HostData, tensorShape, &input2DeviceAddr, aclDataType::ACL_FLOAT, &input2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input3HostData, tensorShape, &input3DeviceAddr, aclDataType::ACL_FLOAT, &input3);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建标量 aclScalar
    ret = CreateAclScalar(input4HostData[0], aclDataType::ACL_FLOAT, &input4DeviceAddr, &input4);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul0_xHostData[0], aclDataType::ACL_FLOAT, &mul0_xDeviceAddr, &mul0_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul1_xHostData[0], aclDataType::ACL_FLOAT, &mul1_xDeviceAddr, &mul1_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul2_xHostData[0], aclDataType::ACL_FLOAT, &mul2_xDeviceAddr, &mul2_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul3_xHostData[0], aclDataType::ACL_FLOAT, &mul3_xDeviceAddr, &mul3_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(mul4_xHostData[0], aclDataType::ACL_FLOAT, &mul4_xDeviceAddr, &mul4_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclScalar(add2_yHostData[0], aclDataType::ACL_FLOAT, &add2_yDeviceAddr, &add2_y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建输出 aclTensor
    ret = CreateAclTensor(output0HostData, tensorShape, &output0DeviceAddr, aclDataType::ACL_FLOAT, &output0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(output1HostData, tensorShape, &output1DeviceAddr, aclDataType::ACL_FLOAT, &output1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(output2HostData, tensorShape, &output2DeviceAddr, aclDataType::ACL_FLOAT, &output2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // 调用aclnnAdamApplyOneWithDecay第一段接口
    ret = aclnnAdamApplyOneWithDecayGetWorkspaceSize(
        input0, input1, input2, input3, input4,
        mul0_x, mul1_x, mul2_x, mul3_x, mul4_x, add2_y,
        output0, output1, output2,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdamApplyOneWithDecayGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用aclnnAdamApplyOneWithDecay第二段接口
    ret = aclnnAdamApplyOneWithDecay(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdamApplyOneWithDecay failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
    std::vector<float> resultData0(tensorSize, 0.0f);  // v_new
    std::vector<float> resultData1(tensorSize, 0.0f);  // m_new
    std::vector<float> resultData2(tensorSize, 0.0f);  // param_new

    ret = aclrtMemcpy(
        resultData0.data(), resultData0.size() * sizeof(float),
        output0DeviceAddr, tensorSize * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result0 (v_new) from device to host failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(
        resultData1.data(), resultData1.size() * sizeof(float),
        output1DeviceAddr, tensorSize * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result1 (m_new) from device to host failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(
        resultData2.data(), resultData2.size() * sizeof(float),
        output2DeviceAddr, tensorSize * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result2 (param_new) from device to host failed. ERROR: %d\n", ret); return ret);

    // 打印部分结果和验证
    LOG_PRINT("=== AdamApplyOneWithDecay Test Results ===\n");
    LOG_PRINT("Tensor shape: [%ld, %ld], total elements: %ld\n", tensorShape[0], tensorShape[1], tensorSize);
    LOG_PRINT("\nHyperparameters:\n");
    LOG_PRINT("  Learning rate (lr): %.6f\n", input4HostData[0]);
    LOG_PRINT("  Beta1: %.6f, (1-beta1): %.6f\n", mul0_xHostData[0], mul1_xHostData[0]);
    LOG_PRINT("  Beta2: %.6f\n", mul3_xHostData[0]);
    LOG_PRINT("  Weight decay: %.6f\n", mul4_xHostData[0]);
    LOG_PRINT("  Epsilon: %.10f\n", add2_yHostData[0]);

    LOG_PRINT("\nSample results (first 5 elements):\n");
    for (int i = 0; i < 5 && i < tensorSize; i++) {
        float gradient = input0HostData[i];
        float param_old = input3HostData[i];
        float param_new = resultData2[i];
        float m_new = resultData1[i];
        float v_new = resultData0[i];
        float param_diff = param_new - param_old;

        LOG_PRINT("  [%d] grad=%.6f, param: %.6f->%.6f (delta=%.6f), m_new=%.6f, v_new=%.6f\n",
            i, gradient, param_old, param_new, param_diff, m_new, v_new);
    }

    // 简单验证：参数应该有更新
    bool paramUpdated = false;
    for (int i = 0; i < tensorSize; i++) {
        if (std::abs(resultData2[i] - input3HostData[i]) > 1e-6f) {
            paramUpdated = true;
            break;
        }
    }
    LOG_PRINT("\nValidation: %s\n", paramUpdated ? "PASS - Parameters were updated" : "FAIL - Parameters not updated");

    // 验证二阶矩应该非负
    bool vNonNegative = true;
    for (int i = 0; i < tensorSize; i++) {
        if (resultData0[i] < 0) {
            vNonNegative = false;
            LOG_PRINT("  WARNING: v_new[%d] = %.6f is negative!\n", i, resultData0[i]);
        }
    }
    LOG_PRINT("Validation: %s\n", vNonNegative ? "PASS - All v_new values are non-negative" : "FAIL - Some v_new values are negative");

    // 6. 释放aclTensor和aclScalar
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

    // 7. 释放device资源
    aclrtFree(input0DeviceAddr);
    aclrtFree(input1DeviceAddr);
    aclrtFree(input2DeviceAddr);
    aclrtFree(input3DeviceAddr);
    aclrtFree(input4DeviceAddr);
    aclrtFree(mul0_xDeviceAddr);
    aclrtFree(mul1_xDeviceAddr);
    aclrtFree(mul2_xDeviceAddr);
    aclrtFree(mul3_xDeviceAddr);
    aclrtFree(mul4_xDeviceAddr);
    aclrtFree(add2_yDeviceAddr);
    aclrtFree(output0DeviceAddr);
    aclrtFree(output1DeviceAddr);
    aclrtFree(output2DeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("\n=== AdamApplyOneWithDecay Test Completed Successfully ===\n");
    return 0;
}
