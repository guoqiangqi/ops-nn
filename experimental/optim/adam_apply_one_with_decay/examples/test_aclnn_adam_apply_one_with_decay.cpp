/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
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
    // input1: 一阶矩张量 (m)
    // input2: 二阶矩张量 (v)
    // input3: 参数张量 (param)
    // input4: 学习率 (lr), 标量
    // mul0_x: beta1, 标量
    // mul1_x: 1-beta1, 标量
    // mul2_x: 1-beta2, 标量
    // mul3_x: beta2, 标量
    // mul4_x: weight_decay, 标量
    // add2_y: epsilon, 标量

    std::vector<int64_t> tensorShape = {32, 64};  // 张量shape
    std::vector<int64_t> scalarShape = {1};        // 标量shape

    void* input0DeviceAddr = nullptr;
    void* input1DeviceAddr = nullptr;
    void* input2DeviceAddr = nullptr;
    void* input3DeviceAddr = nullptr;
    void* input4DeviceAddr = nullptr;
    void* mul0_xDeviceAddr = nullptr;
    void* mul1_xDeviceAddr = nullptr;
    void* mul2_xDeviceAddr = nullptr;
    void* mul3_xDeviceAddr = nullptr;
    void* mul4_xDeviceAddr = nullptr;
    void* add2_yDeviceAddr = nullptr;

    void* output0DeviceAddr = nullptr;
    void* output1DeviceAddr = nullptr;
    void* output2DeviceAddr = nullptr;

    aclTensor* input0 = nullptr;
    aclTensor* input1 = nullptr;
    aclTensor* input2 = nullptr;
    aclTensor* input3 = nullptr;
    aclTensor* input4 = nullptr;
    aclTensor* mul0_x = nullptr;
    aclTensor* mul1_x = nullptr;
    aclTensor* mul2_x = nullptr;
    aclTensor* mul3_x = nullptr;
    aclTensor* mul4_x = nullptr;
    aclTensor* add2_y = nullptr;

    aclTensor* output0 = nullptr;
    aclTensor* output1 = nullptr;
    aclTensor* output2 = nullptr;

    // 构造输入数据（使用 float16 作为示例）
    // input0: 梯度
    std::vector<float> input0HostData(GetShapeSize(tensorShape));
    for (size_t i = 0; i < input0HostData.size(); i++) {
        input0HostData[i] = 0.01f;  // 模拟梯度值
    }

    // input1: 一阶矩 m
    std::vector<float> input1HostData(GetShapeSize(tensorShape), 0.0f);

    // input2: 二阶矩 v
    std::vector<float> input2HostData(GetShapeSize(tensorShape), 0.0f);

    // input3: 参数 param
    std::vector<float> input3HostData(GetShapeSize(tensorShape));
    for (size_t i = 0; i < input3HostData.size(); i++) {
        input3HostData[i] = 0.5f;  // 模拟参数值
    }

    // input4: 学习率 lr = 0.001
    std::vector<float> input4HostData = {0.001f};

    // mul0_x: beta1 = 0.9
    std::vector<float> mul0_xHostData = {0.9f};

    // mul1_x: 1 - beta1 = 0.1
    std::vector<float> mul1_xHostData = {0.1f};

    // mul2_x: 1 - beta2 = 0.999
    std::vector<float> mul2_xHostData = {0.999f};

    // mul3_x: beta2 = 0.999
    std::vector<float> mul3_xHostData = {0.999f};

    // mul4_x: weight_decay = 0.0
    std::vector<float> mul4_xHostData = {0.0f};

    // add2_y: epsilon = 1e-8
    std::vector<float> add2_yHostData = {1e-8f};

    // 输出数据
    std::vector<float> output0HostData(GetShapeSize(tensorShape), 0.0f);
    std::vector<float> output1HostData(GetShapeSize(tensorShape), 0.0f);
    std::vector<float> output2HostData(GetShapeSize(tensorShape), 0.0f);

    // 创建输入 aclTensor
    ret = CreateAclTensor(input0HostData, tensorShape, &input0DeviceAddr, aclDataType::ACL_FLOAT, &input0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input1HostData, tensorShape, &input1DeviceAddr, aclDataType::ACL_FLOAT, &input1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input2HostData, tensorShape, &input2DeviceAddr, aclDataType::ACL_FLOAT, &input2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input3HostData, tensorShape, &input3DeviceAddr, aclDataType::ACL_FLOAT, &input3);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(input4HostData, scalarShape, &input4DeviceAddr, aclDataType::ACL_FLOAT, &input4);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(mul0_xHostData, scalarShape, &mul0_xDeviceAddr, aclDataType::ACL_FLOAT, &mul0_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(mul1_xHostData, scalarShape, &mul1_xDeviceAddr, aclDataType::ACL_FLOAT, &mul1_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(mul2_xHostData, scalarShape, &mul2_xDeviceAddr, aclDataType::ACL_FLOAT, &mul2_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(mul3_xHostData, scalarShape, &mul3_xDeviceAddr, aclDataType::ACL_FLOAT, &mul3_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(mul4_xHostData, scalarShape, &mul4_xDeviceAddr, aclDataType::ACL_FLOAT, &mul4_x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(add2_yHostData, scalarShape, &add2_yDeviceAddr, aclDataType::ACL_FLOAT, &add2_y);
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
    auto size = GetShapeSize(tensorShape);
    std::vector<float> resultData0(size, 0);
    std::vector<float> resultData1(size, 0);
    std::vector<float> resultData2(size, 0);

    ret = aclrtMemcpy(
        resultData0.data(), resultData0.size() * sizeof(float),
        output0DeviceAddr, size * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result0 from device to host failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(
        resultData1.data(), resultData1.size() * sizeof(float),
        output1DeviceAddr, size * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result1 from device to host failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(
        resultData2.data(), resultData2.size() * sizeof(float),
        output2DeviceAddr, size * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result2 from device to host failed. ERROR: %d\n", ret); return ret);

    // 打印部分结果
    LOG_PRINT("=== AdamApplyOneWithDecay Results ===\n");
    LOG_PRINT("Input shape: [%ld, %ld]\n", tensorShape[0], tensorShape[1]);
    LOG_PRINT("Output0 (v_new) sample[0]: %.6f\n", resultData0[0]);
    LOG_PRINT("Output1 (m_new) sample[0]: %.6f\n", resultData1[0]);
    LOG_PRINT("Output2 (param_new) sample[0]: %.6f\n", resultData2[0]);

    // 6. 释放aclTensor
    aclDestroyTensor(input0);
    aclDestroyTensor(input1);
    aclDestroyTensor(input2);
    aclDestroyTensor(input3);
    aclDestroyTensor(input4);
    aclDestroyTensor(mul0_x);
    aclDestroyTensor(mul1_x);
    aclDestroyTensor(mul2_x);
    aclDestroyTensor(mul3_x);
    aclDestroyTensor(mul4_x);
    aclDestroyTensor(add2_y);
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

    LOG_PRINT("=== AdamApplyOneWithDecay Test Completed Successfully ===\n");
    return 0;
}
