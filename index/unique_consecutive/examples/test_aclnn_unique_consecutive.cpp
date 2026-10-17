/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_unique_consecutive.h"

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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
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
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化, 参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. 构造输入与输出，需要根据API的接口自定义构造
    // 展平模式（dim=1000）去除连续重复元素，保留每段连续重复元素的第一个元素（Pre语义，对齐torch.unique_consecutive）
    // 输入含 +0/-0 混合段（IEEE754 中 +0 与 -0 数值相等，属同一段）：
    //   x = [1, +0, -0, -0, 2, 2, 3, 3]，连续等值段为 [1] [+0,-0,-0] [2,2] [3,3]
    // 期望输出（保留段首，Ascend950 AICore 路径 return_idx 仅支持 false，idx 不产出）：
    //   y      = [1, +0, 2, 3]（bits: 0x3F800000 0x00000000 0x40000000 0x40400000，
    //            +0/-0 段保留段首 +0；若保留段尾 -0 则 bits 为 0x80000000）
    //   counts = [1, 3, 2, 2]（各段长度，Post/Pre 语义下不变）
    // 输出个数 K=4 由计算决定，输出张量按满长度预分配，算子仅写入前 K 个有效元素
    std::vector<int64_t> selfShape = {8};
    std::vector<int64_t> valueShape = {8};
    std::vector<int64_t> inverseShape = {8};
    std::vector<int64_t> countsShape = {8};
    void* selfDeviceAddr = nullptr;
    void* valueDeviceAddr = nullptr;
    void* inverseDeviceAddr = nullptr;
    void* countsDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* valueOut = nullptr;
    aclTensor* inverseOut = nullptr;
    aclTensor* countsOut = nullptr;
    std::vector<float> selfHostData = {1.0f, 0.0f, -0.0f, -0.0f, 2.0f, 2.0f, 3.0f, 3.0f};
    std::vector<float> valueHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int64_t> inverseHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int64_t> countsHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    bool returnInverse = false;
    bool returnCounts = true;
    int64_t dim = 1000;

    // 创建self aclTensor
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建valueOut aclTensor
    ret = CreateAclTensor(valueHostData, valueShape, &valueDeviceAddr, aclDataType::ACL_FLOAT, &valueOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建inverseOut aclTensor
    ret = CreateAclTensor(inverseHostData, inverseShape, &inverseDeviceAddr, aclDataType::ACL_INT64, &inverseOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建countsOut aclTensor
    ret = CreateAclTensor(countsHostData, countsShape, &countsDeviceAddr, aclDataType::ACL_INT64, &countsOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnUniqueConsecutive第一段接口
    ret = aclnnUniqueConsecutiveGetWorkspaceSize(self, returnInverse, returnCounts, dim, valueOut, inverseOut,
                                                 countsOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnUniqueConsecutiveGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
    }
    // 调用aclnnUniqueConsecutive第二段接口
    ret = aclnnUniqueConsecutive(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnUniqueConsecutive failed. ERROR: %d\n", ret); return ret);
    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    // 输出个数 K 由计算决定（OutputShapeDependOnCompute），counts 每项均 >= 1 且算子仅写前 K 项，
    // 预分配区其余元素保持初始 0，因此可用 counts 中非零项个数推断 K
    auto size = GetShapeSize(valueShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), valueDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    std::vector<int64_t> countsData(GetShapeSize(countsShape), 0);
    ret = aclrtMemcpy(countsData.data(), countsData.size() * sizeof(countsData[0]), countsDeviceAddr,
                      countsData.size() * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy counts from device to host failed. ERROR: %d\n", ret); return ret);
    int64_t outNum = 0;
    while (outNum < static_cast<int64_t>(countsData.size()) && countsData[outNum] != 0) {
        outNum++;
    }
    LOG_PRINT("unique consecutive output num K = %ld\n", outNum);
    for (int64_t i = 0; i < outNum; i++) {
        uint32_t bits = 0;
        memcpy(&bits, &resultData[i], sizeof(bits));
        LOG_PRINT("result[%ld] is: %f (bits: 0x%08x)\n", i, resultData[i], bits);
    }
    for (int64_t i = 0; i < outNum; i++) {
        LOG_PRINT("counts[%ld] is: %ld\n", i, countsData[i]);
    }
    // 6. 结果校验（Pre 语义：y 保留段首元素位模式，counts 为各段长度）
    const std::vector<float> expectedY = {1.0f, 0.0f, 2.0f, 3.0f};
    const std::vector<int64_t> expectedCounts = {1, 3, 2, 2};
    bool checkOk = (outNum == static_cast<int64_t>(expectedY.size()));
    for (int64_t i = 0; checkOk && i < outNum; i++) {
        uint32_t gotBits = 0;
        uint32_t expBits = 0;
        memcpy(&gotBits, &resultData[i], sizeof(gotBits));
        memcpy(&expBits, &expectedY[i], sizeof(expBits));
        checkOk = (gotBits == expBits) && (countsData[i] == expectedCounts[i]);
    }
    if (!checkOk) {
        LOG_PRINT("check result failed, expected y = [1, +0, 2, 3] (bits 0x3F800000/0x00000000/0x40000000/0x40400000),"
                  " counts = [1, 3, 2, 2]\n");
        return 1;
    }
    LOG_PRINT("check result success: y keeps the first element of each consecutive group (Pre semantics),"
              " +0/-0 group keeps leading +0\n");

    // 7. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
    aclDestroyTensor(self);
    aclDestroyTensor(valueOut);
    aclDestroyTensor(inverseOut);
    aclDestroyTensor(countsOut);

    // 8.释放device资源，需要根据具体API的接口定义修改
    aclrtFree(selfDeviceAddr);
    aclrtFree(valueDeviceAddr);
    aclrtFree(inverseDeviceAddr);
    aclrtFree(countsDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
