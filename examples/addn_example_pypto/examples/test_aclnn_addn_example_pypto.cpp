/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "aclnn_addn_example_pypto.h"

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
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<aclFloat16> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("addn_example_pypto result[%ld] is: %f\n", i, float(resultData[i]));
    }
}

// 端到端验证 pl.dynamic_input_dim：读回 shapeOut（动态输入张量0的 shape），断言等于 [1, COLS]。
// 返回非 0 会传给 main，使进程退出码非 0，从而让 --run_example 判定为失败。
int CheckShapeOut(const std::vector<int64_t>& shape, void** deviceAddr, int64_t expectDim0, int64_t expectDim1)
{
    auto size = GetShapeSize(shape);
    std::vector<int64_t> resultData(size > 0 ? size : 1, 0);
    auto ret = aclrtMemcpy(resultData.data(), size * sizeof(resultData[0]), *deviceAddr, size * sizeof(resultData[0]),
                           ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy shapeOut from device to host failed. ERROR: %d\n", ret); return -1);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("addn_example_pypto shapeOut[%ld] is: %ld\n", i, resultData[i]);
    }
    if (size != 2 || resultData[0] != expectDim0 || resultData[1] != expectDim1) {
        LOG_PRINT("dynamic_input_dim check FAILED: size=%ld\n", size);
        if (size == 2) {
            LOG_PRINT("  got [%ld, %ld], expected [%ld, %ld]\n", resultData[0], resultData[1], expectDim0, expectDim1);
        }
        return -1;
    }
    LOG_PRINT("dynamic_input_dim check PASSED: shapeOut = [%ld, %ld]\n", resultData[0], resultData[1]);
    return 0;
}

int Init(int32_t deviceId, aclrtStream* stream)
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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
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
    // 1. 初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出
    //    x: DYNAMIC 输入 —— N 个张量组成 aclTensorList；输出 y
    const int64_t N = 4;
    const int64_t COLS = 64;
    std::vector<aclTensor*> xTensors(N, nullptr);
    std::vector<void*> xDeviceAddrs(N, nullptr);
    for (int64_t i = 0; i < N; ++i) {
        std::vector<int64_t> shp = {1, COLS};
        std::vector<aclFloat16> data(COLS, aclFloat16(1.0F));
        ret = CreateAclTensor(data, shp, &xDeviceAddrs[i], aclDataType::ACL_FLOAT16, &xTensors[i]);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }
    aclTensorList* selfX = aclCreateTensorList(xTensors.data(), N);
    CHECK_RET(selfX != nullptr, LOG_PRINT("aclCreateTensorList failed\n"); return -1);

    aclTensor* out = nullptr;
    void* outDeviceAddr = nullptr;
    std::vector<int64_t> outShape = {1, COLS};
    std::vector<aclFloat16> outHostData(COLS, aclFloat16(0.0F));
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT16, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 输出 shapeOut: 动态输入张量0的 shape（[1, rank]，rank=2），用于验证 pl.dynamic_input_dim
    aclTensor* shapeOut = nullptr;
    void* shapeOutDeviceAddr = nullptr;
    std::vector<int64_t> shapeOutShape = {1, 2};
    std::vector<int64_t> shapeOutHostData(2, 0);
    ret = CreateAclTensor(shapeOutHostData, shapeOutShape, &shapeOutDeviceAddr, aclDataType::ACL_INT64, &shapeOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用aclnnAddnExamplePypto第一段接口（x 为 aclTensorList，N 为属性）
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnAddnExamplePyptoGetWorkspaceSize(selfX, N, out, shapeOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddnExamplePyptoGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 4. 调用aclnnAddnExamplePypto第二段接口
    ret = aclnnAddnExamplePypto(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddnExamplePypto failed. ERROR: %d\n", ret); return ret);

    // 5. 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 6. 取结果（N=4 行全为 1.0，故每个元素应为 4.0）
    PrintOutResult(outShape, &outDeviceAddr);

    // 6b. 端到端校验 pl.dynamic_input_dim：动态输入张量0为 [1, COLS]
    ret = CheckShapeOut(shapeOutShape, &shapeOutDeviceAddr, 1, COLS);
    CHECK_RET(ret == 0, LOG_PRINT("dynamic_input_dim end-to-end check FAILED\n"); return -1);

    // 7. 释放资源
    aclDestroyTensorList(selfX);
    aclDestroyTensor(out);
    aclDestroyTensor(shapeOut);
    for (int64_t i = 0; i < N; ++i) {
        aclrtFree(xDeviceAddrs[i]);
    }
    aclrtFree(outDeviceAddr);
    aclrtFree(shapeOutDeviceAddr);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
