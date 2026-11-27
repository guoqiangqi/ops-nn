/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_gather.h"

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
                    aclDataType dataType, aclTensor** tensor, const std::vector<int64_t>& viewShape = {},
                    std::vector<int64_t> strides = {}, int64_t offset = 0)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    const auto& logicalShape = viewShape.empty() ? shape : viewShape;
    if (strides.empty()) {
        // 计算连续tensor的strides
        strides.resize(logicalShape.size(), 1);
        for (size_t i = logicalShape.size(); i > 1; --i) {
            strides[i - 2] = logicalShape[i - 1] * strides[i - 1];
        }
    }

    *tensor = aclCreateTensor(logicalShape.data(), logicalShape.size(), dataType, strides.data(), offset,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return *tensor != nullptr ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}

static int RunGather(const aclTensor* self, int64_t dim, const aclTensor* index, aclTensor* out, aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnGatherGetWorkspaceSize(self, dim, index, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGatherGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    std::unique_ptr<void, decltype(&aclrtFree)> workspace(workspaceAddr, aclrtFree);
    ret = aclnnGather(workspace.get(), workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGather failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

static int CheckRowBroadcast(aclrtStream stream, int64_t indexPadding, bool largerSource = false)
{
    constexpr int64_t rows = 16;
    constexpr int64_t heads = 4;
    constexpr int64_t channels = 32;
    constexpr int64_t rowWidth = heads * channels;
    constexpr int64_t elements = rows * rowWidth;
    constexpr float sentinel = -1.0F;
    const int64_t indexStorageSize = 2 * rows + indexPadding;
    const std::vector<int64_t> shape = {rows, heads, channels};
    const std::vector<int64_t> sourceShape = {largerSource ? 512 : rows, heads, channels};
    std::vector<float> source(GetShapeSize(sourceShape));
    std::iota(source.begin(), source.end(), 0.0F);
    std::vector<int64_t> rowIndices(indexStorageSize, 0);
    std::vector<float> expected(elements);
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t sourceRow = rows - 1 - row;
        rowIndices[2 * row + 1] = sourceRow;
        std::copy_n(source.begin() + sourceRow * rowWidth, rowWidth, expected.begin() + row * rowWidth);
    }
    std::vector<float> result(2 * elements, sentinel);

    struct DeviceTensor {
        void* addr = nullptr;
        aclTensor* desc = nullptr;
        ~DeviceTensor()
        {
            if (desc != nullptr) {
                aclDestroyTensor(desc);
            }
            if (addr != nullptr) {
                aclrtFree(addr);
            }
        }
    };
    DeviceTensor self, index, out, sharedOut;
    auto ret = CreateAclTensor(source, sourceShape, &self.addr, ACL_FLOAT, &self.desc);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(rowIndices, {indexStorageSize}, &index.addr, ACL_INT64, &index.desc, shape, {2, 0, 0}, 1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(result, {2 * elements}, &out.addr, ACL_FLOAT, &out.desc, shape,
                          {2 * rowWidth, 2 * channels, 2}, 1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = RunGather(self.desc, -3, index.desc, out.desc, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    const auto bytes = result.size() * sizeof(result[0]);
    ret = aclrtMemcpy(result.data(), bytes, out.addr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    for (int64_t i = 0; i < elements; ++i) {
        if (result[2 * i] != sentinel || result[2 * i + 1] != expected[i]) {
            LOG_PRINT("3D row-broadcast result or padding mismatch at element %ld\n", i);
            return ACL_ERROR_FAILURE;
        }
    }
    const int64_t strides[] = {rowWidth, channels, 1};
    sharedOut.desc = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides, 0, ACL_FORMAT_ND,
                                     sourceShape.data(), sourceShape.size(), self.addr);
    CHECK_RET(sharedOut.desc != nullptr, return ACL_ERROR_INVALID_PARAM);
    ret = RunGather(self.desc, -3, index.desc, sharedOut.desc, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    const auto sourceBytes = source.size() * sizeof(source[0]);
    ret = aclrtMemcpy(source.data(), sourceBytes, self.addr, sourceBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    CHECK_RET(std::equal(expected.begin(), expected.end(), source.begin()),
              LOG_PRINT("3D row-broadcast aliased output mismatch\n"); return ACL_ERROR_FAILURE);
    for (size_t i = expected.size(); i < source.size(); ++i) {
        if (source[i] != static_cast<float>(i)) {
            LOG_PRINT("3D row-broadcast changed source outside output at element %zu\n", i);
            return ACL_ERROR_FAILURE;
        }
    }
    return ACL_SUCCESS;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> selfShape = {4, 2};
    std::vector<int64_t> indexShape = {4, 2};
    std::vector<int64_t> outShape = {4, 2};
    void* selfDeviceAddr = nullptr;
    void* indexDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* index = nullptr;
    aclTensor* out = nullptr;
    std::vector<float> selfHostData = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int64_t> indexHostData = {0, 1, 2, 3, 3, 2, 1, 0};
    std::vector<float> outHostData(8, 0);
    int64_t dim = 0;
    // 创建self aclTensor
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建index aclTensor
    ret = CreateAclTensor(indexHostData, indexShape, &indexDeviceAddr, aclDataType::ACL_INT64, &index);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out aclTensor
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用两段式ACLNN接口并同步
    ret = RunGather(self, dim, index, out, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    // 6. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(self);
    aclDestroyTensor(index);
    aclDestroyTensor(out);

    // 7. 释放device资源
    aclrtFree(selfDeviceAddr);
    aclrtFree(indexDeviceAddr);
    aclrtFree(outDeviceAddr);
    // Cover strided row indices with and without spare backing storage.
    ret = CheckRowBroadcast(stream, 1);
    if (ret == ACL_SUCCESS) {
        ret = CheckRowBroadcast(stream, 0);
    }
    if (ret == ACL_SUCCESS) {
        ret = CheckRowBroadcast(stream, 1, true);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return ret;
}
