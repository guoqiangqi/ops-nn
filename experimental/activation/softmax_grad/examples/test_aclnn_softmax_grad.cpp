/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <vector>
#include <cstdint>
#include <unistd.h>
#include "acl/acl.h"
#include "aclnnop/aclnn_softmax_backward.h"

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto d : shape) {
        shapeSize *= d;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclInit failed. ERROR: %d\n", ret);
        return ret;
    }

    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        return ret;
    }

    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        return ret;
    }
    return ACL_SUCCESS;
}

void DeInit(int32_t deviceId, aclrtStream stream)
{
    if (stream != nullptr) {
        (void)aclrtDestroyStream(stream);
    }
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape,
                    void **deviceAddr, aclDataType dataType, aclTensor **tensor)
{
    int64_t elemCnt = GetShapeSize(shape);
    size_t size = elemCnt * sizeof(T);

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
        return ret;
    }

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        return ret;
    }

    // 连续 tensor 的 strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed.\n");
        return ACL_ERROR_BAD_ALLOC;
    }

    return ACL_SUCCESS;
}

void DestroyTensorAndFree(aclTensor *&tensor, void *&deviceAddr)
{
    if (tensor != nullptr) {
        (void)aclDestroyTensor(tensor);
        tensor = nullptr;
    }
    if (deviceAddr != nullptr) {
        (void)aclrtFree(deviceAddr);
        deviceAddr = nullptr;
    }
}

int RunSoftmaxBackward(aclTensor *gradOutput, aclTensor *output, int64_t dim,
                       aclTensor *out, aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto ret = aclnnSoftmaxBackwardGetWorkspaceSize(gradOutput, output, dim,
                                                    out, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnSoftmaxBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }

    LOG_PRINT("SoftmaxBackwardGetWorkspaceSize success. workspaceSize = %lu bytes\n", workspaceSize);

    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
            return ret;
        }
    }

    ret = aclnnSoftmaxBackward(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnSoftmaxBackward failed. ERROR: %d\n", ret);
    }

    if (workspaceAddr != nullptr) {
        (void)aclrtFree(workspaceAddr);
    }
    return ret;
}

// case_001_float32_normal: 与之前相同，打印结果并可人工校验
int Case001Float32Normal(aclrtStream stream)
{
    LOG_PRINT("=== case_001_float32_normal START ===\n");

    std::vector<int64_t> gradOutputShape = {4, 2};
    std::vector<int64_t> outputShape = {4, 2};
    std::vector<int64_t> outShape = {4, 2};

    void *gradOutputDeviceAddr = nullptr;
    void *outputDeviceAddr = nullptr;
    void *outDeviceAddr = nullptr;
    aclTensor *gradOutput = nullptr;
    aclTensor *output = nullptr;
    aclTensor *out = nullptr;

    // 构造与之前相同的数据
    std::vector<float> gradOutputHostData = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> outputHostData = {0.2f, 0.3f, 0.4f,
                                         0.8f, 0.7f, 0.6f,
                                         0.2f, 0.3f, 0.4f,
                                         0.8f, 0.7f, 0.6f};
    // 这里只用前 8 个
    outputHostData.resize(8);

    std::vector<float> outHostData(8, 0.0f);

    auto ret = CreateAclTensor(gradOutputHostData, gradOutputShape,
                               &gradOutputDeviceAddr, aclDataType::ACL_FLOAT, &gradOutput);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outputHostData, outputShape,
                          &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outHostData, outShape,
                          &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    {
        int64_t dim = 0;
        ret = RunSoftmaxBackward(gradOutput, output, dim, out, stream);
        if (ret != ACL_SUCCESS) {
            goto FINAL;
        }
    }

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        goto FINAL;
    }

    {
        int64_t size = GetShapeSize(outShape);
        std::vector<float> resultData(size, 0.0f);
        ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float),
                          outDeviceAddr, size * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
            goto FINAL;
        }

        LOG_PRINT("SoftmaxBackward float32 normal case result:\n");
        for (int64_t i = 0; i < size; ++i) {
            LOG_PRINT("  out[%ld] = %f\n", i, resultData[i]);
        }
    }

FINAL:
    DestroyTensorAndFree(gradOutput, gradOutputDeviceAddr);
    DestroyTensorAndFree(output, outputDeviceAddr);
    DestroyTensorAndFree(out, outDeviceAddr);

    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_001_float32_normal DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_001_float32_normal FAILED ===\n\n");
        return -1;
    }
}

// case_002_float16_normal: 只验证接口能成功跑通
int Case002Float16Normal(aclrtStream stream)
{
    LOG_PRINT("=== case_002_float16_normal START ===\n");

    std::vector<int64_t> shape = {4, 2};
    int64_t elemCnt = GetShapeSize(shape);

    void *gradOutputDeviceAddr = nullptr;
    void *outputDeviceAddr = nullptr;
    void *outDeviceAddr = nullptr;
    aclTensor *gradOutput = nullptr;
    aclTensor *output = nullptr;
    aclTensor *out = nullptr;

    // 用 uint16_t 作为 float16 的 bit 容器，0x3C00 是 1.0 的 half 精度编码
    std::vector<uint16_t> gradOutputHostData(elemCnt, 0x3C00);
    std::vector<uint16_t> outputHostData(elemCnt, 0x3C00);
    std::vector<uint16_t> outHostData(elemCnt, 0);

    auto ret = CreateAclTensor(gradOutputHostData, shape,
                               &gradOutputDeviceAddr, aclDataType::ACL_FLOAT16, &gradOutput);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outputHostData, shape,
                          &outputDeviceAddr, aclDataType::ACL_FLOAT16, &output);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outHostData, shape,
                          &outDeviceAddr, aclDataType::ACL_FLOAT16, &out);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    {
        int64_t dim = 0;
        ret = RunSoftmaxBackward(gradOutput, output, dim, out, stream);
        if (ret != ACL_SUCCESS) {
            goto FINAL;
        }
    }

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        goto FINAL;
    }

    LOG_PRINT("case_002_float16_normal run success.\n");

FINAL:
    DestroyTensorAndFree(gradOutput, gradOutputDeviceAddr);
    DestroyTensorAndFree(output, outputDeviceAddr);
    DestroyTensorAndFree(out, outDeviceAddr);

    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_002_float16_normal DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_002_float16_normal FAILED ===\n\n");
        return -1;
    }
}

// case_003_diff_input_dtype_abnormal: gradOutput=float32, output=double
int Case003DiffInputDtypeAbnormal(aclrtStream stream)
{
    (void)stream; // 这里只调用 GetWorkspaceSize，不真正执行第二段
    LOG_PRINT("=== case_003_diff_input_dtype_abnormal START ===\n");

    std::vector<int64_t> shape = {2, 3};
    int64_t elemCnt = GetShapeSize(shape);

    void *gradOutputDeviceAddr = nullptr;
    void *outputDeviceAddr = nullptr;
    void *outDeviceAddr = nullptr;
    aclTensor *gradOutput = nullptr;
    aclTensor *output = nullptr;
    aclTensor *out = nullptr;

    std::vector<float> gradOutputHostData(elemCnt, 1.0f);
    std::vector<double> outputHostData(elemCnt, 1.0);
    std::vector<float> outHostData(elemCnt, 0.0f);

    auto ret = CreateAclTensor(gradOutputHostData, shape,
                               &gradOutputDeviceAddr, aclDataType::ACL_FLOAT, &gradOutput);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outputHostData, shape,
                          &outputDeviceAddr, aclDataType::ACL_DOUBLE, &output);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outHostData, shape,
                          &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    {
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        int64_t dim = 0;
        ret = aclnnSoftmaxBackwardGetWorkspaceSize(gradOutput, output, dim,
                                                   out, &workspaceSize, &executor);
        if (ret == ACL_SUCCESS) {
            LOG_PRINT("Expected parameter invalid when input dtypes differ, but got SUCCESS.\n");
            ret = -1;
            goto FINAL;
        } else {
            LOG_PRINT("GetWorkspaceSize failed as expected for diff input dtypes, ret = %d\n", ret);
            // 对于本用例，只要不是 SUCCESS 就认为达到了预期
            ret = ACL_SUCCESS;
        }
    }

FINAL:
    DestroyTensorAndFree(gradOutput, gradOutputDeviceAddr);
    DestroyTensorAndFree(output, outputDeviceAddr);
    DestroyTensorAndFree(out, outDeviceAddr);

    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_003_diff_input_dtype_abnormal DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_003_diff_input_dtype_abnormal FAILED ===\n\n");
        return -1;
    }
}

// case_004_dim_invalid_abnormal: dim 越界
int Case004DimInvalidAbnormal(aclrtStream stream)
{
    (void)stream;
    LOG_PRINT("=== case_004_dim_invalid_abnormal START ===\n");

    std::vector<int64_t> shape = {2, 3};
    int64_t elemCnt = GetShapeSize(shape);

    void *gradOutputDeviceAddr = nullptr;
    void *outputDeviceAddr = nullptr;
    void *outDeviceAddr = nullptr;
    aclTensor *gradOutput = nullptr;
    aclTensor *output = nullptr;
    aclTensor *out = nullptr;

    std::vector<float> gradOutputHostData(elemCnt, 1.0f);
    std::vector<float> outputHostData(elemCnt, 0.5f);
    std::vector<float> outHostData(elemCnt, 0.0f);

    auto ret = CreateAclTensor(gradOutputHostData, shape,
                               &gradOutputDeviceAddr, aclDataType::ACL_FLOAT, &gradOutput);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outputHostData, shape,
                          &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outHostData, shape,
                          &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    {
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        // rank = 2，这里设置 dim = 2，属于越界
        int64_t dim = 2;
        ret = aclnnSoftmaxBackwardGetWorkspaceSize(gradOutput, output, dim,
                                                   out, &workspaceSize, &executor);
        if (ret == ACL_SUCCESS) {
            LOG_PRINT("Expected parameter invalid when dim out of range, but got SUCCESS.\n");
            ret = -1;
            goto FINAL;
        } else {
            LOG_PRINT("GetWorkspaceSize failed as expected for invalid dim, ret = %d\n", ret);
            ret = ACL_SUCCESS;
        }
    }

FINAL:
    DestroyTensorAndFree(gradOutput, gradOutputDeviceAddr);
    DestroyTensorAndFree(output, outputDeviceAddr);
    DestroyTensorAndFree(out, outDeviceAddr);

    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_004_dim_invalid_abnormal DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_004_dim_invalid_abnormal FAILED ===\n\n");
        return -1;
    }
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    int ret = Init(deviceId, &stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        return ret;
    }

    bool allPassed = true;

    if (Case001Float32Normal(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    if (Case002Float16Normal(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    if (Case003DiffInputDtypeAbnormal(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    if (Case004DimInvalidAbnormal(stream) != ACL_SUCCESS) {
        allPassed = false;
    }

    DeInit(deviceId, stream);

    if (!allPassed) {
        LOG_PRINT("Some cases FAILED in test_aclnn_softmax_grad examples.\n");
        return -1;
    }

    LOG_PRINT("All cases in test_aclnn_softmax_grad examples PASSED.\n");
    return 0;
}
