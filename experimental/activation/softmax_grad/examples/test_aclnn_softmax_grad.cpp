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
#include <cmath>
#include <limits>
#include <unistd.h>
#include <chrono>      // 新增
#include <functional>  // 新增
#include <random>   // 新增：for std::mt19937 / uniform_real_distribution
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

// 非连续 strides 版本，仅 case_010 使用
template <typename T>
int CreateAclTensorWithStrides(const std::vector<T> &hostData, const std::vector<int64_t> &shape,
                               const std::vector<int64_t> &strides,
                               void **deviceAddr, aclDataType dataType, aclTensor **tensor)
{
    if (shape.size() != strides.size()) {
        LOG_PRINT("CreateAclTensorWithStrides: shape/strides size mismatch.\n");
        return ACL_ERROR_INVALID_PARAM;
    }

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

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensorWithStrides: aclCreateTensor failed.\n");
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

    //LOG_PRINT("SoftmaxBackwardGetWorkspaceSize success. workspaceSize = %lu bytes\n", workspaceSize);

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

// ================== ACLNN planned run: 复用 executor + workspace（用于公平计时） ==================

// ================== ACLNN planned run: 尝试复用 executor + workspace（若不支持则降级） ==================

struct SoftmaxBackwardPlan {
    uint64_t workspaceSize = 0;
    void *workspaceAddr = nullptr;

    // 注意：只有 repeatable==true 时，executor 才允许跨多次调用复用
    aclOpExecutor *executor = nullptr;
    bool repeatable = false;
    bool ready = false;
};

// 只做一次 GetWorkspaceSize，并尝试 set repeatable；失败则不报错，后续走“每次GetWorkspaceSize”的降级路径
int PrepareSoftmaxBackwardPlan(aclTensor *gradOutput, aclTensor *output, int64_t dim,
                               aclTensor *out, SoftmaxBackwardPlan &plan)
{
    plan.workspaceSize = 0;
    plan.workspaceAddr = nullptr;
    plan.executor = nullptr;
    plan.repeatable = false;
    plan.ready = false;

    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;

    auto ret = aclnnSoftmaxBackwardGetWorkspaceSize(gradOutput, output, dim, out, &ws, &exec);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("PrepareSoftmaxBackwardPlan: GetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }

    plan.workspaceSize = ws;
    plan.executor = exec;

    // 申请一次 workspace（后续尽量复用，避免每轮 malloc/free）
    if (plan.workspaceSize > 0) {
        ret = aclrtMalloc(&plan.workspaceAddr, plan.workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("PrepareSoftmaxBackwardPlan: allocate workspace failed. ERROR: %d\n", ret);
            return ret;
        }
    }

    // 尝试开启 repeatable（可能会失败：平台/算子不支持，这时不要当成 fatal）
    ret = aclSetAclOpExecutorRepeatable(plan.executor);
    if (ret == ACL_SUCCESS) {
        plan.repeatable = true;
        LOG_PRINT("PrepareSoftmaxBackwardPlan: repeatable ENABLED, workspaceSize=%lu\n",
                  plan.workspaceSize);
    } else {
        plan.repeatable = false;
        LOG_PRINT("PrepareSoftmaxBackwardPlan: repeatable NOT supported (ret=%d), "
                  "fallback to per-iter GetWorkspaceSize.\n", ret);
        // 注意：plan.executor 仍然保留，但只能“立刻用一次”（比如 warmup）
        // 后续循环里不要复用它！
    }

    plan.ready = true;
    return ACL_SUCCESS;
}

// 降级模式：每次迭代重新 GetWorkspaceSize 拿 executor，但 workspace 尽量复用
static inline int RunSoftmaxBackwardFallbackPerIter(aclTensor *gradOutput, aclTensor *output, int64_t dim,
                                                    aclTensor *out, SoftmaxBackwardPlan &plan,
                                                    aclrtStream stream)
{
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;

    auto ret = aclnnSoftmaxBackwardGetWorkspaceSize(gradOutput, output, dim, out, &ws, &exec);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("FallbackPerIter: GetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }

    // 如果某些情况下 ws 变大，扩容一次 workspace（一般同shape会固定）
    if (ws > plan.workspaceSize) {
        if (plan.workspaceAddr != nullptr) {
            (void)aclrtFree(plan.workspaceAddr);
            plan.workspaceAddr = nullptr;
        }
        plan.workspaceSize = ws;
        if (plan.workspaceSize > 0) {
            ret = aclrtMalloc(&plan.workspaceAddr, plan.workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) {
                LOG_PRINT("FallbackPerIter: realloc workspace failed. ERROR: %d\n", ret);
                return ret;
            }
        }
    }

    ret = aclnnSoftmaxBackward(plan.workspaceAddr, plan.workspaceSize, exec, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("FallbackPerIter: aclnnSoftmaxBackward failed. ERROR: %d\n", ret);
    }
    return ret;
}

// 主入口：repeatable 可用则复用 executor；否则走 per-iter GetWorkspaceSize
int RunSoftmaxBackwardPlanned(aclTensor *gradOutput, aclTensor *output, int64_t dim,
                              aclTensor *out, SoftmaxBackwardPlan &plan, aclrtStream stream)
{
    if (!plan.ready) {
        LOG_PRINT("RunSoftmaxBackwardPlanned: plan not ready.\n");
        return ACL_ERROR_INVALID_PARAM;
    }

    if (plan.repeatable) {
        auto ret = aclnnSoftmaxBackward(plan.workspaceAddr, plan.workspaceSize, plan.executor, stream);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("RunSoftmaxBackwardPlanned: aclnnSoftmaxBackward failed. ERROR: %d\n", ret);
        }
        return ret;
    }

    return RunSoftmaxBackwardFallbackPerIter(gradOutput, output, dim, out, plan, stream);
}

void DestroySoftmaxBackwardPlan(SoftmaxBackwardPlan &plan)
{
    // repeatable 开了才需要 destroy executor（接口在公共 Meta 列表里）:contentReference[oaicite:2]{index=2}
    if (plan.repeatable && plan.executor != nullptr) {
        (void)aclDestroyAclOpExecutor(plan.executor);
    }
    plan.executor = nullptr;

    if (plan.workspaceAddr != nullptr) {
        (void)aclrtFree(plan.workspaceAddr);
        plan.workspaceAddr = nullptr;
    }

    plan.workspaceSize = 0;
    plan.repeatable = false;
    plan.ready = false;
}


// ================== Host 侧参考实现与通用封装 ==================

// host 侧 softmax backward 参考实现（float），支持 dim 为负
void SoftmaxBackwardHostRefFloat(const std::vector<float> &gradOutput,
                                 const std::vector<float> &output,
                                 const std::vector<int64_t> &shape,
                                 int64_t dim,
                                 std::vector<float> &outRef)
{
    size_t rank = shape.size();
    if (rank == 0) {
        outRef.clear();
        return;
    }

    int64_t axis = dim;
    if (axis < 0) {
        axis += static_cast<int64_t>(rank);
    }
    if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
        LOG_PRINT("SoftmaxBackwardHostRefFloat: invalid dim %ld\n", dim);
        outRef.clear();
        return;
    }

    int64_t outer = 1;
    for (int64_t i = 0; i < axis; ++i) {
        outer *= shape[i];
    }
    int64_t axisSize = shape[axis];
    int64_t inner = 1;
    for (int64_t i = axis + 1; i < static_cast<int64_t>(rank); ++i) {
        inner *= shape[i];
    }

    int64_t total = GetShapeSize(shape);
    if (static_cast<int64_t>(gradOutput.size()) != total ||
        static_cast<int64_t>(output.size()) != total) {
        LOG_PRINT("SoftmaxBackwardHostRefFloat: input size mismatch.\n");
        outRef.clear();
        return;
    }

    outRef.assign(total, 0.0f);

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t in = 0; in < inner; ++in) {
            float sum = 0.0f;
            for (int64_t a = 0; a < axisSize; ++a) {
                int64_t idx = (o * axisSize + a) * inner + in;
                sum += gradOutput[idx] * output[idx];
            }
            for (int64_t a = 0; a < axisSize; ++a) {
                int64_t idx = (o * axisSize + a) * inner + in;
                outRef[idx] = output[idx] * (gradOutput[idx] - sum);
            }
        }
    }
}

// 简单计时工具：对给定函数多次运行求平均耗时（毫秒）
double BenchmarkMs(const std::function<void()> &fn, int warmup = 3, int iters = 10)
{
    for (int i = 0; i < warmup; ++i) {
        fn();
    }

    std::chrono::high_resolution_clock::time_point start =
        std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    std::chrono::high_resolution_clock::time_point end =
        std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    return ms / static_cast<double>(iters);
}


// 仅运行一次 softmax backward，并把结果拷回 host
int RunSoftmaxBackwardOnceFloat(const std::vector<float> &gradOutputHost,
                                const std::vector<float> &outputHost,
                                const std::vector<int64_t> &shape,
                                int64_t dim,
                                aclrtStream stream,
                                std::vector<float> &outHost,
                                const char *tag)
{
    int64_t elemCnt = GetShapeSize(shape);
    if (static_cast<int64_t>(gradOutputHost.size()) != elemCnt ||
        static_cast<int64_t>(outputHost.size()) != elemCnt) {
        LOG_PRINT("[%s] RunSoftmaxBackwardOnceFloat: host size mismatch\n", tag);
        return -1;
    }

    void *gradOutputDeviceAddr = nullptr;
    void *outputDeviceAddr = nullptr;
    void *outDeviceAddr = nullptr;
    aclTensor *gradOutput = nullptr;
    aclTensor *output = nullptr;
    aclTensor *out = nullptr;

    outHost.assign(elemCnt, 0.0f);

    int ret = CreateAclTensor(gradOutputHost, shape,
                              &gradOutputDeviceAddr, aclDataType::ACL_FLOAT, &gradOutput);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outputHost, shape,
                          &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outHost, shape,
                          &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = RunSoftmaxBackward(gradOutput, output, dim, out, stream);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] aclrtSynchronizeStream failed. ERROR: %d\n", tag, ret);
        goto FINAL;
    }

    ret = aclrtMemcpy(outHost.data(), outHost.size() * sizeof(float),
                      outDeviceAddr, elemCnt * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] copy result from device to host failed. ERROR: %d\n", tag, ret);
        goto FINAL;
    }

FINAL:
    DestroyTensorAndFree(gradOutput, gradOutputDeviceAddr);
    DestroyTensorAndFree(output, outputDeviceAddr);
    DestroyTensorAndFree(out, outDeviceAddr);
    return ret;
}

// NPU 结果 vs host 参考实现对比
int RunSoftmaxBackwardAndCheck(const std::vector<float> &gradOutputHost,
                               const std::vector<float> &outputHost,
                               const std::vector<int64_t> &shape,
                               int64_t dim,
                               aclrtStream stream,
                               const char *caseName,
                               float atol,
                               float rtol)
{
    std::vector<float> outHost;
    int ret = RunSoftmaxBackwardOnceFloat(gradOutputHost, outputHost, shape,
                                          dim, stream, outHost, caseName);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[%s] NPU run failed, ret = %d\n", caseName, ret);
        return ret;
    }

    std::vector<float> outRef;
    SoftmaxBackwardHostRefFloat(gradOutputHost, outputHost, shape, dim, outRef);
    if (outRef.empty() || outRef.size() != outHost.size()) {
        LOG_PRINT("[%s] host ref compute failed or size mismatch.\n", caseName);
        return -1;
    }

    float maxAbsDiff = 0.0f;
    float maxRelDiff = 0.0f;

    for (size_t i = 0; i < outHost.size(); ++i) {
        float ref = outRef[i];
        float val = outHost[i];
        float diff = std::fabs(val - ref);
        if (diff > maxAbsDiff) {
            maxAbsDiff = diff;
        }
        float denom = std::fabs(ref);
        if (denom > 0.0f) {
            float rel = diff / denom;
            if (rel > maxRelDiff) {
                maxRelDiff = rel;
            }
        }
    }

    LOG_PRINT("[%s] maxAbsDiff = %e, maxRelDiff = %e\n", caseName, maxAbsDiff, maxRelDiff);
    if (maxAbsDiff > atol && maxRelDiff > rtol) {
        LOG_PRINT("[%s] check FAILED: diff exceed tolerance (atol=%e, rtol=%e)\n",
                  caseName, atol, rtol);
        return -1;
    }

    LOG_PRINT("[%s] check PASSED.\n", caseName);
    return ACL_SUCCESS;
}

// ================== 原来的 001~004 用例 ==================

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

// case_005_float32_vector_check
// 同样输入跑两次，比对结果是否一致（确定性）
int Case005Float32VectorCheck(aclrtStream stream)
{
    LOG_PRINT("=== case_005_float32_vector_check START ===\n");

    std::vector<int64_t> shape = {4};
    int64_t dim = 0;

    std::vector<float> gradOut = {0.1f, -0.2f, 0.3f, -0.4f};
    // 合法 softmax 输出（和为 1）
    std::vector<float> y = {0.1f, 0.2f, 0.3f, 0.4f};

    std::vector<float> out1;
    std::vector<float> out2;
    float maxDiff = 0.0f;      // 提前到 goto 之前
    int ret = ACL_SUCCESS;     // 提前到 goto 之前

    ret = RunSoftmaxBackwardOnceFloat(gradOut, y, shape, dim, stream, out1,
                                      "case_005_run1");
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("case_005: first run failed, ret=%d\n", ret);
        goto FINAL;
    }

    ret = RunSoftmaxBackwardOnceFloat(gradOut, y, shape, dim, stream, out2,
                                      "case_005_run2");
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("case_005: second run failed, ret=%d\n", ret);
        goto FINAL;
    }

    if (out1.size() != out2.size()) {
        LOG_PRINT("case_005: size mismatch\n");
        ret = -1;
        goto FINAL;
    }

    for (size_t i = 0; i < out1.size(); ++i) {
        float diff = std::fabs(out1[i] - out2[i]);
        if (diff > maxDiff) {
            maxDiff = diff;
        }
    }

    LOG_PRINT("case_005: max diff between run1 & run2 = %e\n", maxDiff);
    if (maxDiff > 1e-7f) {
        LOG_PRINT("case_005: non-deterministic behavior detected.\n");
        ret = -1;
        goto FINAL;
    }

    LOG_PRINT("case_005: determinism check PASS.\n");
    ret = ACL_SUCCESS;

FINAL:
    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_005_float32_vector_check DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_005_float32_vector_check FAILED ===\n\n");
        return -1;
    }
}


// case_006_axis_variants_lastdim
// dim = -1 / 最后一维的行为检查
int Case006AxisVariantsLastDim(aclrtStream stream)
{
    LOG_PRINT("=== case_006_axis_variants_lastdim START ===\n");

    std::vector<int64_t> shape = {2, 3, 4};  // [N, C, L]
    int64_t dim = -1;                         // 最后一维

    int64_t elemCnt = GetShapeSize(shape);
    std::vector<float> gradOut(elemCnt, 0.0f);
    std::vector<float> y(elemCnt, 0.0f);

    for (int64_t i = 0; i < elemCnt; ++i) {
        gradOut[i] = static_cast<float>(i) * 0.01f;
    }

    // 每个 [n, c, :] 位置设置 softmax(1,2,3,4)
    float raw[4] = {1.f, 2.f, 3.f, 4.f};
    float exps[4];
    float sumExp = 0.f;
    for (int i = 0; i < 4; ++i) {
        exps[i] = std::exp(raw[i]);
        sumExp += exps[i];
    }
    for (int i = 0; i < 4; ++i) {
        exps[i] /= sumExp;
    }

    for (int n = 0; n < shape[0]; ++n) {
        for (int c = 0; c < shape[1]; ++c) {
            int64_t base = (n * shape[1] + c) * shape[2];
            for (int l = 0; l < shape[2]; ++l) {
                y[base + l] = exps[l];
            }
        }
    }

    int ret = RunSoftmaxBackwardAndCheck(gradOut, y, shape, dim, stream,
                                         "case_006_axis_variants_lastdim",
                                         1e-4f, 1e-4f);

    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_006_axis_variants_lastdim DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_006_axis_variants_lastdim FAILED ===\n\n");
        return -1;
    }
}

// case_007_large_tensor_stability
// 大张量稳定性（例如 [4096, 1024]）
int Case007LargeTensorStability(aclrtStream stream)
{
    LOG_PRINT("=== case_007_large_tensor_stability START ===\n");

    std::vector<int64_t> shape = {4096, 1024};
    int64_t dim = 1;

    int64_t elemCnt = GetShapeSize(shape);
    std::vector<float> gradOut(elemCnt);
    std::vector<float> y(elemCnt);

    // gradOut：简单周期性数据
    for (int64_t i = 0; i < elemCnt; ++i) {
        gradOut[i] = static_cast<float>((i % 113) - 56) * 0.01f;
    }

    // y：每行均匀分布（和为 1），对应 softmax(0,0,...) 的情况
    float val = 1.0f / static_cast<float>(shape[1]);
    for (int64_t i = 0; i < elemCnt; ++i) {
        y[i] = val;
    }

    int ret = RunSoftmaxBackwardAndCheck(gradOut, y, shape, dim, stream,
                                         "case_007_large_tensor_stability",
                                         5e-3f, 5e-3f);
    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_007_large_tensor_stability DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_007_large_tensor_stability FAILED ===\n\n");
        return -1;
    }
}

// case_008_extreme_logits_numerics
// y 来自极端 logits（接近 one-hot）
int Case008ExtremeLogitsNumerics(aclrtStream stream)
{
    LOG_PRINT("=== case_008_extreme_logits_numerics START ===\n");

    std::vector<int64_t> shape = {2, 4};
    int64_t dim = 1;

    std::vector<float> y = {
        0.9990f, 0.0005f, 0.0003f, 0.0002f,
        0.0001f, 0.0001f, 0.0002f, 0.9996f};

    std::vector<float> gradOut = {
        10.f, -5.f, 3.f, -8.f,
        -1.f, 2.f, -3.f, 4.f};

    int ret = RunSoftmaxBackwardAndCheck(gradOut, y, shape, dim, stream,
                                         "case_008_extreme_logits_numerics",
                                         1e-4f, 1e-4f);

    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_008_extreme_logits_numerics DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_008_extreme_logits_numerics FAILED ===\n\n");
        return -1;
    }
}

// case_009_3d_batched_input
// 三维输入 [N, C, L]，在 dim=1 上做 softmax
int Case0093DBatchedInput(aclrtStream stream)
{
    LOG_PRINT("=== case_009_3d_batched_input START ===\n");

    std::vector<int64_t> shape = {2, 3, 4};
    int64_t dim = 1;

    int64_t elemCnt = GetShapeSize(shape);
    std::vector<float> gradOut(elemCnt);
    std::vector<float> y(elemCnt);

    for (int64_t i = 0; i < elemCnt; ++i) {
        gradOut[i] = 0.01f * static_cast<float>((i % 17) - 8);
    }

    // y: 对每个 (n, l) 的 C 维做 softmax
    float raw[3] = {1.f, 0.f, -1.f};
    float exps[3];
    float sumExp = 0.f;
    for (int i = 0; i < 3; ++i) {
        exps[i] = std::exp(raw[i]);
        sumExp += exps[i];
    }
    for (int i = 0; i < 3; ++i) {
        exps[i] /= sumExp;
    }

    for (int n = 0; n < shape[0]; ++n) {
        for (int l = 0; l < shape[2]; ++l) {
            for (int c = 0; c < shape[1]; ++c) {
                int64_t idx = n * shape[1] * shape[2] + c * shape[2] + l;
                y[idx] = exps[c];
            }
        }
    }

    int ret = RunSoftmaxBackwardAndCheck(gradOut, y, shape, dim, stream,
                                         "case_009_3d_batched_input",
                                         1e-4f, 1e-4f);

    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_009_3d_batched_input DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_009_3d_batched_input FAILED ===\n\n");
        return -1;
    }
}

// case_010_non_contiguous_input
// 使用非 row-major strides 模拟“非连续”视图（这里只做跑通，不做 CPU 对比）
int Case010NonContiguousInput(aclrtStream stream)
{
    LOG_PRINT("=== case_010_non_contiguous_input START ===\n");

    // 逻辑 shape = [3, 2]，正常连续 strides = [2,1]，这里改成 [1,3] 作为非标准 strides
    std::vector<int64_t> shape = {3, 2};
    std::vector<int64_t> ncStrides = {1, 3};
    int64_t elemCnt = GetShapeSize(shape);

    void *gradOutputDeviceAddr = nullptr;
    void *outputDeviceAddr = nullptr;
    void *outDeviceAddr = nullptr;
    aclTensor *gradOutput = nullptr;
    aclTensor *output = nullptr;
    aclTensor *out = nullptr;

    std::vector<float> gradOutHost(elemCnt);
    std::vector<float> yHost(elemCnt);
    std::vector<float> outHost(elemCnt, 0.0f);

    for (int64_t i = 0; i < elemCnt; ++i) {
        gradOutHost[i] = 0.1f * static_cast<float>(i + 1);
        yHost[i] = 0.5f; // 不严格 softmax，这里只做跑通示例
    }

    int ret = CreateAclTensorWithStrides(gradOutHost, shape, ncStrides,
                                         &gradOutputDeviceAddr, aclDataType::ACL_FLOAT, &gradOutput);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(yHost, shape,
                          &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = CreateAclTensor(outHost, shape,
                          &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = RunSoftmaxBackward(gradOutput, output, /*dim*/1, out, stream);
    if (ret != ACL_SUCCESS) {
        goto FINAL;
    }

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("case_010: aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        goto FINAL;
    }

    ret = aclrtMemcpy(outHost.data(), outHost.size() * sizeof(float),
                      outDeviceAddr, elemCnt * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("case_010: copy result from device to host failed. ERROR: %d\n", ret);
        goto FINAL;
    }

    LOG_PRINT("case_010_non_contiguous_input result (first few):\n");
    for (int64_t i = 0; i < elemCnt; ++i) {
        LOG_PRINT("  out[%ld] = %f\n", i, outHost[i]);
    }

FINAL:
    DestroyTensorAndFree(gradOutput, gradOutputDeviceAddr);
    DestroyTensorAndFree(output, outputDeviceAddr);
    DestroyTensorAndFree(out, outDeviceAddr);

    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_010_non_contiguous_input DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_010_non_contiguous_input FAILED ===\n\n");
        return -1;
    }
}

// case_011_nan_inf_propagation
int Case011NanInfPropagation(aclrtStream stream)
{
    LOG_PRINT("=== case_011_nan_inf_propagation START ===\n");

    std::vector<int64_t> shape = {2, 3};
    int64_t dim = 1;

    using std::numeric_limits;
    float inf = numeric_limits<float>::infinity();
    float nan = numeric_limits<float>::quiet_NaN();

    std::vector<float> gradOut = {
        1.0f, inf, -1.0f,
        nan, 2.0f, -2.0f};

    std::vector<float> y = {
        0.2f, 0.3f, 0.5f,
        0.1f, 0.4f, 0.5f};

    std::vector<float> out;
    int ret = ACL_SUCCESS;         // 提前声明
    int64_t elemCnt = 0;           // 提前声明，避免 goto 跨初始化

    ret = RunSoftmaxBackwardOnceFloat(gradOut, y, shape, dim, stream,
                                      out, "case_011_nan_inf_propagation");
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("case_011: NPU run failed, ret = %d\n", ret);
        goto FINAL;
    }

    elemCnt = GetShapeSize(shape);
    for (int64_t i = 0; i < elemCnt; ++i) {
        float v = out[i];
        const char *cls = "finite";
        if (std::isnan(v)) {
            cls = "NaN";
        } else if (std::isinf(v)) {
            cls = "Inf";
        }
        LOG_PRINT("  out[%ld] = %f (%s)\n", i, v, cls);
    }

    LOG_PRINT("case_011: behavior depends on op spec propagation.\n");

FINAL:
    if (ret == ACL_SUCCESS) {
        LOG_PRINT("=== case_011_nan_inf_propagation DONE ===\n\n");
        return ACL_SUCCESS;
    } else {
        LOG_PRINT("=== case_011_nan_inf_propagation FAILED ===\n\n");
        return -1;
    }
}

// case_012_perf_cpu_vs_npu
// 使用大张量，比较 CPU 参考实现 与 NPU (aclnnSoftmaxBackward) 的精度和性能
// 严格对标 TBE 口径：
// 1) CPU: SoftmaxBackwardHostRefFloat
// 2) ACLNN End-to-End: (H2D memcpy + op + D2H memcpy)，不含每轮 create/destroy tensor，不含每轮 workspace malloc/free
// 3) ACLNN Device-only: 只 op + sync（输入只拷一次），workspace/executor 复用
int Case012PerfCpuVsNpu(aclrtStream stream)
{
    LOG_PRINT("=== case_012_perf_cpu_vs_npu START ===\n");

    std::vector<int64_t> shape = {4096, 1024};
    int64_t dim = 1;

    int64_t elemCnt = GetShapeSize(shape);
    size_t bytes = static_cast<size_t>(elemCnt) * sizeof(float);

    std::vector<float> gradOut(elemCnt);
    std::vector<float> y(elemCnt);
    std::vector<float> outTmp(elemCnt, 0.0f);
    std::vector<float> outNpu(elemCnt, 0.0f);

    for (int64_t i = 0; i < elemCnt; ++i) {
        gradOut[i] = static_cast<float>((i % 113) - 56) * 0.01f;
    }
    float val = 1.0f / static_cast<float>(shape[1]);
    for (int64_t i = 0; i < elemCnt; ++i) {
        y[i] = val;
    }

    LOG_PRINT("\n==== [SoftmaxGrad PERF - ACLNN] Case 0: shape=[%ld,%ld], axis=%ld ====\n",
              shape[0], shape[1], dim);

    int ret = RunSoftmaxBackwardAndCheck(gradOut, y, shape, dim, stream,
                                         "case_012_perf_cpu_vs_npu_check",
                                         5e-3f, 5e-3f);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("case_012: accuracy check FAILED, ret = %d\n", ret);
        LOG_PRINT("=== case_012_perf_cpu_vs_npu FAILED ===\n\n");
        return -1;
    }

    // CPU 参考
    std::vector<float> outCpu(elemCnt);
    double cpuMs = BenchmarkMs([&]() {
        SoftmaxBackwardHostRefFloat(gradOut, y, shape, dim, outCpu);
    }, 3, 10);
    LOG_PRINT("[CPU] SoftmaxBackward avg time: %.6f ms\n", cpuMs);

    // ======= 下面这些变量必须提前声明（在任何 goto 之前）=======
    void *gradDev = nullptr, *yDev = nullptr, *outDev = nullptr;
    aclTensor *gradTensor = nullptr, *yTensor = nullptr, *outTensor = nullptr;

    SoftmaxBackwardPlan plan;

    double npuE2EMs = 0.0;
    double totalMs = 0.0;
    int iters = 10;
    double npuOpOnlyMs = 0.0;

    aclrtEvent evStart = nullptr;
    aclrtEvent evEnd = nullptr;
    // ==========================================================

    // ---- 预创建 device tensor（地址固定，后续只 memcpy 数据）----
    ret = CreateAclTensor(gradOut, shape, &gradDev, aclDataType::ACL_FLOAT, &gradTensor);
    if (ret != ACL_SUCCESS) goto CLEANUP;

    ret = CreateAclTensor(y, shape, &yDev, aclDataType::ACL_FLOAT, &yTensor);
    if (ret != ACL_SUCCESS) goto CLEANUP;

    ret = CreateAclTensor(outTmp, shape, &outDev, aclDataType::ACL_FLOAT, &outTensor);
    if (ret != ACL_SUCCESS) goto CLEANUP;

    // ---- 准备 plan：repeatable 失败也不 fatal，自动降级 ----
    ret = PrepareSoftmaxBackwardPlan(gradTensor, yTensor, dim, outTensor, plan);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("case_012: PrepareSoftmaxBackwardPlan failed(ret=%d)\n", ret);
        goto CLEANUP;
    }

    // 非 repeatable：executor 只能“立刻用一次”，这里 warmup 一次后清空，避免误复用导致段错
    if (!plan.repeatable && plan.executor != nullptr) {
        (void)aclnnSoftmaxBackward(plan.workspaceAddr, plan.workspaceSize, plan.executor, stream);
        (void)aclrtSynchronizeStream(stream);
        plan.executor = nullptr; // 关键：绝对不要跨迭代复用
    }

    // ---- End-to-End（H2D memcpy + op + D2H memcpy，用 host chrono）----
    npuE2EMs = BenchmarkMs([&]() {
        (void)aclrtMemcpy(gradDev, bytes, gradOut.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        (void)aclrtMemcpy(yDev,    bytes, y.data(),       bytes, ACL_MEMCPY_HOST_TO_DEVICE);

        int r = RunSoftmaxBackwardPlanned(gradTensor, yTensor, dim, outTensor, plan, stream);
        if (r != ACL_SUCCESS) {
            LOG_PRINT("case_012: RunSoftmaxBackwardPlanned failed in e2e loop, ret=%d\n", r);
        }
        (void)aclrtSynchronizeStream(stream);

        (void)aclrtMemcpy(outNpu.data(), bytes, outDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }, 3, 10);

    LOG_PRINT("[ACLNN] End-to-End (H2D memcpy + op + D2H memcpy) avg time: %.6f ms, speedup=%.4fx\n",
              npuE2EMs, cpuMs / npuE2EMs);

    // ---- Device-only(op only)：用 aclrtEvent 计时 ----
    (void)aclrtMemcpy(gradDev, bytes, gradOut.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    (void)aclrtMemcpy(yDev,    bytes, y.data(),       bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    (void)aclrtSynchronizeStream(stream);

    ret = aclrtCreateEvent(&evStart);
    if (ret != ACL_SUCCESS) goto CLEANUP;
    ret = aclrtCreateEvent(&evEnd);
    if (ret != ACL_SUCCESS) goto CLEANUP;

    // warmup
    for (int i = 0; i < 3; ++i) {
        (void)RunSoftmaxBackwardPlanned(gradTensor, yTensor, dim, outTensor, plan, stream);
    }
    (void)aclrtSynchronizeStream(stream);

    totalMs = 0.0;
    for (int i = 0; i < iters; ++i) {
        (void)aclrtRecordEvent(evStart, stream);

        int r = RunSoftmaxBackwardPlanned(gradTensor, yTensor, dim, outTensor, plan, stream);
        if (r != ACL_SUCCESS) {
            LOG_PRINT("case_012: RunSoftmaxBackwardPlanned failed in op-only loop, ret=%d\n", r);
        }

        (void)aclrtRecordEvent(evEnd, stream);
        (void)aclrtSynchronizeEvent(evEnd);

        float one = 0.0f;
        (void)aclrtEventElapsedTime(&one, evStart, evEnd);
        totalMs += static_cast<double>(one);
    }

    npuOpOnlyMs = totalMs / static_cast<double>(iters);
    LOG_PRINT("[ACLNN] Device-only (op only, by event) avg time: %.6f ms, speedup=%.4fx\n",
              npuOpOnlyMs, cpuMs / npuOpOnlyMs);

    LOG_PRINT("=== case_012_perf_cpu_vs_npu DONE ===\n\n");
    ret = ACL_SUCCESS;

CLEANUP:
    if (evEnd != nullptr) {
        (void)aclrtDestroyEvent(evEnd);
        evEnd = nullptr;
    }
    if (evStart != nullptr) {
        (void)aclrtDestroyEvent(evStart);
        evStart = nullptr;
    }

    DestroySoftmaxBackwardPlan(plan);
    DestroyTensorAndFree(gradTensor, gradDev);
    DestroyTensorAndFree(yTensor, yDev);
    DestroyTensorAndFree(outTensor, outDev);

    return (ret == ACL_SUCCESS) ? ACL_SUCCESS : -1;
}


// ================== main ==================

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
    if (Case005Float32VectorCheck(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    if (Case006AxisVariantsLastDim(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    if (Case007LargeTensorStability(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    if (Case008ExtremeLogitsNumerics(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    if (Case0093DBatchedInput(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    if (Case010NonContiguousInput(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    if (Case011NanInfPropagation(stream) != ACL_SUCCESS) {
        allPassed = false;
    }
    // 新增：CPU vs NPU 性能对比用例
    if (Case012PerfCpuVsNpu(stream) != ACL_SUCCESS) {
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
