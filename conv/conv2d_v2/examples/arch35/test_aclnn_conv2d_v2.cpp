/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_conv2d_v2.cpp
 * \brief
 */

#include <iostream>
#include <memory>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_convolution.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
    do {                                  \
        if (!(cond)) {                    \
            Finalize(deviceId, stream);   \
            return_expr;                  \
        }                                 \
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
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_NCHW,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream& stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

void ComputeGoldenNCHW(const std::vector<float>& fmap, const std::vector<float>& weight,
                       const std::vector<float>& bias, std::vector<float>& golden,
                       int batch, int cin, int hi, int wi, int co, int kh, int kw,
                       int strideH, int strideW, int padTop, int padLeft, int groups)
{
    int ho = (hi + 2 * padTop - kh) / strideH + 1;
    int wo = (wi + 2 * padLeft - kw) / strideW + 1;
    int cinPerG = cin / groups;
    int coPerG = co / groups;
    golden.assign(batch * co * ho * wo, 0.0f);
    for (int n = 0; n < batch; n++) {
        for (int c = 0; c < co; c++) {
            int g = c / coPerG;
            int ciStart = g * cinPerG;
            for (int h = 0; h < ho; h++) {
                for (int w = 0; w < wo; w++) {
                    float sum = bias[c];
                    for (int kh_i = 0; kh_i < kh; kh_i++) {
                        for (int kw_i = 0; kw_i < kw; kw_i++) {
                            int ih = h * strideH + kh_i - padTop;
                            int iw = w * strideW + kw_i - padLeft;
                            if (ih >= 0 && ih < hi && iw >= 0 && iw < wi) {
                                int ci = ciStart;
                                float fv = fmap[((n * cin + ci) * hi + ih) * wi + iw];
                                float wv = weight[((c * cinPerG + 0) * kh + kh_i) * kw + kw_i];
                                sum += fv * wv;
                            }
                        }
                    }
                    golden[((n * co + c) * ho + h) * wo + w] = sum;
                }
            }
        }
    }
}

void ComputeGoldenNHWC(const std::vector<float>& fmap, const std::vector<float>& weight,
                       const std::vector<float>& bias, std::vector<float>& golden,
                       int batch, int cin, int hi, int wi, int co, int kh, int kw,
                       int strideH, int strideW, int padTop, int padLeft, int groups)
{
    int ho = (hi + 2 * padTop - kh) / strideH + 1;
    int wo = (wi + 2 * padLeft - kw) / strideW + 1;
    int cinPerG = cin / groups;
    int coPerG = co / groups;
    golden.assign(batch * ho * wo * co, 0.0f);
    for (int n = 0; n < batch; n++) {
        for (int h = 0; h < ho; h++) {
            for (int w = 0; w < wo; w++) {
                for (int c = 0; c < co; c++) {
                    int g = c / coPerG;
                    int ciStart = g * cinPerG;
                    float sum = bias[c];
                    for (int kh_i = 0; kh_i < kh; kh_i++) {
                        for (int kw_i = 0; kw_i < kw; kw_i++) {
                            int ih = h * strideH + kh_i - padTop;
                            int iw = w * strideW + kw_i - padLeft;
                            if (ih >= 0 && ih < hi && iw >= 0 && iw < wi) {
                                int ci = ciStart;
                                float fv = fmap[((n * hi + ih) * wi + iw) * cin + ci];
                                float wv = weight[((kh_i * kw + kw_i) * cinPerG + 0) * co + c];
                                sum += fv * wv;
                            }
                        }
                    }
                    golden[((n * ho + h) * wo + w) * co + c] = sum;
                }
            }
        }
    }
}

bool CompareResult(const std::vector<float>& result, const std::vector<float>& golden, float eps)
{
    if (result.size() != golden.size()) {
        LOG_PRINT("FAIL: size mismatch result=%zu golden=%zu\n", result.size(), golden.size());
        return false;
    }
    int failCount = 0;
    for (size_t i = 0; i < result.size(); i++) {
        if (std::fabs(result[i] - golden[i]) > eps) {
            if (failCount < 10) {
                LOG_PRINT("FAIL: result[%zu]=%f golden[%zu]=%f diff=%f\n",
                          i, result[i], i, golden[i], std::fabs(result[i] - golden[i]));
            }
            failCount++;
        }
    }
    if (failCount == 0) {
        LOG_PRINT("PASS: all %zu elements match (eps=%f)\n", result.size(), eps);
        return true;
    } else {
        LOG_PRINT("FAIL: %d/%zu elements mismatch\n", failCount, result.size());
        return false;
    }
}

template <typename T>
int CreateAclTensorFmt(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                       aclDataType dataType, aclFormat format, aclTensor** tensor)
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
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, format,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int aclnnConvolutionTest(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> shapeInput = {2, 2, 2, 2};
    std::vector<int64_t> shapeWeight = {1, 2, 1, 1};
    std::vector<int64_t> shapeResult = {2, 1, 2, 2};
    std::vector<int64_t> convStrides;
    std::vector<int64_t> convPads;
    std::vector<int64_t> convOutPads;
    std::vector<int64_t> convDilations;

    void* deviceDataA = nullptr;
    void* deviceDataB = nullptr;
    void* deviceDataResult = nullptr;

    aclTensor* input = nullptr;
    aclTensor* weight = nullptr;
    aclTensor* result = nullptr;
    std::vector<float> inputData(GetShapeSize(shapeInput), 1);
    std::vector<float> weightData(GetShapeSize(shapeWeight), 1);
    std::vector<float> outputData(GetShapeSize(shapeResult), 1);
    convStrides = {1, 1, 1, 1};
    convPads = {0, 0, 0, 0};
    convOutPads = {0, 0, 0, 0};
    convDilations = {1, 1, 1, 1};

    // 创建input aclTensor
    ret = CreateAclTensor(inputData, shapeInput, &deviceDataA, aclDataType::ACL_FLOAT, &input);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> inputTensorPtr(input, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataAPtr(deviceDataA, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // 创建weight aclTensor
    ret = CreateAclTensor(weightData, shapeWeight, &deviceDataB, aclDataType::ACL_FLOAT, &weight);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> weightTensorPtr(weight, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataBPtr(deviceDataB, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // 创建out aclTensor
    ret = CreateAclTensor(outputData, shapeResult, &deviceDataResult, aclDataType::ACL_FLOAT, &result);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outputTensorPtr(result, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> deviceDataResultPtr(deviceDataResult, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    aclIntArray* strides = aclCreateIntArray(convStrides.data(), 2);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> stridesPtr(strides, aclDestroyIntArray);
    CHECK_FREE_RET(strides != nullptr, return ACL_ERROR_INTERNAL_ERROR);
    aclIntArray* pads = aclCreateIntArray(convPads.data(), 2);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> padsPtr(pads, aclDestroyIntArray);
    CHECK_FREE_RET(pads != nullptr, return ACL_ERROR_INTERNAL_ERROR);
    aclIntArray* outPads = aclCreateIntArray(convOutPads.data(), 2);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> outPadsPtr(outPads, aclDestroyIntArray);
    CHECK_FREE_RET(outPads != nullptr, return ACL_ERROR_INTERNAL_ERROR);
    aclIntArray* dilations = aclCreateIntArray(convDilations.data(), 2);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> dilationsPtr(dilations, aclDestroyIntArray);
    CHECK_FREE_RET(dilations != nullptr, return ACL_ERROR_INTERNAL_ERROR);

    // 3. 调用CANN算子库API，需要修改为具体的API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnConvolution第一段接口
    ret = aclnnConvolutionGetWorkspaceSize(input, weight, nullptr, strides, pads, dilations, false, outPads, 1, result,
                                           1, &workspaceSize, &executor);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolutionGetWorkspaceSize failed. ERROR: %d\n", ret);
                   return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }
    // 调用aclnnConvolution第二段接口
    ret = aclnnConvolution(workspaceAddr, workspaceSize, executor, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolution failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(shapeResult);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceDataResult,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
                   return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    return ACL_SUCCESS;
}

int DepthwiseConvTest(int32_t deviceId, aclrtStream& stream, bool isNhwc)
{
    const char* fmtName = isNhwc ? "NHWC" : "NCHW";
    LOG_PRINT("\n========== Depthwise Conv2d_v2 %s Test ==========\n", fmtName);

    // 参数: batch=1, ci=16=groups, co=16, kh=kw=3, stride=1, pad=1
    const int batch = 1, cin = 16, co = 16, groups = 16;
    const int hi = 16, wi = 16, kh = 3, kw = 3;
    const int strideH = 1, strideW = 1, padTop = 1, padLeft = 1;
    const int ho = (hi + 2 * padTop - kh) / strideH + 1;
    const int wo = (wi + 2 * padLeft - kw) / strideW + 1;

    LOG_PRINT("shape: batch=%d ci=%d co=%d hi=%d wi=%d kh=%d kw=%d groups=%d ho=%d wo=%d\n",
              batch, cin, co, hi, wi, kh, kw, groups, ho, wo);

    // 构造 shape (NHWC: fmap=NHWC, weight=HWCN, output=NHWC; NCHW: fmap/weight/output=NCHW)
    std::vector<int64_t> shapeInput, shapeWeight, shapeResult;
    aclFormat fmapFmt, weightFmt, outputFmt;
    if (isNhwc) {
        shapeInput = {batch, hi, wi, cin};
        shapeWeight = {kh, kw, cin / groups, co};
        shapeResult = {batch, ho, wo, co};
        fmapFmt = ACL_FORMAT_NHWC;
        weightFmt = ACL_FORMAT_HWCN;
        outputFmt = ACL_FORMAT_NHWC;
    } else {
        shapeInput = {batch, cin, hi, wi};
        shapeWeight = {co, cin / groups, kh, kw};
        shapeResult = {batch, co, ho, wo};
        fmapFmt = ACL_FORMAT_NCHW;
        weightFmt = ACL_FORMAT_NCHW;
        outputFmt = ACL_FORMAT_NCHW;
    }

    // 填充确定性数据
    int64_t inputSize = GetShapeSize(shapeInput);
    int64_t weightSize = GetShapeSize(shapeWeight);
    int64_t resultSize = GetShapeSize(shapeResult);
    std::vector<float> inputData(inputSize);
    std::vector<float> weightData(weightSize, 0.5f);
    std::vector<float> biasData(co);
    std::vector<float> outputData(resultSize, 0);

    // fmap: 按通道/空间位置生成确定性值
    for (int n = 0; n < batch; n++) {
        for (int c = 0; c < cin; c++) {
            for (int h = 0; h < hi; h++) {
                for (int w = 0; w < wi; w++) {
                    float val = (c * 7 + h * 3 + w) * 0.1f;
                    if (isNhwc) {
                        inputData[((n * hi + h) * wi + w) * cin + c] = val;
                    } else {
                        inputData[((n * cin + c) * hi + h) * wi + w] = val;
                    }
                }
            }
        }
    }
    // bias: bias[c] = c * 0.01
    for (int c = 0; c < co; c++) {
        biasData[c] = c * 0.01f;
    }

    // 计算 golden
    std::vector<float> golden;
    if (isNhwc) {
        ComputeGoldenNHWC(inputData, weightData, biasData, golden,
                          batch, cin, hi, wi, co, kh, kw, strideH, strideW, padTop, padLeft, groups);
    } else {
        ComputeGoldenNCHW(inputData, weightData, biasData, golden,
                          batch, cin, hi, wi, co, kh, kw, strideH, strideW, padTop, padLeft, groups);
    }

    // 创建 device tensor
    void* deviceDataA = nullptr;
    void* deviceDataB = nullptr;
    void* deviceDataBias = nullptr;
    void* deviceDataResult = nullptr;
    aclTensor* input = nullptr;
    aclTensor* weight = nullptr;
    aclTensor* bias = nullptr;
    aclTensor* result = nullptr;

    auto ret = CreateAclTensorFmt(inputData, shapeInput, &deviceDataA, ACL_FLOAT, fmapFmt, &input);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensorFmt(weightData, shapeWeight, &deviceDataB, ACL_FLOAT, weightFmt, &weight);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> biasShape = {co};
    ret = CreateAclTensorFmt(biasData, biasShape, &deviceDataBias, ACL_FLOAT, ACL_FORMAT_ND, &bias);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensorFmt(outputData, shapeResult, &deviceDataResult, ACL_FLOAT, outputFmt, &result);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // strides/pads/dilations
    std::vector<int64_t> convStrides = isNhwc ?
        std::vector<int64_t>{1, strideH, strideW, 1} : std::vector<int64_t>{1, 1, strideH, strideW};
    std::vector<int64_t> convPads = {padTop, padTop, padLeft, padLeft};
    std::vector<int64_t> convOutPads = {0, 0, 0, 0};
    std::vector<int64_t> convDilations = {1, 1, 1, 1};

    aclIntArray* strides = aclCreateIntArray(convStrides.data(), convStrides.size());
    aclIntArray* pads = aclCreateIntArray(convPads.data(), convPads.size());
    aclIntArray* outPads = aclCreateIntArray(convOutPads.data(), convOutPads.size());
    aclIntArray* dilations = aclCreateIntArray(convDilations.data(), convDilations.size());

    // 调用 aclnnConvolution (groups 为第 9 个参数)
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnConvolutionGetWorkspaceSize(input, weight, bias, strides, pads, dilations, false,
                                           outPads, groups, result, 1, &workspaceSize, &executor);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);
    }
    ret = aclnnConvolution(workspaceAddr, workspaceSize, executor, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolution failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // 读回结果
    std::vector<float> resultData(resultSize, 0);
    ret = aclrtMemcpy(resultData.data(), resultSize * sizeof(float), deviceDataResult,
                      resultSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // 打印前 10 个结果与 golden (调试)
    LOG_PRINT("First 10 results: ");
    for (int i = 0; i < 10 && i < resultSize; i++) {
        LOG_PRINT("%.4f ", resultData[i]);
    }
    LOG_PRINT("\n");
    LOG_PRINT("First 10 golden: ");
    for (int i = 0; i < 10 && i < (int)golden.size(); i++) {
        LOG_PRINT("%.4f ", golden[i]);
    }
    LOG_PRINT("\n");

    // golden 比对
    bool pass = CompareResult(resultData, golden, 1e-3f);
    LOG_PRINT("%s %s Test: %s\n", pass ? "PASS" : "FAIL", fmtName, pass ? "SUCCESS" : "MISMATCH");

    // 释放资源
    aclrtFree(deviceDataA);
    aclrtFree(deviceDataB);
    aclrtFree(deviceDataBias);
    aclrtFree(deviceDataResult);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclDestroyTensor(input);
    aclDestroyTensor(weight);
    aclDestroyTensor(bias);
    aclDestroyTensor(result);
    aclDestroyIntArray(strides);
    aclDestroyIntArray(pads);
    aclDestroyIntArray(outPads);
    aclDestroyIntArray(dilations);

    return pass ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnConvolutionTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolutionTest failed. ERROR: %d\n", ret); return ret);

    // depthwise NCHW 与 NHWC 路径验证
    ret = DepthwiseConvTest(deviceId, stream, false);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("NCHW depthwise test failed. ERROR: %d\n", ret); return ret);
    ret = DepthwiseConvTest(deviceId, stream, true);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("NHWC depthwise test failed. ERROR: %d\n", ret); return ret);

    Finalize(deviceId, stream);
    return 0;
}