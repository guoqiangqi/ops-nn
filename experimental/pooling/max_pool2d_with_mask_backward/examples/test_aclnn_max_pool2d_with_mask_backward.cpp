/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * Real forward -> backward e2e smoke test.
 *
 * The INT8 indices tensor produced by aclnnMaxPool2dWithMask is passed to
 * aclnnMaxPool2dWithMaskBackward without host-side rewriting.  The cases
 * cover the K>=2 argmax-prefix route, overlap accumulation, K==1 identity,
 * and K==1 MaxPoolWithArgmaxV1 mask route.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_max_pool2d_with_mask.h"
#include "aclnnop/aclnn_max_pool2d_with_mask_backward.h"

struct Case {
    const char* name;
    int64_t h;
    int64_t w;
    int64_t k;
    int64_t s;
    int64_t p;
};

struct DeviceTensor {
    void* addr = nullptr;
    aclTensor* tensor = nullptr;
};

static int64_t Numel(const std::vector<int64_t>& shape)
{
    int64_t value = 1;
    for (const int64_t dim : shape) {
        value *= dim;
    }
    return value;
}

static int64_t OutDim(int64_t input, int64_t kernel, int64_t stride, int64_t padding)
{
    return (input + 2 * padding - kernel) / stride + 1;
}

static bool CheckAcl(aclError status, const char* expression)
{
    if (status == ACL_SUCCESS) {
        return true;
    }
    std::printf("%s failed, status=%d\n", expression, static_cast<int>(status));
    return false;
}

static bool CreateTensor(const void* hostData, size_t bytes, const std::vector<int64_t>& shape,
                         aclDataType dtype, aclFormat format, DeviceTensor& result)
{
    if (!CheckAcl(aclrtMalloc(&result.addr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")) {
        return false;
    }
    if (!CheckAcl(aclrtMemcpy(result.addr, bytes, hostData, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D")) {
        return false;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    result.tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, format,
                                    shape.data(), shape.size(), result.addr);
    if (result.tensor == nullptr) {
        std::printf("aclCreateTensor failed\n");
        return false;
    }
    return true;
}

static void DestroyTensor(DeviceTensor& value)
{
    if (value.tensor != nullptr) {
        aclDestroyTensor(value.tensor);
        value.tensor = nullptr;
    }
    if (value.addr != nullptr) {
        aclrtFree(value.addr);
        value.addr = nullptr;
    }
}

static void CpuGolden(const Case& tc, const std::vector<float>& input, const std::vector<float>& gradOutput,
                      std::vector<float>& output, std::vector<float>& gradInput)
{
    const int64_t ho = OutDim(tc.h, tc.k, tc.s, tc.p);
    const int64_t wo = OutDim(tc.w, tc.k, tc.s, tc.p);
    output.assign(static_cast<size_t>(ho * wo), 0.0F);
    gradInput.assign(static_cast<size_t>(tc.h * tc.w), 0.0F);
    for (int64_t oh = 0; oh < ho; ++oh) {
        for (int64_t ow = 0; ow < wo; ++ow) {
            float best = -3.40282347e+38F;
            int64_t bestIndex = 0;
            for (int64_t kh = 0; kh < tc.k; ++kh) {
                const int64_t ih = oh * tc.s - tc.p + kh;
                if (ih < 0 || ih >= tc.h) {
                    continue;
                }
                for (int64_t kw = 0; kw < tc.k; ++kw) {
                    const int64_t iw = ow * tc.s - tc.p + kw;
                    if (iw < 0 || iw >= tc.w) {
                        continue;
                    }
                    const int64_t index = ih * tc.w + iw;
                    if (input[static_cast<size_t>(index)] > best) {
                        best = input[static_cast<size_t>(index)];
                        bestIndex = index;
                    }
                }
            }
            const int64_t outputIndex = oh * wo + ow;
            output[static_cast<size_t>(outputIndex)] = best;
            gradInput[static_cast<size_t>(bestIndex)] += gradOutput[static_cast<size_t>(outputIndex)];
        }
    }
}

static bool Compare(const std::vector<float>& actual, const std::vector<float>& expected, const char* tag)
{
    bool ok = true;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::fabs(actual[i] - expected[i]) > 1e-5F) {
            if (ok) {
                std::printf("%s mismatch[%zu]: actual=%f expected=%f\n", tag, i, actual[i], expected[i]);
            }
            ok = false;
        }
    }
    return ok;
}

static bool RunCase(const Case& tc, aclrtStream stream)
{
    const int64_t ho = OutDim(tc.h, tc.k, tc.s, tc.p);
    const int64_t wo = OutDim(tc.w, tc.k, tc.s, tc.p);
    const int64_t outputElements = ho * wo;
    const int64_t maskWidth = ((outputElements + 15) / 16 + 1) * 2 * 16;

    const std::vector<int64_t> inputShape = {1, 1, tc.h, tc.w};
    const std::vector<int64_t> outputShape = {1, 1, ho, wo};
    const std::vector<int64_t> indicesShape = {1, 1, tc.k * tc.k, maskWidth};
    const std::vector<int64_t> attr = {tc.k, tc.k};
    const std::vector<int64_t> stride = {tc.s, tc.s};
    const std::vector<int64_t> padding = {tc.p, tc.p};
    const std::vector<int64_t> dilation = {1, 1};

    std::vector<float> input(static_cast<size_t>(Numel(inputShape)));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i) * 0.125F - 1.0F;
    }
    // Break the monotonic pattern so overlap cases do not collapse to a
    // single corner-only scenario.
    if (input.size() > 9) {
        input[5] = 20.0F;
        input[9] = 17.0F;
    }
    std::vector<float> gradOutput(static_cast<size_t>(outputElements));
    for (size_t i = 0; i < gradOutput.size(); ++i) {
        gradOutput[i] = static_cast<float>(i + 1) * 0.25F;
    }
    std::vector<float> outputInit(static_cast<size_t>(outputElements), -777.0F);
    std::vector<int8_t> indicesInit(static_cast<size_t>(Numel(indicesShape)), static_cast<int8_t>(0xA5));
    std::vector<float> gradInputInit(input.size(), -999.0F);

    std::vector<float> outputGolden;
    std::vector<float> gradInputGolden;
    CpuGolden(tc, input, gradOutput, outputGolden, gradInputGolden);

    DeviceTensor inputTensor;
    DeviceTensor outputTensor;
    DeviceTensor indicesTensor;
    DeviceTensor gradOutputTensor;
    DeviceTensor gradInputTensor;
    aclIntArray* kernelArray = nullptr;
    aclIntArray* strideArray = nullptr;
    aclIntArray* paddingArray = nullptr;
    aclIntArray* dilationArray = nullptr;
    void* forwardWorkspace = nullptr;
    void* backwardWorkspace = nullptr;
    bool ok = false;

    if (!CreateTensor(input.data(), input.size() * sizeof(float), inputShape, ACL_FLOAT, ACL_FORMAT_NCHW,
                      inputTensor) ||
        !CreateTensor(outputInit.data(), outputInit.size() * sizeof(float), outputShape, ACL_FLOAT, ACL_FORMAT_NCHW,
                      outputTensor) ||
        !CreateTensor(indicesInit.data(), indicesInit.size(), indicesShape, ACL_INT8, ACL_FORMAT_NCHW,
                      indicesTensor) ||
        !CreateTensor(gradOutput.data(), gradOutput.size() * sizeof(float), outputShape, ACL_FLOAT, ACL_FORMAT_NCHW,
                      gradOutputTensor) ||
        !CreateTensor(gradInputInit.data(), gradInputInit.size() * sizeof(float), inputShape, ACL_FLOAT,
                      ACL_FORMAT_NCHW, gradInputTensor)) {
        goto cleanup;
    }

    kernelArray = aclCreateIntArray(attr.data(), attr.size());
    strideArray = aclCreateIntArray(stride.data(), stride.size());
    paddingArray = aclCreateIntArray(padding.data(), padding.size());
    dilationArray = aclCreateIntArray(dilation.data(), dilation.size());
    if (kernelArray == nullptr || strideArray == nullptr || paddingArray == nullptr || dilationArray == nullptr) {
        std::printf("aclCreateIntArray failed\n");
        goto cleanup;
    }

    {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        aclError status = aclnnMaxPool2dWithMaskGetWorkspaceSize(
            inputTensor.tensor, kernelArray, strideArray, paddingArray, dilationArray, false, outputTensor.tensor,
            indicesTensor.tensor, &workspaceSize, &executor);
        if (!CheckAcl(status, "forward GetWorkspaceSize")) {
            goto cleanup;
        }
        if (workspaceSize > 0 &&
            !CheckAcl(aclrtMalloc(&forwardWorkspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST),
                      "forward workspace malloc")) {
            goto cleanup;
        }
        if (!CheckAcl(aclnnMaxPool2dWithMask(forwardWorkspace, workspaceSize, executor, stream), "forward execute") ||
            !CheckAcl(aclrtSynchronizeStream(stream), "forward synchronize")) {
            goto cleanup;
        }
    }

    {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        aclError status = aclnnMaxPool2dWithMaskBackwardGetWorkspaceSize(
            gradOutputTensor.tensor, inputTensor.tensor, indicesTensor.tensor, kernelArray, strideArray, paddingArray,
            dilationArray, false, gradInputTensor.tensor, &workspaceSize, &executor);
        if (!CheckAcl(status, "backward GetWorkspaceSize")) {
            goto cleanup;
        }
        if (workspaceSize > 0 &&
            !CheckAcl(aclrtMalloc(&backwardWorkspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST),
                      "backward workspace malloc")) {
            goto cleanup;
        }
        if (!CheckAcl(aclnnMaxPool2dWithMaskBackward(backwardWorkspace, workspaceSize, executor, stream),
                      "backward execute") ||
            !CheckAcl(aclrtSynchronizeStream(stream), "backward synchronize")) {
            goto cleanup;
        }
    }

    {
        std::vector<float> outputActual(outputGolden.size());
        std::vector<float> gradInputActual(gradInputGolden.size());
        if (!CheckAcl(aclrtMemcpy(outputActual.data(), outputActual.size() * sizeof(float), outputTensor.addr,
                                  outputActual.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST),
                      "output memcpy D2H") ||
            !CheckAcl(aclrtMemcpy(gradInputActual.data(), gradInputActual.size() * sizeof(float), gradInputTensor.addr,
                                  gradInputActual.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST),
                      "gradInput memcpy D2H")) {
            goto cleanup;
        }
        ok = Compare(outputActual, outputGolden, "forward") &&
             Compare(gradInputActual, gradInputGolden, "backward");
    }

cleanup:
    if (forwardWorkspace != nullptr) aclrtFree(forwardWorkspace);
    if (backwardWorkspace != nullptr) aclrtFree(backwardWorkspace);
    if (kernelArray != nullptr) aclDestroyIntArray(kernelArray);
    if (strideArray != nullptr) aclDestroyIntArray(strideArray);
    if (paddingArray != nullptr) aclDestroyIntArray(paddingArray);
    if (dilationArray != nullptr) aclDestroyIntArray(dilationArray);
    DestroyTensor(inputTensor);
    DestroyTensor(outputTensor);
    DestroyTensor(indicesTensor);
    DestroyTensor(gradOutputTensor);
    DestroyTensor(gradInputTensor);
    std::printf("[%s] real forward->backward e2e: %s\n", tc.name, ok ? "PASS" : "FAIL");
    return ok;
}

int main()
{
    constexpr int32_t deviceId = 0;
    if (!CheckAcl(aclInit(nullptr), "aclInit") || !CheckAcl(aclrtSetDevice(deviceId), "aclrtSetDevice")) {
        return 1;
    }
    aclrtStream stream = nullptr;
    if (!CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream")) {
        return 1;
    }

    const std::vector<Case> cases = {
        {"k2s2_argmax_prefix", 4, 4, 2, 2, 0},
        {"k3s1p1_overlap", 4, 4, 3, 1, 1},
        {"k1_identity", 4, 5, 1, 1, 0},
        {"k1s2_v1_mask", 5, 5, 1, 2, 0},
    };
    int failed = 0;
    for (const Case& tc : cases) {
        if (!RunCase(tc, stream)) {
            ++failed;
        }
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    std::printf("real e2e summary: %zu/%zu PASS\n", cases.size() - failed, cases.size());
    return failed == 0 ? 0 : 1;
}
