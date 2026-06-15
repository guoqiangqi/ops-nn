/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_max_pool3_d.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

namespace {
int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto dim : shape) {
        shapeSize *= dim;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(T));
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
        shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, return 1);
    return ACL_SUCCESS;
}

int CopyDeviceTensorToHost(const std::vector<int64_t>& shape, void* deviceAddr, std::vector<float>* resultData)
{
    auto elementCount = GetShapeSize(shape);
    resultData->assign(elementCount, 0.0F);
    auto size = elementCount * static_cast<int64_t>(sizeof(float));
    auto ret = aclrtMemcpy(resultData->data(), size, deviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return ACL_SUCCESS;
}

bool CheckResult(const std::vector<float>& actual, const std::vector<float>& expected)
{
    if (actual.size() != expected.size()) {
        return false;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::fabs(actual[i] - expected[i]) > 1e-5F) {
            return false;
        }
    }
    return true;
}

struct MaxPool3DCase {
    std::string name;
    std::vector<int64_t> inputShape;
    std::vector<float> inputData;
    std::vector<int64_t> outputShape;
    std::vector<float> expectedData;
    std::vector<int64_t> ksize;
    std::vector<int64_t> strides;
    std::string padding;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilation;
    int64_t ceilMode = 0;
    std::string dataFormat;
};

int64_t NdhwcOffset(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t cIdx,
    const std::vector<int64_t>& shape)
{
    return (((nIdx * shape[1] + dIdx) * shape[2] + hIdx) * shape[3] + wIdx) * shape[4] + cIdx;
}

MaxPool3DCase MakeNdhwcVectorCase()
{
    constexpr int64_t c = 64;
    const std::vector<int64_t> inputShape = {1, 3, 3, 3, c};
    const std::vector<int64_t> outputShape = {1, 2, 2, 2, c};
    std::vector<float> inputData(GetShapeSize(inputShape), 0.0F);
    for (size_t i = 0; i < inputData.size(); ++i) {
        inputData[i] = static_cast<float>((i * 17U + 23U) % 97U) / 7.0F;
    }

    std::vector<float> expectedData(GetShapeSize(outputShape), 0.0F);
    for (int64_t od = 0; od < outputShape[1]; ++od) {
        for (int64_t oh = 0; oh < outputShape[2]; ++oh) {
            for (int64_t ow = 0; ow < outputShape[3]; ++ow) {
                for (int64_t cIdx = 0; cIdx < c; ++cIdx) {
                    bool hasValue = false;
                    float maxValue = 0.0F;
                    for (int64_t kd = 0; kd < 2; ++kd) {
                        for (int64_t kh = 0; kh < 2; ++kh) {
                            for (int64_t kw = 0; kw < 2; ++kw) {
                                const int64_t inputOffset = NdhwcOffset(0, od + kd, oh + kh, ow + kw, cIdx, inputShape);
                                if (!hasValue) {
                                    maxValue = inputData[inputOffset];
                                    hasValue = true;
                                } else if (inputData[inputOffset] > maxValue) {
                                    maxValue = inputData[inputOffset];
                                }
                            }
                        }
                    }
                    expectedData[NdhwcOffset(0, od, oh, ow, cIdx, outputShape)] = maxValue;
                }
            }
        }
    }

    return {"ndhwc_vector_c64",
        inputShape,
        inputData,
        outputShape,
        expectedData,
        {1, 2, 2, 2, 1},
        {1, 1, 1, 1, 1},
        "VALID",
        {0, 0, 0, 0, 0, 0},
        {1, 1, 1, 1, 1},
        0,
        "NDHWC"};
}

int RunCase(const MaxPool3DCase& testCase, aclrtStream stream)
{
    void* inputDeviceAddr = nullptr;
    void* outputDeviceAddr = nullptr;
    aclTensor* input = nullptr;
    aclTensor* output = nullptr;
    std::vector<float> outputHostData(GetShapeSize(testCase.outputShape), 0.0F);

    auto ret = CreateAclTensor(testCase.inputData, testCase.inputShape, &inputDeviceAddr, ACL_FLOAT, &input);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outputHostData, testCase.outputShape, &outputDeviceAddr, ACL_FLOAT, &output);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclIntArray* ksize = aclCreateIntArray(testCase.ksize.data(), testCase.ksize.size());
    CHECK_RET(ksize != nullptr, return 1);
    aclIntArray* strides = aclCreateIntArray(testCase.strides.data(), testCase.strides.size());
    CHECK_RET(strides != nullptr, return 1);
    aclIntArray* pads = aclCreateIntArray(testCase.pads.data(), testCase.pads.size());
    CHECK_RET(pads != nullptr, return 1);
    aclIntArray* dilation = aclCreateIntArray(testCase.dilation.data(), testCase.dilation.size());
    CHECK_RET(dilation != nullptr, return 1);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto padding = const_cast<char*>(testCase.padding.c_str());
    auto dataFormat = const_cast<char*>(testCase.dataFormat.c_str());
    ret = aclnnMaxPool3DGetWorkspaceSize(input, ksize, strides, padding, pads, dilation, testCase.ceilMode, dataFormat,
        output, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    ret = aclnnMaxPool3D(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<float> actualData;
    ret = CopyDeviceTensorToHost(testCase.outputShape, outputDeviceAddr, &actualData);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    bool passed = CheckResult(actualData, testCase.expectedData);

    aclDestroyIntArray(ksize);
    aclDestroyIntArray(strides);
    aclDestroyIntArray(pads);
    aclDestroyIntArray(dilation);
    aclDestroyTensor(input);
    aclDestroyTensor(output);
    aclrtFree(inputDeviceAddr);
    aclrtFree(outputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    return passed ? ACL_SUCCESS : 1;
}

std::vector<MaxPool3DCase> GetTestCases()
{
    std::vector<MaxPool3DCase> cases = {
        {"ndhwc_valid",
            {1, 2, 2, 2, 1},
            {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F},
            {1, 1, 1, 1, 1},
            {8.0F},
            {1, 2, 2, 2, 1},
            {1, 1, 1, 1, 1},
            "VALID",
            {0, 0, 0, 0, 0, 0},
            {1, 1, 1, 1, 1},
            0,
            "NDHWC"},
        {"ndhwc_same",
            {1, 2, 2, 2, 1},
            {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F},
            {1, 2, 2, 2, 1},
            {8.0F, 8.0F, 8.0F, 8.0F, 8.0F, 8.0F, 8.0F, 8.0F},
            {1, 2, 2, 2, 1},
            {1, 1, 1, 1, 1},
            "SAME",
            {0, 0, 0, 0, 0, 0},
            {1, 1, 1, 1, 1},
            0,
            "NDHWC"},
        {"ndhwc_valid_multi",
            {1, 3, 3, 3, 1},
            {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F,
                10.0F, 11.0F, 12.0F, 13.0F, 14.0F, 15.0F, 16.0F, 17.0F, 18.0F,
                19.0F, 20.0F, 21.0F, 22.0F, 23.0F, 24.0F, 25.0F, 26.0F, 27.0F},
            {1, 2, 2, 2, 1},
            {14.0F, 15.0F, 17.0F, 18.0F, 23.0F, 24.0F, 26.0F, 27.0F},
            {1, 2, 2, 2, 1},
            {1, 1, 1, 1, 1},
            "VALID",
            {0, 0, 0, 0, 0, 0},
            {1, 1, 1, 1, 1},
            0,
            "NDHWC"},
        {"ndhwc_calculated_pads",
            {1, 2, 2, 2, 1},
            {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F},
            {1, 3, 3, 3, 1},
            {1.0F, 2.0F, 2.0F, 3.0F, 4.0F, 4.0F, 3.0F, 4.0F, 4.0F,
                5.0F, 6.0F, 6.0F, 7.0F, 8.0F, 8.0F, 7.0F, 8.0F, 8.0F,
                5.0F, 6.0F, 6.0F, 7.0F, 8.0F, 8.0F, 7.0F, 8.0F, 8.0F},
            {1, 2, 2, 2, 1},
            {1, 1, 1, 1, 1},
            "CALCULATED",
            {1, 1, 1, 1, 1, 1},
            {1, 1, 1, 1, 1},
            0,
            "NDHWC"},
        {"ncdhw_valid",
            {1, 1, 2, 2, 2},
            {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F},
            {1, 1, 1, 1, 1},
            {8.0F},
            {1, 1, 2, 2, 2},
            {1, 1, 1, 1, 1},
            "VALID",
            {0, 0, 0, 0, 0, 0},
            {1, 1, 1, 1, 1},
            0,
            "NCDHW"},
    };
    cases.push_back(MakeNdhwcVectorCase());
    return cases;
}
}  // namespace

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    int failed = 0;
    for (const auto& testCase : GetTestCases()) {
        ret = RunCase(testCase, stream);
        if (ret != ACL_SUCCESS) {
            ++failed;
        }
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (failed != 0) {
        return 1;
    }
    return ACL_SUCCESS;
}
