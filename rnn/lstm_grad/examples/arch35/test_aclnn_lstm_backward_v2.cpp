/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_lstm_backward_v2.cpp
 * \brief aclnnLstmBackwardV2 调用示例：单层、定长、fp32。
 *
 * 七个存档输入（i、j、f、o、h、c、tanhc）在真实用法中来自同一形状的 aclnnLstmV2 调用，不需要任何重排。
 * 本示例为保持自包含而直接分配它们；要跑出有意义的数值，请把 aclnnLstmV2 的对应输出接过来。
 *
 * dy 与 dh / dc 是三个不同的梯度：dy 对输出序列、每步都有；dh / dc 对返回的最终状态。
 */

#include <cstdio>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_lstm_backward_v2.h"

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

namespace {

constexpr int64_t TIME_STEP = 4;
constexpr int64_t BATCH = 8;
constexpr int64_t INPUT_SIZE = 16;
constexpr int64_t HIDDEN_SIZE = 32;
constexpr int64_t NUM_LAYERS = 1;
constexpr int64_t GATES = 4;
constexpr size_t ARCHIVE_COUNT = 7;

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
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

int CreateAclTensor(const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclTensor** tensor)
{
    const auto size = GetShapeSize(shape) * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void PrintFirstElements(const std::string& name, const std::vector<int64_t>& shape, void* deviceAddr, int64_t count)
{
    const auto size = GetShapeSize(shape);
    std::vector<float> hostData(size, 0.0F);
    auto ret = aclrtMemcpy(hostData.data(), hostData.size() * sizeof(float), deviceAddr, size * sizeof(float),
                           ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy %s failed. ERROR: %d\n", name.c_str(), ret); return );
    LOG_PRINT("%s[0:%ld] =", name.c_str(), count);
    for (int64_t i = 0; i < count && i < size; ++i) {
        LOG_PRINT(" %f", hostData[i]);
    }
    LOG_PRINT("\n");
}

} // namespace

int main()
{
    aclrtStream stream = nullptr;
    auto ret = Init(0, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

    const std::vector<int64_t> inputShape = {TIME_STEP, BATCH, INPUT_SIZE};
    const std::vector<int64_t> weightIhShape = {GATES * HIDDEN_SIZE, INPUT_SIZE};
    const std::vector<int64_t> weightHhShape = {GATES * HIDDEN_SIZE, HIDDEN_SIZE};
    const std::vector<int64_t> biasShape = {GATES * HIDDEN_SIZE};
    const std::vector<int64_t> stateShape = {NUM_LAYERS, BATCH, HIDDEN_SIZE};
    const std::vector<int64_t> seqShape = {TIME_STEP, BATCH, HIDDEN_SIZE};

    const std::vector<float> inputHost(GetShapeSize(inputShape), 0.1F);
    const std::vector<float> weightIhHost(GetShapeSize(weightIhShape), 0.02F);
    const std::vector<float> weightHhHost(GetShapeSize(weightHhShape), 0.03F);
    const std::vector<float> biasHost(GetShapeSize(biasShape), 0.0F);
    const std::vector<float> stateHost(GetShapeSize(stateShape), 0.0F);
    const std::vector<float> seqHost(GetShapeSize(seqShape), 0.0F);
    const std::vector<float> dyHost(GetShapeSize(seqShape), 1.0F);

    void* inputAddr = nullptr;
    void* weightIhAddr = nullptr;
    void* weightHhAddr = nullptr;
    void* biasIhAddr = nullptr;
    void* biasHhAddr = nullptr;
    void* h0Addr = nullptr;
    void* c0Addr = nullptr;
    void* dyAddr = nullptr;
    void* dhAddr = nullptr;
    void* dcAddr = nullptr;
    aclTensor* input = nullptr;
    aclTensor* weightIh = nullptr;
    aclTensor* weightHh = nullptr;
    aclTensor* biasIh = nullptr;
    aclTensor* biasHh = nullptr;
    aclTensor* h0 = nullptr;
    aclTensor* c0 = nullptr;
    aclTensor* dy = nullptr;
    aclTensor* dh = nullptr;
    aclTensor* dc = nullptr;
    CHECK_RET(CreateAclTensor(inputHost, inputShape, &inputAddr, &input) == 0, return -1);
    CHECK_RET(CreateAclTensor(weightIhHost, weightIhShape, &weightIhAddr, &weightIh) == 0, return -1);
    CHECK_RET(CreateAclTensor(weightHhHost, weightHhShape, &weightHhAddr, &weightHh) == 0, return -1);
    CHECK_RET(CreateAclTensor(biasHost, biasShape, &biasIhAddr, &biasIh) == 0, return -1);
    CHECK_RET(CreateAclTensor(biasHost, biasShape, &biasHhAddr, &biasHh) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &h0Addr, &h0) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &c0Addr, &c0) == 0, return -1);
    CHECK_RET(CreateAclTensor(dyHost, seqShape, &dyAddr, &dy) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &dhAddr, &dh) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &dcAddr, &dc) == 0, return -1);

    std::vector<aclTensor*> paramsVec = {weightIh, weightHh, biasIh, biasHh};
    aclTensorList* params = aclCreateTensorList(paramsVec.data(), paramsVec.size());
    std::vector<aclTensor*> hxVec = {h0, c0};
    aclTensorList* hx = aclCreateTensorList(hxVec.data(), hxVec.size());

    /* 存档输入，顺序为 i、j、f、o、h、c、tanhc。真实用法中直接传 aclnnLstmV2 的对应输出。 */
    void* archiveAddr[ARCHIVE_COUNT][NUM_LAYERS] = {};
    aclTensor* archiveTensor[ARCHIVE_COUNT][NUM_LAYERS] = {};
    aclTensorList* archive[ARCHIVE_COUNT] = {};
    for (size_t a = 0; a < ARCHIVE_COUNT; ++a) {
        std::vector<aclTensor*> perLayer;
        for (int64_t layer = 0; layer < NUM_LAYERS; ++layer) {
            CHECK_RET(CreateAclTensor(seqHost, seqShape, &archiveAddr[a][layer], &archiveTensor[a][layer]) == 0,
                      return -1);
            perLayer.push_back(archiveTensor[a][layer]);
        }
        archive[a] = aclCreateTensorList(perLayer.data(), perLayer.size());
    }

    // 输出：dparams 逐项与 params 同形状
    void* dxAddr = nullptr;
    void* dhPrevAddr = nullptr;
    void* dcPrevAddr = nullptr;
    void* dWeightIhAddr = nullptr;
    void* dWeightHhAddr = nullptr;
    void* dBiasIhAddr = nullptr;
    void* dBiasHhAddr = nullptr;
    aclTensor* dx = nullptr;
    aclTensor* dhPrev = nullptr;
    aclTensor* dcPrev = nullptr;
    aclTensor* dWeightIh = nullptr;
    aclTensor* dWeightHh = nullptr;
    aclTensor* dBiasIh = nullptr;
    aclTensor* dBiasHh = nullptr;
    CHECK_RET(CreateAclTensor(inputHost, inputShape, &dxAddr, &dx) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &dhPrevAddr, &dhPrev) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &dcPrevAddr, &dcPrev) == 0, return -1);
    CHECK_RET(CreateAclTensor(weightIhHost, weightIhShape, &dWeightIhAddr, &dWeightIh) == 0, return -1);
    CHECK_RET(CreateAclTensor(weightHhHost, weightHhShape, &dWeightHhAddr, &dWeightHh) == 0, return -1);
    CHECK_RET(CreateAclTensor(biasHost, biasShape, &dBiasIhAddr, &dBiasIh) == 0, return -1);
    CHECK_RET(CreateAclTensor(biasHost, biasShape, &dBiasHhAddr, &dBiasHh) == 0, return -1);
    std::vector<aclTensor*> dparamsVec = {dWeightIh, dWeightHh, dBiasIh, dBiasHh};
    aclTensorList* dparams = aclCreateTensorList(dparamsVec.data(), dparamsVec.size());

    /* outputMask 长度必须为 4，但四个梯度无论掩码取值都会被计算，所以每个输出都得是真实缓冲。 */
    const bool maskValues[] = {true, true, true, true};
    aclBoolArray* outputMask = aclCreateBoolArray(maskValues, 4);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnLstmBackwardV2GetWorkspaceSize(input, hx, params, dy, dh, dc, archive[0], archive[1], archive[2],
                                              archive[3], archive[4], archive[5], archive[6], nullptr,
                                              /* hasBias */ true, NUM_LAYERS, /* dropout */ 0.0, /* train */ true,
                                              /* bidirectional */ false, /* batchFirst */ false, outputMask, dx, dhPrev,
                                              dcPrev, dparams, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLstmBackwardV2GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnLstmBackwardV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLstmBackwardV2 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    PrintFirstElements("dx", inputShape, dxAddr, 8);
    PrintFirstElements("dh_prev", stateShape, dhPrevAddr, 8);
    PrintFirstElements("dweight_ih", weightIhShape, dWeightIhAddr, 8);

    aclDestroyBoolArray(outputMask);
    aclDestroyTensorList(params);
    aclDestroyTensorList(hx);
    aclDestroyTensorList(dparams);
    for (size_t a = 0; a < ARCHIVE_COUNT; ++a) {
        aclDestroyTensorList(archive[a]);
    }
    aclDestroyTensor(input);
    aclDestroyTensor(dy);
    aclDestroyTensor(dh);
    aclDestroyTensor(dc);
    aclDestroyTensor(dx);
    aclDestroyTensor(dhPrev);
    aclDestroyTensor(dcPrev);

    for (void* addr :
         {inputAddr, weightIhAddr, weightHhAddr, biasIhAddr, biasHhAddr, h0Addr, c0Addr, dyAddr, dhAddr, dcAddr, dxAddr,
          dhPrevAddr, dcPrevAddr, dWeightIhAddr, dWeightHhAddr, dBiasIhAddr, dBiasHhAddr}) {
        aclrtFree(addr);
    }
    for (size_t a = 0; a < ARCHIVE_COUNT; ++a) {
        for (int64_t layer = 0; layer < NUM_LAYERS; ++layer) {
            aclrtFree(archiveAddr[a][layer]);
        }
    }
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
