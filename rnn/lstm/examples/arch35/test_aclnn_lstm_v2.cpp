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
 * \file test_aclnn_lstm_v2.cpp
 * \brief aclnnLstmV2 调用示例：单层、定长、fp32。
 *
 * 参数列表与 aclnnLSTM 相同，因此这份示例的形状与张量组织方式对两者通用。
 * 注意 params 的顺序是 PyTorch flat-weight 顺序：每层 weight_ih、weight_hh、bias_ih、bias_hh。
 * weight_hh 传的是 [4H, H]，接口内部会把两个权重融成 kernel 需要的 [I+H, 4H] 并转置隐层那一半。
 */

#include <cstdio>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_lstm_v2.h"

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

    // 输入
    void* inputAddr = nullptr;
    void* weightIhAddr = nullptr;
    void* weightHhAddr = nullptr;
    void* biasIhAddr = nullptr;
    void* biasHhAddr = nullptr;
    void* h0Addr = nullptr;
    void* c0Addr = nullptr;
    aclTensor* input = nullptr;
    aclTensor* weightIh = nullptr;
    aclTensor* weightHh = nullptr;
    aclTensor* biasIh = nullptr;
    aclTensor* biasHh = nullptr;
    aclTensor* h0 = nullptr;
    aclTensor* c0 = nullptr;
    CHECK_RET(CreateAclTensor(inputHost, inputShape, &inputAddr, &input) == 0, return -1);
    CHECK_RET(CreateAclTensor(weightIhHost, weightIhShape, &weightIhAddr, &weightIh) == 0, return -1);
    CHECK_RET(CreateAclTensor(weightHhHost, weightHhShape, &weightHhAddr, &weightHh) == 0, return -1);
    CHECK_RET(CreateAclTensor(biasHost, biasShape, &biasIhAddr, &biasIh) == 0, return -1);
    CHECK_RET(CreateAclTensor(biasHost, biasShape, &biasHhAddr, &biasHh) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &h0Addr, &h0) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &c0Addr, &c0) == 0, return -1);

    /* params 的顺序就是 PyTorch flat-weight 顺序，hasBias 为 true 时每层四项。 */
    std::vector<aclTensor*> paramsVec = {weightIh, weightHh, biasIh, biasHh};
    aclTensorList* params = aclCreateTensorList(paramsVec.data(), paramsVec.size());
    std::vector<aclTensor*> hxVec = {h0, c0};
    aclTensorList* hx = aclCreateTensorList(hxVec.data(), hxVec.size());

    // 输出
    void* outputAddr = nullptr;
    void* hyAddr = nullptr;
    void* cyAddr = nullptr;
    aclTensor* output = nullptr;
    aclTensor* hy = nullptr;
    aclTensor* cy = nullptr;
    CHECK_RET(CreateAclTensor(seqHost, seqShape, &outputAddr, &output) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &hyAddr, &hy) == 0, return -1);
    CHECK_RET(CreateAclTensor(stateHost, stateShape, &cyAddr, &cy) == 0, return -1);

    /* 七个存档输出，每个是长度为 numLayers 的列表。它们是 aclnnLstmBackwardV2 的输入，
     * 且与 train 无关地总是被写入——调用方分配的缓冲不会被框架清零。 */
    constexpr size_t ARCHIVE_COUNT = 7;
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

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnLstmV2GetWorkspaceSize(input, params, hx, nullptr, /* hasBias */ true, NUM_LAYERS, /* dropout */ 0.0,
                                      /* train */ true, /* bidirectional */ false, /* batchFirst */ false, output, hy,
                                      cy, archive[0], archive[1], archive[2], archive[3], archive[4], archive[5],
                                      archive[6], &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLstmV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnLstmV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLstmV2 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    PrintFirstElements("output", seqShape, outputAddr, 8);
    PrintFirstElements("hy", stateShape, hyAddr, 8);
    PrintFirstElements("cy", stateShape, cyAddr, 8);

    aclDestroyTensorList(params);
    aclDestroyTensorList(hx);
    for (size_t a = 0; a < ARCHIVE_COUNT; ++a) {
        aclDestroyTensorList(archive[a]);
    }
    aclDestroyTensor(input);
    aclDestroyTensor(output);
    aclDestroyTensor(hy);
    aclDestroyTensor(cy);

    aclrtFree(inputAddr);
    aclrtFree(weightIhAddr);
    aclrtFree(weightHhAddr);
    aclrtFree(biasIhAddr);
    aclrtFree(biasHhAddr);
    aclrtFree(h0Addr);
    aclrtFree(c0Addr);
    aclrtFree(outputAddr);
    aclrtFree(hyAddr);
    aclrtFree(cyAddr);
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
