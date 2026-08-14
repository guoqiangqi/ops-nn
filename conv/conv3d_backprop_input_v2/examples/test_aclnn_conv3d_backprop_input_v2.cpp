/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * @brief 通过现成的 aclnnConvolutionBackward 调用 3D 反向，构造"cube 超 L1Size"的 FP16 用例，
 *        验证 Conv3DBackpropInputV2 的 vector 兜底分支：
 *          input W=8192, kernelH=3, stride=1, pad=0 ->
 *          dx 侧 L1 估算 bl1=(3+1)*8192*32=1048576, al1=512 ≫ L1_SIZE(524288) -> 触发 vec 兜底。
 *        期望：gradInput 内部元素 ≈ 9.0（3x3 全 1 卷积核 × 全 1 梯度），边界小于 9。
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_convolution_backward.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t s = 1;
    for (auto d : shape) {
        s *= d;
    }
    return s;
}

static int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

static void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

// FP16(uint16) 转 float，仅用于打印校验（标准位操作实现）
static float HalfToFloat(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t mant = (uint32_t)(h & 0x03FF) << 13;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign; // ±0
        } else { // subnormal，规格化
            exp = 127 - 15 + 1;
            while ((mant & 0x00800000u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x007FFFFFu;
            bits = sign | (exp << 23) | mant;
        }
    } else {
        bits = sign | ((exp + 112) << 23) | mant; // 127-15=112
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

template <typename T>
static int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                           aclDataType dataType, aclFormat format, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, format, shape.data(),
                              shape.size(), *deviceAddr);
    return 0;
}

int RunTest(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("Init acl failed. ERROR: %d\n", ret); return ret);
    // 本机 driver sink 锁问题：aclInit 时不能带 ASCEND_HOME_PATH，Init 后再补（nnopbase tiling 需要）
    setenv("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.1.0", 1);

    // 3D FP16 用例（NCDHW）：input[1,1,1,8,8192] weight[1,1,1,3,3] -> gradOutput[1,1,1,6,8190]
    std::vector<int64_t> inputShape = {1, 1, 1, 8, 8192};
    std::vector<int64_t> weightShape = {1, 1, 1, 3, 3};
    std::vector<int64_t> gradOutputShape = {1, 1, 1, 6, 8190};
    std::vector<int64_t> biasSize = {1};
    std::vector<int64_t> stride = {1, 1, 1};
    std::vector<int64_t> padding = {0, 0, 0};
    std::vector<int64_t> dilation = {1, 1, 1};
    std::vector<int64_t> outputPadding = {0, 0, 0};
    bool transposed = false;
    int64_t groups = 1;
    bool outputMask[3] = {true, false, false}; // 只要 dx -> vector 兜底必要条件
    int8_t cubeMathType = 1;

    const uint16_t one = 0x3C00; // fp16 1.0
    std::vector<uint16_t> gradOutputData(GetShapeSize(gradOutputShape), one);
    std::vector<uint16_t> inputData(GetShapeSize(inputShape), 0);
    std::vector<uint16_t> weightData(GetShapeSize(weightShape), one);
    std::vector<uint16_t> gradInputData(GetShapeSize(inputShape), 0);

    aclTensor *gradOutput = nullptr, *input = nullptr, *weight = nullptr, *gradInput = nullptr;
    void *gradOutputAddr = nullptr, *inputAddr = nullptr, *weightAddr = nullptr, *gradInputAddr = nullptr;
    ret = CreateAclTensor(gradOutputData, gradOutputShape, &gradOutputAddr, ACL_FLOAT16, ACL_FORMAT_NCDHW, &gradOutput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(inputData, inputShape, &inputAddr, ACL_FLOAT16, ACL_FORMAT_NCDHW, &input);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(weightData, weightShape, &weightAddr, ACL_FLOAT16, ACL_FORMAT_NCDHW, &weight);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradInputData, inputShape, &gradInputAddr, ACL_FLOAT16, ACL_FORMAT_NCDHW, &gradInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> p1(gradOutput, aclDestroyTensor);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> p2(input, aclDestroyTensor);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> p3(weight, aclDestroyTensor);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> p4(gradInput, aclDestroyTensor);

    aclIntArray* biasSizes = aclCreateIntArray(biasSize.data(), 1);
    aclIntArray* strides = aclCreateIntArray(stride.data(), 3);
    aclIntArray* pads = aclCreateIntArray(padding.data(), 3);
    aclIntArray* dilations = aclCreateIntArray(dilation.data(), 3);
    aclIntArray* outputPads = aclCreateIntArray(outputPadding.data(), 3);
    aclBoolArray* outMask = aclCreateBoolArray(outputMask, 3);
    CHECK_RET(outMask != nullptr, return ACL_ERROR_INTERNAL_ERROR);

    printf("[run] call aclnnConvolutionBackward (3D FP16, W=8192 -> cube exceed L1 -> expect vec fallback)\n");
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnConvolutionBackwardGetWorkspaceSize(gradOutput, input, weight, biasSizes, strides, pads, dilations,
                                                   transposed, outputPads, groups, outMask, cubeMathType, gradInput,
                                                   nullptr, nullptr, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              printf("GetWorkspaceSize FAILED. ERROR: %d\n", ret); Finalize(deviceId, stream); return ret);
    printf("[run] GetWorkspaceSize OK, workspaceSize=%lu\n", workspaceSize);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, printf("malloc workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnConvolutionBackward(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnConvolutionBackward FAILED. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("SyncStream failed. ERROR: %d\n", ret); return ret);
    printf("[run] kernel done.\n");

    auto size = GetShapeSize(inputShape);
    std::vector<uint16_t> result(size, 0);
    ret = aclrtMemcpy(result.data(), size * sizeof(uint16_t), gradInputAddr, size * sizeof(uint16_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, printf("copy result failed. ERROR: %d\n", ret); return ret);
    // 校验：3x3 全1核 x 全1梯度 -> gradInput[h=1..2][w=1..4094] 内部应≈9，边界更小
    auto at = [&](int h, int w) { return result[h * 8192 + w]; };
    printf("[check] gradInput[0][0]=%.3f(exp1), [1][1]=%.3f(exp4), [1][2048]=%.3f(exp6), [4][4096]=%.3f(exp9), [7][8191]=%.3f(exp1)\n",
           HalfToFloat(at(0, 0)), HalfToFloat(at(1, 1)), HalfToFloat(at(1, 2048)), HalfToFloat(at(4, 4096)),
           HalfToFloat(at(7, 8191)));
    int bad = 0;
    for (int h = 2; h <= 5 && bad < 3; h++) {
        for (int w = 2; w <= 8189 && bad < 3; w++) {
            float v = HalfToFloat(at(h, w));
            if (v < 8.9f || v > 9.1f) {
                printf("[check] MISMATCH at [%d][%d] = %.3f (expect ~9)\n", h, w, v);
                bad++;
            }
        }
    }
    printf(bad == 0 ? "[check] interior all ~9.0 -> PASS\n" : "[check] FAIL\n");
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    return ACL_SUCCESS;
}

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = RunTest(deviceId, stream);
    if (ret == ACL_SUCCESS) {
        Finalize(deviceId, stream);
        printf("=== TEST DONE ===\n");
        return 0;
    }
    printf("=== TEST FAILED: %d ===\n", ret);
    return ret;
}
