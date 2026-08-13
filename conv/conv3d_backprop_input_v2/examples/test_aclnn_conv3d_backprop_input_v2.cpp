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
 * @brief 调试用 aclnn 通道：直接调用 aclnnConv3DBackpropInputV2 驱动 Conv3DBackpropInputV2 算子。
 *        本用例刻意使用 FP16 + ND 格式 filter，以触发 arch22 的 vector 分支（useVecMode）。
 *        调用流程参照 docs/zh/context/op_invocation.md [编译与运行]：
 *          bash build.sh --pkg --ops=conv3d_backprop_input_v2 --soc=ascend910b --no_force
 *          ./build_out/cann-ops-nn-custom-linux.aarch64.run
 *          bash build.sh --run_example conv3d_backprop_input_v2 eager
 */
#include <iostream>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_conv3_d_backprop_input_v2.h"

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
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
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

// 显式指定 format 的版本，便于构造 ND filter 触发 vector 分支
template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclFormat format, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, format, shape.data(),
                              shape.size(), *deviceAddr);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int aclnnConv3DBackpropInputV2Test(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // aclInit 在本机带 ASCEND_HOME_PATH 会挂死（driver sink 锁），所以启动时不设；
    // 这里在算子调用前再 setenv，仅供 nnopbase tiling 加载 tiling.so 使用。
    setenv("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.1.0", 1);
    LOG_PRINT("[run] setenv ASCEND_HOME_PATH done (after minimal aclInit)\n");

    // 维度关系: input[N,Cin,Di,Hi,Wi], filter[Cout,Cin,kD,kH,kW], out_backprop[N,Cout,Do,Ho,Wo]
    //   Do = (Di - kD)/stride + 1 (pad=0, dilation=1)
    // 取小 shape 便于观察 vector 分支（单核标量实现，shape 越小越快）
    std::vector<int64_t> inputSizeShape = {5};                // input_size 一维张量，值为 [N,Cin,Di,Hi,Wi]
    std::vector<int32_t> inputSizeData = {1, 2, 5, 5, 5};     // => y shape = [1,2,5,5,5]
    std::vector<int64_t> filterShape = {2, 2, 3, 3, 3};       // [Cout,Cin,kD,kH,kW]
    std::vector<int64_t> outBpShape = {1, 2, 3, 3, 3};        // [N,Cout,Do,Ho,Wo], Do=Ho=Wo=(5-3)+1=3
    std::vector<int64_t> yShape = {1, 2, 5, 5, 5};            // = input_size

    std::vector<int64_t> strides = {1, 1, 1, 1, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilations = {1, 1, 1, 1, 1};
    int64_t groups = 1;
    std::string dataFormat = "NCDHW";
    bool enableHf32 = false;

    // input_size (int32, ND)
    aclTensor* inputSize = nullptr;
    void* inputSizeAddr = nullptr;
    ret = CreateAclTensor(inputSizeData, inputSizeShape, &inputSizeAddr, aclDataType::ACL_INT32, aclFormat::ACL_FORMAT_ND,
                          &inputSize);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> inputSizePtr(inputSize, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> inputSizeAddrPtr(inputSizeAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // filter (FP16, **ND** -> 触发 vector 分支)
    std::vector<uint16_t> filterData(GetShapeSize(filterShape), 0x3c00); // 0x3c00 = 1.0 (fp16)
    aclTensor* filter = nullptr;
    void* filterAddr = nullptr;
    ret = CreateAclTensor(filterData, filterShape, &filterAddr, aclDataType::ACL_FLOAT16, aclFormat::ACL_FORMAT_ND,
                          &filter);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> filterPtr(filter, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> filterAddrPtr(filterAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // out_backprop (FP16, NCDHW)
    std::vector<uint16_t> outBpData(GetShapeSize(outBpShape), 0x3c00);
    aclTensor* outBp = nullptr;
    void* outBpAddr = nullptr;
    ret = CreateAclTensor(outBpData, outBpShape, &outBpAddr, aclDataType::ACL_FLOAT16, aclFormat::ACL_FORMAT_NCDHW,
                          &outBp);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outBpPtr(outBp, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> outBpAddrPtr(outBpAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // y (FP16, NCDHW)
    std::vector<uint16_t> yData(GetShapeSize(yShape), 0);
    aclTensor* y = nullptr;
    void* yAddr = nullptr;
    ret = CreateAclTensor(yData, yShape, &yAddr, aclDataType::ACL_FLOAT16, aclFormat::ACL_FORMAT_NCDHW, &y);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> yPtr(y, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> yAddrPtr(yAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    aclIntArray* stridesArr = aclCreateIntArray(strides.data(), strides.size());
    aclIntArray* padsArr = aclCreateIntArray(pads.data(), pads.size());
    aclIntArray* dilationsArr = aclCreateIntArray(dilations.data(), dilations.size());
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> stridesPtr(stridesArr, aclDestroyIntArray);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> padsPtr(padsArr, aclDestroyIntArray);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray*)> dilationsPtr(dilationsArr, aclDestroyIntArray);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    LOG_PRINT("[run] call aclnnConv3DBackpropInputV2GetWorkspaceSize (FP16 + ND filter -> expect vector branch)\n");
    ret = aclnnConv3DBackpropInputV2GetWorkspaceSize(inputSize, filter, outBp, stridesArr, padsArr, dilationsArr, groups,
                                                      dataFormat.data(), enableHf32, y, &workspaceSize, &executor);
    CHECK_FREE_RET(ret == ACL_SUCCESS,
                   LOG_PRINT("aclnnConv3DBackpropInputV2GetWorkspaceSize FAILED. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[run] GetWorkspaceSize OK, workspaceSize=%lu\n", workspaceSize);

    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspacePtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("malloc workspace failed. ERROR: %d\n", ret); return ret);
        workspacePtr.reset(workspaceAddr);
    }
    ret = aclnnConv3DBackpropInputV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConv3DBackpropInputV2 FAILED. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[run] aclnnConv3DBackpropInputV2 launched, now sync...\n");

    ret = aclrtSynchronizeStream(stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[run] kernel done. (vector branch exercised)\n");

    auto size = GetShapeSize(yShape);
    std::vector<uint16_t> yResult(size, 0);
    ret = aclrtMemcpy(yResult.data(), yResult.size() * sizeof(uint16_t), yAddr, size * sizeof(uint16_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
    int64_t printN = std::min<int64_t>(size, 8);
    for (int64_t i = 0; i < printN; i++) {
        LOG_PRINT("yResult[%ld] raw=0x%04x\n", i, yResult[i]);
    }
    return ACL_SUCCESS;
}

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnConv3DBackpropInputV2Test(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConv3DBackpropInputV2Test failed. ERROR: %d\n", ret); return ret);
    Finalize(deviceId, stream);
    return 0;
}
