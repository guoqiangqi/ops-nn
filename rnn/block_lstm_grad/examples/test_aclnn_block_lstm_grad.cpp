/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
#include "acl/acl.h"
#include "aclnnop/aclnn_block_lstm_grad.h"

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
    // 固定写法，AscendCL初始化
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
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考AscendCL对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    // 定义变量
    int64_t T = 4;
    int64_t B = 2;
    int64_t I = 8;
    int64_t H = 8;

    // 形状定义
    std::vector<int64_t> xShape = {T, B, I};
    std::vector<int64_t> bhShape = {B, H};
    std::vector<int64_t> wShape = {I + H, 4 * H};
    std::vector<int64_t> peepholeShape = {H};
    std::vector<int64_t> bShape = {4 * H};
    std::vector<int64_t> tbhShape = {T, B, H};

    // seqLenMax
    int64_t seqLenMaxVal = T;
    auto seqLenMax = aclCreateIntArray(&seqLenMaxVal, 1);

    // 设备地址指针
    void* xDeviceAddr = nullptr;
    void* csPrevDeviceAddr = nullptr;
    void* hPrevDeviceAddr = nullptr;
    void* wDeviceAddr = nullptr;
    void* wciDeviceAddr = nullptr;
    void* wcfDeviceAddr = nullptr;
    void* wcoDeviceAddr = nullptr;
    void* bDeviceAddr = nullptr;
    void* iDeviceAddr = nullptr;
    void* csDeviceAddr = nullptr;
    void* fDeviceAddr = nullptr;
    void* oDeviceAddr = nullptr;
    void* ciDeviceAddr = nullptr;
    void* coDeviceAddr = nullptr;
    void* hDeviceAddr = nullptr;
    void* csGradDeviceAddr = nullptr;
    void* hGradDeviceAddr = nullptr;

    // 反向传播输出设备地址指针
    void* xGradDeviceAddr = nullptr;
    void* csPrevGradDeviceAddr = nullptr;
    void* hPrevGradDeviceAddr = nullptr;
    void* wGradDeviceAddr = nullptr;
    void* wciGradDeviceAddr = nullptr;
    void* wcfGradDeviceAddr = nullptr;
    void* wcoGradDeviceAddr = nullptr;
    void* bGradDeviceAddr = nullptr;

    // ACL Tensor 指针
    aclTensor* x = nullptr;
    aclTensor* csPrev = nullptr;
    aclTensor* hPrev = nullptr;
    aclTensor* w = nullptr;
    aclTensor* wci = nullptr;
    aclTensor* wcf = nullptr;
    aclTensor* wco = nullptr;
    aclTensor* b = nullptr;
    aclTensor* iTensor = nullptr;
    aclTensor* cs = nullptr;
    aclTensor* f = nullptr;
    aclTensor* o = nullptr;
    aclTensor* ci = nullptr;
    aclTensor* co = nullptr;
    aclTensor* h = nullptr;
    aclTensor* csGrad = nullptr;
    aclTensor* hGrad = nullptr;

    // 反向传播输出 ACL Tensor 指针
    aclTensor* xGradOut = nullptr;
    aclTensor* csPrevGradOut = nullptr;
    aclTensor* hPrevGradOut = nullptr;
    aclTensor* wGradOut = nullptr;
    aclTensor* wciGradOut = nullptr;
    aclTensor* wcfGradOut = nullptr;
    aclTensor* wcoGradOut = nullptr;
    aclTensor* bGradOut = nullptr;

    std::vector<float> xHostData(T * B * I);
    std::vector<float> bhHostData(B * H);
    std::vector<float> wHostData((I + H) * 4 * H);
    std::vector<float> peepholeHostData(H, 0.0f);
    std::vector<float> bHostData(4 * H);
    std::vector<float> tbhHostData(T * B * H);
    srand(42);
    for (auto& v : xHostData) v = 0.1f * ((float)rand() / RAND_MAX * 2.0f - 1.0f);
    for (auto& v : bhHostData) v = 0.1f * ((float)rand() / RAND_MAX * 2.0f - 1.0f);
    for (auto& v : wHostData) v = 0.3f * ((float)rand() / RAND_MAX * 2.0f - 1.0f);
    for (auto& v : bHostData) v = 0.1f * ((float)rand() / RAND_MAX * 2.0f - 1.0f);
    for (auto& v : tbhHostData) v = 0.1f * ((float)rand() / RAND_MAX * 2.0f - 1.0f);

    // 反向传播输出主机数据（wGradOut 和 bGradOut 必须清零，因为算子使用原子加累加）
    std::vector<float> xGradHostData(T * B * I, 0.0f);
    std::vector<float> csPrevGradHostData(B * H, 0.0f);
    std::vector<float> hPrevGradHostData(B * H, 0.0f);
    std::vector<float> wGradHostData((I + H) * 4 * H, 0.0f);
    std::vector<float> wciGradHostData(H, 0.0f);
    std::vector<float> wcfGradHostData(H, 0.0f);
    std::vector<float> wcoGradHostData(H, 0.0f);
    std::vector<float> bGradHostData(4 * H, 0.0f);

    // 创建输入 aclTensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(bhHostData, bhShape, &csPrevDeviceAddr, aclDataType::ACL_FLOAT, &csPrev);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(bhHostData, bhShape, &hPrevDeviceAddr, aclDataType::ACL_FLOAT, &hPrev);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wHostData, wShape, &wDeviceAddr, aclDataType::ACL_FLOAT, &w);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(peepholeHostData, peepholeShape, &wciDeviceAddr, aclDataType::ACL_FLOAT, &wci);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(peepholeHostData, peepholeShape, &wcfDeviceAddr, aclDataType::ACL_FLOAT, &wcf);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(peepholeHostData, peepholeShape, &wcoDeviceAddr, aclDataType::ACL_FLOAT, &wco);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(bHostData, bShape, &bDeviceAddr, aclDataType::ACL_FLOAT, &b);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &iDeviceAddr, aclDataType::ACL_FLOAT, &iTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &csDeviceAddr, aclDataType::ACL_FLOAT, &cs);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &fDeviceAddr, aclDataType::ACL_FLOAT, &f);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &oDeviceAddr, aclDataType::ACL_FLOAT, &o);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &ciDeviceAddr, aclDataType::ACL_FLOAT, &ci);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &coDeviceAddr, aclDataType::ACL_FLOAT, &co);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &hDeviceAddr, aclDataType::ACL_FLOAT, &h);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &csGradDeviceAddr, aclDataType::ACL_FLOAT, &csGrad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &hGradDeviceAddr, aclDataType::ACL_FLOAT, &hGrad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建反向传播输出张量
    ret = CreateAclTensor(xGradHostData, xShape, &xGradDeviceAddr, aclDataType::ACL_FLOAT, &xGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(csPrevGradHostData, bhShape, &csPrevGradDeviceAddr, aclDataType::ACL_FLOAT, &csPrevGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(hPrevGradHostData, bhShape, &hPrevGradDeviceAddr, aclDataType::ACL_FLOAT, &hPrevGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wGradHostData, wShape, &wGradDeviceAddr, aclDataType::ACL_FLOAT, &wGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wciGradHostData, peepholeShape, &wciGradDeviceAddr, aclDataType::ACL_FLOAT, &wciGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wcfGradHostData, peepholeShape, &wcfGradDeviceAddr, aclDataType::ACL_FLOAT, &wcfGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wcoGradHostData, peepholeShape, &wcoGradDeviceAddr, aclDataType::ACL_FLOAT, &wcoGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(bGradHostData, bShape, &bGradDeviceAddr, aclDataType::ACL_FLOAT, &bGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnBlockLstmGrad第一段接口
    ret = aclnnBlockLstmGradGetWorkspaceSize(seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b,
        iTensor, cs, f, o, ci, co, h, csGrad, hGrad, false, const_cast<char*>("ifco"),
        xGradOut, csPrevGradOut, hPrevGradOut, wGradOut, wciGradOut, wcfGradOut, wcoGradOut, bGradOut,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlockLstmGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnBlockLstmGrad第二段接口
    ret = aclnnBlockLstmGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlockLstmGrad failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    // 打印 xGrad 结果
    auto xGradSize = GetShapeSize(xShape);
    std::vector<float> resultXGradData(xGradSize, 0);
    ret = aclrtMemcpy(resultXGradData.data(), resultXGradData.size() * sizeof(resultXGradData[0]), xGradDeviceAddr,
                      xGradSize * sizeof(resultXGradData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy xGrad result from device to host failed. ERROR: %d\n", ret);
              return ret);
    for (int64_t i = 0; i < std::min(xGradSize, (int64_t)8); i++) {
        LOG_PRINT("result xGrad[%ld] is: %f\n", i, resultXGradData[i]);
    }

    // 打印 wGrad 结果
    auto wGradSize = GetShapeSize(wShape);
    std::vector<float> resultWGradData(wGradSize, 0);
    ret = aclrtMemcpy(resultWGradData.data(), resultWGradData.size() * sizeof(resultWGradData[0]), wGradDeviceAddr,
                      wGradSize * sizeof(resultWGradData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy wGrad result from device to host failed. ERROR: %d\n", ret);
              return ret);
    for (int64_t i = 0; i < std::min(wGradSize, (int64_t)8); i++) {
        LOG_PRINT("result wGrad[%ld] is: %f\n", i, resultWGradData[i]);
    }

    // 打印 bGrad 结果
    auto bGradSize = GetShapeSize(bShape);
    std::vector<float> resultBGradData(bGradSize, 0);
    ret = aclrtMemcpy(resultBGradData.data(), resultBGradData.size() * sizeof(resultBGradData[0]), bGradDeviceAddr,
                      bGradSize * sizeof(resultBGradData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy bGrad result from device to host failed. ERROR: %d\n", ret);
              return ret);
    for (int64_t i = 0; i < bGradSize; i++) {
        LOG_PRINT("result bGrad[%ld] is: %f\n", i, resultBGradData[i]);
    }

    // 释放 aclTensor
    aclDestroyIntArray(seqLenMax);
    aclDestroyTensor(x);
    aclDestroyTensor(csPrev);
    aclDestroyTensor(hPrev);
    aclDestroyTensor(w);
    aclDestroyTensor(wci);
    aclDestroyTensor(wcf);
    aclDestroyTensor(wco);
    aclDestroyTensor(b);
    aclDestroyTensor(iTensor);
    aclDestroyTensor(cs);
    aclDestroyTensor(f);
    aclDestroyTensor(o);
    aclDestroyTensor(ci);
    aclDestroyTensor(co);
    aclDestroyTensor(h);
    aclDestroyTensor(csGrad);
    aclDestroyTensor(hGrad);
    aclDestroyTensor(xGradOut);
    aclDestroyTensor(csPrevGradOut);
    aclDestroyTensor(hPrevGradOut);
    aclDestroyTensor(wGradOut);
    aclDestroyTensor(wciGradOut);
    aclDestroyTensor(wcfGradOut);
    aclDestroyTensor(wcoGradOut);
    aclDestroyTensor(bGradOut);

    // 释放 Device 资源
    aclrtFree(xDeviceAddr);
    aclrtFree(csPrevDeviceAddr);
    aclrtFree(hPrevDeviceAddr);
    aclrtFree(wDeviceAddr);
    aclrtFree(wciDeviceAddr);
    aclrtFree(wcfDeviceAddr);
    aclrtFree(wcoDeviceAddr);
    aclrtFree(bDeviceAddr);
    aclrtFree(iDeviceAddr);
    aclrtFree(csDeviceAddr);
    aclrtFree(fDeviceAddr);
    aclrtFree(oDeviceAddr);
    aclrtFree(ciDeviceAddr);
    aclrtFree(coDeviceAddr);
    aclrtFree(hDeviceAddr);
    aclrtFree(csGradDeviceAddr);
    aclrtFree(hGradDeviceAddr);
    aclrtFree(xGradDeviceAddr);
    aclrtFree(csPrevGradDeviceAddr);
    aclrtFree(hPrevGradDeviceAddr);
    aclrtFree(wGradDeviceAddr);
    aclrtFree(wciGradDeviceAddr);
    aclrtFree(wcfGradDeviceAddr);
    aclrtFree(wcoGradDeviceAddr);
    aclrtFree(bGradDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
