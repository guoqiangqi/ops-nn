/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Simple test for dynamic_mx_quant_tail_axis_fp8 kernel
 */

#include <iostream>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_mx_quant.h"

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
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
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

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("\n=== Test DynamicMxQuant TailAxis FP8 E4M3FN with BF16 ===\n");

    std::vector<int64_t> xShape = {1, 32};
    std::vector<int64_t> yOutShape = {1, 32};
    std::vector<int64_t> mxscaleOutShape = {1, 1, 2};

    void* xDeviceAddr = nullptr;
    void* yOutDeviceAddr = nullptr;
    void* mxscaleOutDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* mxscaleOut = nullptr;

    std::vector<uint16_t> xHostData = {0,     16640, 17024, 17408, 0,     16640, 17024, 17408, 0,     16640, 17024,
                                       17408, 0,     16640, 17024, 17408, 0,     16640, 17024, 17408, 0,     16640,
                                       17024, 17408, 0,     16640, 17024, 17408, 0,     16640, 17024, 17408};
    while (xHostData.size() < 32)
        xHostData.push_back(0);

    std::vector<uint8_t> yOutHostData(32, 0);
    std::vector<uint8_t> mxscaleOutHostData(2, 0);

    int64_t axis = -1;
    char* roundModeOptional = const_cast<char*>("rint");
    int64_t dstType = 36;
    int64_t blocksize = 32;
    int64_t scaleAlg = 0;

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    ret = CreateAclTensor(yOutHostData, yOutShape, &yOutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &yOut);
    CHECK_RET(ret == ACL_SUCCESS, (void)aclDestroyTensor(x); aclrtFree(xDeviceAddr); Finalize(deviceId, stream);
              return ret);

    ret = CreateAclTensor(
        mxscaleOutHostData, mxscaleOutShape, &mxscaleOutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscaleOut);
    CHECK_RET(ret == ACL_SUCCESS, (void)aclDestroyTensor(x); (void)aclDestroyTensor(yOut); aclrtFree(xDeviceAddr);
              aclrtFree(yOutDeviceAddr); Finalize(deviceId, stream); return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    LOG_PRINT("Calling aclnnDynamicMxQuantGetWorkspaceSize...\n");
    LOG_PRINT("  x shape: [%ld, %ld]\n", xShape[0], xShape[1]);
    LOG_PRINT("  yOut shape: [%ld, %ld]\n", yOutShape[0], yOutShape[1]);
    LOG_PRINT("  mxscaleOut shape: [%ld, %ld, %ld]\n", mxscaleOutShape[0], mxscaleOutShape[1], mxscaleOutShape[2]);
    LOG_PRINT("  axis: %ld, dstType: %ld, blocksize: %ld, scaleAlg: %ld\n", axis, dstType, blocksize, scaleAlg);

    ret = aclnnDynamicMxQuantGetWorkspaceSize(
        x, axis, roundModeOptional, dstType, blocksize, scaleAlg, yOut, mxscaleOut, &workspaceSize, &executor);

    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnDynamicMxQuantGetWorkspaceSize failed. ERROR: %d\n", ret);
        (void)aclDestroyTensor(x);
        (void)aclDestroyTensor(yOut);
        (void)aclDestroyTensor(mxscaleOut);
        aclrtFree(xDeviceAddr);
        aclrtFree(yOutDeviceAddr);
        aclrtFree(mxscaleOutDeviceAddr);
        Finalize(deviceId, stream);
        return ret;
    }

    LOG_PRINT("workspaceSize: %lu\n", workspaceSize);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
                  (void)aclDestroyTensor(x); (void)aclDestroyTensor(yOut); (void)aclDestroyTensor(mxscaleOut);
                  aclrtFree(xDeviceAddr); aclrtFree(yOutDeviceAddr); aclrtFree(mxscaleOutDeviceAddr);
                  Finalize(deviceId, stream); return ret);
    }

    LOG_PRINT("Calling aclnnDynamicMxQuant...\n");
    ret = aclnnDynamicMxQuant(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnDynamicMxQuant failed. ERROR: %d\n", ret);
        if (workspaceAddr)
            aclrtFree(workspaceAddr);
        (void)aclDestroyTensor(x);
        (void)aclDestroyTensor(yOut);
        (void)aclDestroyTensor(mxscaleOut);
        aclrtFree(xDeviceAddr);
        aclrtFree(yOutDeviceAddr);
        aclrtFree(mxscaleOutDeviceAddr);
        Finalize(deviceId, stream);
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              if (workspaceAddr) aclrtFree(workspaceAddr); (void)aclDestroyTensor(x); (void)aclDestroyTensor(yOut);
              (void)aclDestroyTensor(mxscaleOut); aclrtFree(xDeviceAddr); aclrtFree(yOutDeviceAddr);
              aclrtFree(mxscaleOutDeviceAddr); Finalize(deviceId, stream); return ret);

    auto size = GetShapeSize(yOutShape);
    std::vector<uint8_t> yOutData(size, 0);
    ret = aclrtMemcpy(
        yOutData.data(), yOutData.size() * sizeof(yOutData[0]), yOutDeviceAddr, size * sizeof(yOutData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy yOut from device to host failed. ERROR: %d\n", ret);
              if (workspaceAddr) aclrtFree(workspaceAddr); (void)aclDestroyTensor(x); (void)aclDestroyTensor(yOut);
              (void)aclDestroyTensor(mxscaleOut); aclrtFree(xDeviceAddr); aclrtFree(yOutDeviceAddr);
              aclrtFree(mxscaleOutDeviceAddr); Finalize(deviceId, stream); return ret);

    LOG_PRINT("yOut values:\n");
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  yOut[%ld] = 0x%02x\n", i, yOutData[i]);
    }

    size = GetShapeSize(mxscaleOutShape);
    std::vector<uint8_t> mxscaleOutData(size, 0);
    ret = aclrtMemcpy(
        mxscaleOutData.data(), mxscaleOutData.size() * sizeof(mxscaleOutData[0]), mxscaleOutDeviceAddr,
        size * sizeof(mxscaleOutData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mxscaleOut from device to host failed. ERROR: %d\n", ret);
              if (workspaceAddr) aclrtFree(workspaceAddr); (void)aclDestroyTensor(x); (void)aclDestroyTensor(yOut);
              (void)aclDestroyTensor(mxscaleOut); aclrtFree(xDeviceAddr); aclrtFree(yOutDeviceAddr);
              aclrtFree(mxscaleOutDeviceAddr); Finalize(deviceId, stream); return ret);

    LOG_PRINT("mxscaleOut values:\n");
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  mxscaleOut[%ld] = 0x%02x\n", i, mxscaleOutData[i]);
    }

    LOG_PRINT("\n=== Test PASSED ===\n");

    if (workspaceAddr)
        aclrtFree(workspaceAddr);
    (void)aclDestroyTensor(x);
    (void)aclDestroyTensor(yOut);
    (void)aclDestroyTensor(mxscaleOut);
    aclrtFree(xDeviceAddr);
    aclrtFree(yOutDeviceAddr);
    aclrtFree(mxscaleOutDeviceAddr);

    Finalize(deviceId, stream);
    return 0;
}
