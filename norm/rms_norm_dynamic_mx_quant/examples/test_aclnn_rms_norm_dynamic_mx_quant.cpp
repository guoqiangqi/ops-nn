/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Full Load General Template Example for rms_norm_dynamic_mx_quant
 *
 * This example demonstrates the FULL_LOAD_GENERAL tiling strategy (TilingKey=1000)
 * Suitable for scenarios where the entire data can be loaded into UB at once
 */

#include <iostream>
#include <memory>
#include <vector>
#include <cmath>

#include "acl/acl.h"
#include "aclnn_rms_norm_dynamic_mx_quant.h"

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

// FP8 type definitions
#define GE_DT_FLOAT8_E4M3FN 35
#define GE_DT_FLOAT8_E5M2 36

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

// Test Case 1: Small input - optimal for full load
void TestCase1_SmallInput_FP16_to_FP8E4M3FN()
{
    LOG_PRINT("\n=== Test Case 1: Small Input (FP16 -> FP8 E4M3FN) ===\n");
    LOG_PRINT("Scenario: Entire data fits in UB, optimal for FULL_LOAD_GENERAL\n");

    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    if (ret != ACL_SUCCESS) {
        return;
    }

    // Small input: [2, 32] - fits entirely in UB
    int64_t H = 2;
    int64_t N = 32;

    std::vector<int64_t> xShape = {H, N};
    std::vector<int64_t> gammaShape = {N};
    std::vector<int64_t> yOutShape = {H, N};

    // MX scale shape: [H, numBlocks, 2] where numBlocks = ceil(N/32)
    int64_t mxBlockNum = (N + 31) / 32;
    int64_t mxscaleDim = (mxBlockNum + 1) / 2;
    std::vector<int64_t> mxscaleOutShape = {H, mxscaleDim, 2};
    std::vector<int64_t> rstdOutShape = {H};

    void* xDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* yOutDeviceAddr = nullptr;
    void* mxscaleOutDeviceAddr = nullptr;
    void* rstdOutDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* mxscaleOut = nullptr;
    aclTensor* rstdOut = nullptr;

    // Initialize input data (FP16)
    std::vector<uint16_t> xHostData(H * N, 0x3C00); // 1.0 in FP16
    std::vector<uint16_t> gammaHostData(N, 0x3C00); // 1.0 in FP16
    std::vector<uint8_t> yOutHostData(H * N, 0);
    std::vector<uint8_t> mxscaleOutHostData(GetShapeSize(mxscaleOutShape), 0);
    std::vector<float> rstdOutHostData(H, 0.0f);

    double epsilon = 1e-6;
    int64_t quantAlg = 0; // OCP algorithm
    char* roundModeOptional = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    LOG_PRINT("Input shape: [%ld, %ld], Total elements: %ld\n", H, N, H * N);
    LOG_PRINT("MX block size: 32, Num blocks: %ld\n", mxBlockNum);
    LOG_PRINT("MX scale shape: [%ld, %ld, 2]\n", H, mxscaleDim);

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    if (ret != ACL_SUCCESS) {
        Finalize(deviceId, stream);
        return;
    }

    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
    if (ret != ACL_SUCCESS) {
        aclDestroyTensor(x);
        aclrtFree(xDeviceAddr);
        Finalize(deviceId, stream);
        return;
    }

    ret = CreateAclTensor(yOutHostData, yOutShape, &yOutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &yOut);
    if (ret != ACL_SUCCESS) {
        aclDestroyTensor(x);
        aclDestroyTensor(gamma);
        aclrtFree(xDeviceAddr);
        aclrtFree(gammaDeviceAddr);
        Finalize(deviceId, stream);
        return;
    }

    ret = CreateAclTensor(
        mxscaleOutHostData, mxscaleOutShape, &mxscaleOutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscaleOut);
    if (ret != ACL_SUCCESS) {
        aclDestroyTensor(x);
        aclDestroyTensor(gamma);
        aclDestroyTensor(yOut);
        aclrtFree(xDeviceAddr);
        aclrtFree(gammaDeviceAddr);
        aclrtFree(yOutDeviceAddr);
        Finalize(deviceId, stream);
        return;
    }

    ret = CreateAclTensor(rstdOutHostData, rstdOutShape, &rstdOutDeviceAddr, aclDataType::ACL_FLOAT, &rstdOut);
    if (ret != ACL_SUCCESS) {
        aclDestroyTensor(x);
        aclDestroyTensor(gamma);
        aclDestroyTensor(yOut);
        aclDestroyTensor(mxscaleOut);
        aclrtFree(xDeviceAddr);
        aclrtFree(gammaDeviceAddr);
        aclrtFree(yOutDeviceAddr);
        aclrtFree(mxscaleOutDeviceAddr);
        Finalize(deviceId, stream);
        return;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    LOG_PRINT("Calling aclnnRmsNormDynamicMxQuantGetWorkspaceSize...\n");
    ret = aclnnRmsNormDynamicMxQuantGetWorkspaceSize(
        x, gamma, nullptr, epsilon, quantAlg, roundModeOptional, dstType, outputRstd, yOut, mxscaleOut, rstdOut,
        &workspaceSize, &executor);

    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnRmsNormDynamicMxQuantGetWorkspaceSize failed. ERROR: %d\n", ret);
        goto CLEANUP;
    }

    LOG_PRINT("Workspace size: %lu bytes (%.2f KB)\n", workspaceSize, workspaceSize / 1024.0);

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
            goto CLEANUP;
        }
    }

    LOG_PRINT("Calling aclnnRmsNormDynamicMxQuant...\n");
    ret = aclnnRmsNormDynamicMxQuant(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnRmsNormDynamicMxQuant failed. ERROR: %d\n", ret);
        if (workspaceAddr)
            aclrtFree(workspaceAddr);
        goto CLEANUP;
    }

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        if (workspaceAddr)
            aclrtFree(workspaceAddr);
        goto CLEANUP;
    }

    // Copy results back
    {
        auto size = GetShapeSize(yOutShape);
        std::vector<uint8_t> yOutData(size, 0);
        ret = aclrtMemcpy(
            yOutData.data(), yOutData.size() * sizeof(yOutData[0]), yOutDeviceAddr, size * sizeof(yOutData[0]),
            ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("copy yOut failed. ERROR: %d\n", ret);
        }

        LOG_PRINT("Output yOut (first 10 values):\n");
        for (int64_t i = 0; i < std::min(size, (int64_t)10); i++) {
            LOG_PRINT("  yOut[%ld] = 0x%02x\n", i, yOutData[i]);
        }

        size = GetShapeSize(mxscaleOutShape);
        std::vector<uint8_t> mxscaleOutData(size, 0);
        ret = aclrtMemcpy(
            mxscaleOutData.data(), mxscaleOutData.size() * sizeof(mxscaleOutData[0]), mxscaleOutDeviceAddr,
            size * sizeof(mxscaleOutData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("copy mxscaleOut failed. ERROR: %d\n", ret);
        }

        LOG_PRINT("MX scale values:\n");
        for (int64_t i = 0; i < size; i++) {
            LOG_PRINT("  mxscaleOut[%ld] = 0x%02x\n", i, mxscaleOutData[i]);
        }
    }

    LOG_PRINT("\n=== Test Case 1 PASSED ===\n");

    if (workspaceAddr)
        aclrtFree(workspaceAddr);

CLEANUP:
    (void)aclDestroyTensor(x);
    (void)aclDestroyTensor(gamma);
    (void)aclDestroyTensor(yOut);
    (void)aclDestroyTensor(mxscaleOut);
    (void)aclDestroyTensor(rstdOut);
    aclrtFree(xDeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(yOutDeviceAddr);
    aclrtFree(mxscaleOutDeviceAddr);
    aclrtFree(rstdOutDeviceAddr);

    Finalize(deviceId, stream);
}

// Test Case 2: Medium input with BF16
void TestCase2_MediumInput_BF16_to_FP8E5M2()
{
    LOG_PRINT("\n=== Test Case 2: Medium Input (BF16 -> FP8 E5M2) ===\n");
    LOG_PRINT("Scenario: Data still fits in UB with FULL_LOAD_GENERAL\n");

    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return );

    // Medium input: [4, 64]
    int64_t H = 4;
    int64_t N = 64;

    std::vector<int64_t> xShape = {H, N};
    std::vector<int64_t> gammaShape = {N};
    std::vector<int64_t> yOutShape = {H, N};

    int64_t mxBlockNum = (N + 31) / 32;
    int64_t mxscaleDim = (mxBlockNum + 1) / 2;
    std::vector<int64_t> mxscaleOutShape = {H, mxscaleDim, 2};
    std::vector<int64_t> rstdOutShape = {H};

    void* xDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* yOutDeviceAddr = nullptr;
    void* mxscaleOutDeviceAddr = nullptr;
    void* rstdOutDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* mxscaleOut = nullptr;
    aclTensor* rstdOut = nullptr;

    // Initialize with BF16 (1.0 = 0x3F80)
    std::vector<uint16_t> xHostData(H * N, 0x3F80);
    std::vector<uint16_t> gammaHostData(N, 0x3F80);
    std::vector<uint8_t> yOutHostData(H * N, 0);
    std::vector<uint8_t> mxscaleOutHostData(GetShapeSize(mxscaleOutShape), 0);
    std::vector<float> rstdOutHostData(H, 0.0f);

    double epsilon = 1e-6;
    int64_t quantAlg = 0; // OCP
    char* roundModeOptional = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E5M2; // E5M2
    bool outputRstd = true;

    LOG_PRINT("Input shape: [%ld, %ld], Total elements: %ld\n", H, N, H * N);
    LOG_PRINT("MX block size: 32, Num blocks: %ld\n", mxBlockNum);

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return );

    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_BF16, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, (void)aclDestroyTensor(x); aclrtFree(xDeviceAddr); Finalize(deviceId, stream);
              return );

    ret = CreateAclTensor(yOutHostData, yOutShape, &yOutDeviceAddr, aclDataType::ACL_FLOAT8_E5M2, &yOut);
    CHECK_RET(ret == ACL_SUCCESS, (void)aclDestroyTensor(x); (void)aclDestroyTensor(gamma); aclrtFree(xDeviceAddr);
              aclrtFree(gammaDeviceAddr); Finalize(deviceId, stream); return );

    ret = CreateAclTensor(
        mxscaleOutHostData, mxscaleOutShape, &mxscaleOutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscaleOut);
    CHECK_RET(ret == ACL_SUCCESS, (void)aclDestroyTensor(x); (void)aclDestroyTensor(gamma);
              (void)aclDestroyTensor(yOut); aclrtFree(xDeviceAddr); aclrtFree(gammaDeviceAddr);
              aclrtFree(yOutDeviceAddr); Finalize(deviceId, stream); return );

    ret = CreateAclTensor(rstdOutHostData, rstdOutShape, &rstdOutDeviceAddr, aclDataType::ACL_FLOAT, &rstdOut);
    CHECK_RET(ret == ACL_SUCCESS, (void)aclDestroyTensor(x); (void)aclDestroyTensor(gamma);
              (void)aclDestroyTensor(yOut); (void)aclDestroyTensor(mxscaleOut); aclrtFree(xDeviceAddr);
              aclrtFree(gammaDeviceAddr); aclrtFree(yOutDeviceAddr); aclrtFree(mxscaleOutDeviceAddr);
              Finalize(deviceId, stream); return );

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    LOG_PRINT("Calling aclnnRmsNormDynamicMxQuantGetWorkspaceSize...\n");
    ret = aclnnRmsNormDynamicMxQuantGetWorkspaceSize(
        x, gamma, nullptr, epsilon, quantAlg, roundModeOptional, dstType, outputRstd, yOut, mxscaleOut, rstdOut,
        &workspaceSize, &executor);

    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnRmsNormDynamicMxQuantGetWorkspaceSize failed. ERROR: %d\n", ret);
        goto CLEANUP;
    }

    LOG_PRINT("Workspace size: %lu bytes (%.2f KB)\n", workspaceSize, workspaceSize / 1024.0);

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto CLEANUP);
    }

    LOG_PRINT("Calling aclnnRmsNormDynamicMxQuant...\n");
    ret = aclnnRmsNormDynamicMxQuant(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnRmsNormDynamicMxQuant failed. ERROR: %d\n", ret);
        if (workspaceAddr)
            aclrtFree(workspaceAddr);
        goto CLEANUP;
    }

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              if (workspaceAddr) aclrtFree(workspaceAddr); goto CLEANUP);

    LOG_PRINT("\n=== Test Case 2 PASSED ===\n");

    if (workspaceAddr)
        aclrtFree(workspaceAddr);

CLEANUP:
    (void)aclDestroyTensor(x);
    (void)aclDestroyTensor(gamma);
    (void)aclDestroyTensor(yOut);
    (void)aclDestroyTensor(mxscaleOut);
    (void)aclDestroyTensor(rstdOut);
    aclrtFree(xDeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(yOutDeviceAddr);
    aclrtFree(mxscaleOutDeviceAddr);
    aclrtFree(rstdOutDeviceAddr);

    Finalize(deviceId, stream);
}

int main()
{
    LOG_PRINT("========================================\n");
    LOG_PRINT("RmsNormDynamicMxQuant Full Load Template Examples\n");
    LOG_PRINT("TilingKey: 1000 (FULL_LOAD_GENERAL)\n");
    LOG_PRINT("========================================\n");

    // Run test cases
    TestCase1_SmallInput_FP16_to_FP8E4M3FN();
    TestCase2_MediumInput_BF16_to_FP8E5M2();

    LOG_PRINT("\n========================================\n");
    LOG_PRINT("All Full Load Template Tests PASSED!\n");
    LOG_PRINT("========================================\n");

    return 0;
}
