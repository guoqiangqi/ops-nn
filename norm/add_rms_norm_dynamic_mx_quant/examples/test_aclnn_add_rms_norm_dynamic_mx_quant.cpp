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
 * \file test_aclnn_add_rms_norm_dynamic_mx_quant.cpp
 * \brief aclnn example for AddRmsNormDynamicMxQuant operator (cannsim compatible).
 *
 * Test case:
 *   Inputs:  x1 [2, 128] bf16, x2 [2, 128] bf16, gamma [128] bf16
 *   Outputs: y [2, 128] fp8_e4m3fn, y_scale [2, 4] fp8_e8m0, x [2, 128] bf16
 *   Attrs:   epsilon=1e-6, dst_type=36 (FP8_E4M3FN), scale_alg=0
 *
 * Generates deterministic input data from fp32 random seed, saves all
 * input/output tensors to binary files for golden reference comparison.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_rms_norm_dynamic_mx_quant.h"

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

// ---------------------------------------------------------------------------
// Utility: shape size
// ---------------------------------------------------------------------------
int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

// ---------------------------------------------------------------------------
// ACL init
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// fp32 <-> bf16 conversion helpers
// ---------------------------------------------------------------------------
static uint16_t Float32ToBf16(float v)
{
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    // Round to nearest even: add rounding bias, then truncate lower 16 bits
    uint32_t rounding_bias = (bits >> 16) & 1;  // bit 16 (LSB of bf16 mantissa)
    bits += 0x7FFF + rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

// ---------------------------------------------------------------------------
// Save raw binary data to file
// ---------------------------------------------------------------------------
static bool SaveBinaryFile(const char* filename, const void* data, size_t bytes)
{
    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs) {
        LOG_PRINT("Failed to open %s for writing\n", filename);
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(data), bytes);
    ofs.close();
    LOG_PRINT("Saved %s (%zu bytes)\n", filename, bytes);
    return true;
}

// ---------------------------------------------------------------------------
// Create aclTensor from host data (templated on host element type)
// ---------------------------------------------------------------------------
template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape,
    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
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
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// ---------------------------------------------------------------------------
// Create output aclTensor (allocate device memory with given element size)
// ---------------------------------------------------------------------------
int CreateOutputAclTensor(
    const std::vector<int64_t>& shape, size_t elemBytes,
    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto numElem = GetShapeSize(shape);
    auto size = numElem * elemBytes;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemset(*deviceAddr, size, 0, size);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemset failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main()
{
    // -----------------------------------------------------------------------
    // 1. ACL initialisation
    // -----------------------------------------------------------------------
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // -----------------------------------------------------------------------
    // 2. Define shapes and attributes (configurable via env vars)
    // -----------------------------------------------------------------------
    // Shape from environment: TEST_ROWS, TEST_COLS (default: 2, 128)
    int64_t numRows = 2;
    int64_t numCols = 128;
    const char* envRows = std::getenv("TEST_ROWS");
    const char* envCols = std::getenv("TEST_COLS");
    if (envRows) numRows = std::atol(envRows);
    if (envCols) numCols = std::atol(envCols);

    // scale_dim = ceil_align(ceil(numCols/32), 2)
    int64_t scaleDim = ((numCols + 31) / 32);
    scaleDim = ((scaleDim + 1) / 2) * 2;

    LOG_PRINT("Test shape: [%ld, %ld], scaleDim=%ld\n", numRows, numCols, scaleDim);

    std::vector<int64_t> xShape     = {numRows, numCols};
    std::vector<int64_t> gammaShape = {numCols};
    std::vector<int64_t> yShape      = {numRows, numCols};
    std::vector<int64_t> yScaleShape = {numRows, scaleDim};
    std::vector<int64_t> xOutShape   = {numRows, numCols};

    // Attributes
    double  epsilon  = 1e-6;
    int64_t dstType  = 36;   // ACL_FLOAT8_E4M3FN
    int64_t scaleAlg = 0;    // standard MX floor-log2

    int64_t xShapeSize     = GetShapeSize(xShape);
    int64_t gammaShapeSize = GetShapeSize(gammaShape);

    // -----------------------------------------------------------------------
    // 3. Generate deterministic random input data in fp32, convert to bf16
    // -----------------------------------------------------------------------
    std::mt19937 gen(42);  // fixed seed for reproducibility
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Generate fp32 data
    std::vector<float> x1Fp32(xShapeSize);
    std::vector<float> x2Fp32(xShapeSize);
    std::vector<float> gammaFp32(gammaShapeSize);

    for (int64_t i = 0; i < xShapeSize; i++) {
        x1Fp32[i] = dist(gen);
    }
    for (int64_t i = 0; i < xShapeSize; i++) {
        x2Fp32[i] = dist(gen);
    }
    for (int64_t i = 0; i < gammaShapeSize; i++) {
        gammaFp32[i] = 0.5f + 0.5f * dist(gen);  // gamma in [0, 1] for stability
    }

    // Save fp32 source data for golden reference
    SaveBinaryFile("input_x1_fp32.bin", x1Fp32.data(), x1Fp32.size() * sizeof(float));
    SaveBinaryFile("input_x2_fp32.bin", x2Fp32.data(), x2Fp32.size() * sizeof(float));
    SaveBinaryFile("input_gamma_fp32.bin", gammaFp32.data(), gammaFp32.size() * sizeof(float));

    // Convert fp32 -> bf16 (stored as uint16_t)
    std::vector<uint16_t> x1Bf16(xShapeSize);
    std::vector<uint16_t> x2Bf16(xShapeSize);
    std::vector<uint16_t> gammaBf16(gammaShapeSize);

    for (int64_t i = 0; i < xShapeSize; i++) {
        x1Bf16[i] = Float32ToBf16(x1Fp32[i]);
    }
    for (int64_t i = 0; i < xShapeSize; i++) {
        x2Bf16[i] = Float32ToBf16(x2Fp32[i]);
    }
    for (int64_t i = 0; i < gammaShapeSize; i++) {
        gammaBf16[i] = Float32ToBf16(gammaFp32[i]);
    }

    // Save bf16 input data (the actual data sent to device)
    SaveBinaryFile("input_x1.bin", x1Bf16.data(), x1Bf16.size() * sizeof(uint16_t));
    SaveBinaryFile("input_x2.bin", x2Bf16.data(), x2Bf16.size() * sizeof(uint16_t));
    SaveBinaryFile("input_gamma.bin", gammaBf16.data(), gammaBf16.size() * sizeof(uint16_t));

    // -----------------------------------------------------------------------
    // 4. Create input aclTensors (bf16 on device)
    // -----------------------------------------------------------------------
    void* x1DeviceAddr    = nullptr;
    void* x2DeviceAddr    = nullptr;
    void* gammaDeviceAddr = nullptr;
    aclTensor* x1Tensor    = nullptr;
    aclTensor* x2Tensor    = nullptr;
    aclTensor* gammaTensor = nullptr;

    ret = CreateAclTensor(x1Bf16, xShape, &x1DeviceAddr, aclDataType::ACL_BF16, &x1Tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(x2Bf16, xShape, &x2DeviceAddr, aclDataType::ACL_BF16, &x2Tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(gammaBf16, gammaShape, &gammaDeviceAddr, aclDataType::ACL_BF16, &gammaTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // -----------------------------------------------------------------------
    // 5. Create output aclTensors
    // -----------------------------------------------------------------------
    void* yDeviceAddr      = nullptr;
    void* yScaleDeviceAddr = nullptr;
    void* xOutDeviceAddr   = nullptr;
    aclTensor* yTensor      = nullptr;
    aclTensor* yScaleTensor = nullptr;
    aclTensor* xOutTensor   = nullptr;

    // y: fp8_e4m3fn [2, 128], 1 byte per element
    ret = CreateOutputAclTensor(yShape, 1, &yDeviceAddr,
                                aclDataType::ACL_FLOAT8_E4M3FN, &yTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // y_scale: fp8_e8m0 [2, 4], 1 byte per element
    ret = CreateOutputAclTensor(yScaleShape, 1, &yScaleDeviceAddr,
                                aclDataType::ACL_FLOAT8_E8M0, &yScaleTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // x_out: bf16 [2, 128], 2 bytes per element
    ret = CreateOutputAclTensor(xOutShape, 2, &xOutDeviceAddr,
                                aclDataType::ACL_BF16, &xOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // -----------------------------------------------------------------------
    // 6. Call aclnn API (two-stage: GetWorkspaceSize + Execute)
    // -----------------------------------------------------------------------
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize(
        x1Tensor, x2Tensor, gammaTensor,
        epsilon, dstType, scaleAlg,
        yTensor, yScaleTensor, xOutTensor,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret);

    LOG_PRINT("workspaceSize = %lu\n", workspaceSize);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnAddRmsNormDynamicMxQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnAddRmsNormDynamicMxQuant failed. ERROR: %d\n", ret); return ret);

    // -----------------------------------------------------------------------
    // 7. Synchronise stream
    // -----------------------------------------------------------------------
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Operator execution completed successfully.\n");

    // -----------------------------------------------------------------------
    // 8. Copy output from device to host and save to binary files
    // -----------------------------------------------------------------------
    // y: fp8_e4m3fn [2, 128] - 1 byte per element
    int64_t yNumElem = GetShapeSize(yShape);
    std::vector<uint8_t> yHostData(yNumElem);
    ret = aclrtMemcpy(yHostData.data(), yNumElem * sizeof(uint8_t),
                      yDeviceAddr, yNumElem * sizeof(uint8_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("copy y from device to host failed. ERROR: %d\n", ret); return ret);
    SaveBinaryFile("output_y.bin", yHostData.data(), yHostData.size() * sizeof(uint8_t));

    // y_scale: fp8_e8m0 [2, 4] - 1 byte per element
    int64_t yScaleNumElem = GetShapeSize(yScaleShape);
    std::vector<uint8_t> yScaleHostData(yScaleNumElem);
    ret = aclrtMemcpy(yScaleHostData.data(), yScaleNumElem * sizeof(uint8_t),
                      yScaleDeviceAddr, yScaleNumElem * sizeof(uint8_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("copy y_scale from device to host failed. ERROR: %d\n", ret); return ret);
    SaveBinaryFile("output_y_scale.bin", yScaleHostData.data(), yScaleHostData.size() * sizeof(uint8_t));

    // x_out: bf16 [2, 128] - 2 bytes per element
    int64_t xOutNumElem = GetShapeSize(xOutShape);
    std::vector<uint16_t> xOutHostData(xOutNumElem);
    ret = aclrtMemcpy(xOutHostData.data(), xOutNumElem * sizeof(uint16_t),
                      xOutDeviceAddr, xOutNumElem * sizeof(uint16_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("copy x_out from device to host failed. ERROR: %d\n", ret); return ret);
    SaveBinaryFile("output_x.bin", xOutHostData.data(), xOutHostData.size() * sizeof(uint16_t));

    // Print a few output values for quick inspection
    LOG_PRINT("\n--- y (fp8_e4m3fn, raw hex) first 16 elements ---\n");
    for (int i = 0; i < 16 && i < yNumElem; i++) {
        LOG_PRINT("  y[%d] = 0x%02X\n", i, yHostData[i]);
    }

    LOG_PRINT("\n--- y_scale (fp8_e8m0, raw hex) all %ld elements ---\n", yScaleNumElem);
    for (int64_t i = 0; i < yScaleNumElem; i++) {
        LOG_PRINT("  y_scale[%ld] = 0x%02X\n", i, yScaleHostData[i]);
    }

    LOG_PRINT("\n--- x_out (bf16, raw hex) first 16 elements ---\n");
    for (int i = 0; i < 16 && i < xOutNumElem; i++) {
        LOG_PRINT("  x_out[%d] = 0x%04X\n", i, xOutHostData[i]);
    }

    // -----------------------------------------------------------------------
    // 9. Release tensors
    // -----------------------------------------------------------------------
    aclDestroyTensor(x1Tensor);
    aclDestroyTensor(x2Tensor);
    aclDestroyTensor(gammaTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(yScaleTensor);
    aclDestroyTensor(xOutTensor);

    // -----------------------------------------------------------------------
    // 10. Release device memory
    // -----------------------------------------------------------------------
    aclrtFree(x1DeviceAddr);
    aclrtFree(x2DeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(yScaleDeviceAddr);
    aclrtFree(xOutDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("\nAll done. Binary files saved for golden comparison.\n");
    return 0;
}
