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
 * \file test_aclnn_swiglu_mx_quant.cpp
 * \brief Cannsim test for SwigluMxQuant operator.
 *        Input: bf16 [4, 256] → SwiGLU on dim -1 (halve last dim) → y fp4_e2m1 [4, 128], mxscale fp8_e8m0 [4, 2, 2]
 *        Both activateDim and axis are the tail axis (-1).
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <fstream>
#include <string>

#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_mx_quant.h"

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

// bf16 encoding helper: convert float to bf16 (uint16_t)
static uint16_t float_to_bf16(float val)
{
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    // Round to nearest even
    uint32_t roundBit = 1u << 15;
    uint32_t lsb = (bits >> 16) & 1;
    bits += roundBit - (lsb == 0 ? 1 : 0);
    return static_cast<uint16_t>(bits >> 16);
}

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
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

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// Create output tensor (no host data to copy, just allocate device memory)
int CreateOutputAclTensor(int64_t byteSize, const std::vector<int64_t>& shape,
                          void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto ret = aclrtMalloc(deviceAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemset(*deviceAddr, byteSize, 0, byteSize);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemset failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void SaveBinFile(const std::string& filename, const void* data, size_t bytes)
{
    std::ofstream ofs(filename, std::ios::binary);
    if (ofs.is_open()) {
        ofs.write(reinterpret_cast<const char*>(data), bytes);
        ofs.close();
        LOG_PRINT("Saved %s (%zu bytes)\n", filename.c_str(), bytes);
    } else {
        LOG_PRINT("Failed to save %s\n", filename.c_str());
    }
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;

    // 1. Init ACL
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    // 2. Define shapes
    // Input: x bf16 [4, 256] — activateDim=-1 halves last dim (256→128), axis=-1 quantizes last dim
    // After SwiGLU: y shape [4, 128]
    // mxscale shape: start [4, 128] → axis=-1 compress: [4, ceil(128/32)=4] → last dim pack: [4, (4+1)/2=2] → append 2: [4, 2, 2]
    std::vector<int64_t> xShape = {4, 256};
    std::vector<int64_t> yShape = {4, 128};
    std::vector<int64_t> mxscaleShape = {4, 2, 2};

    int64_t xElements = GetShapeSize(xShape);
    int64_t yElements = GetShapeSize(yShape);
    int64_t mxscaleElements = GetShapeSize(mxscaleShape);

    // 3. Prepare input data — bf16 random values in [-1.0, 1.0]
    std::vector<uint16_t> xHostData(xElements);
    srand(42);
    for (int64_t i = 0; i < xElements; i++) {
        float val = (static_cast<float>(rand()) / RAND_MAX) * 2.0f - 1.0f;
        xHostData[i] = float_to_bf16(val);
    }

    // Save input for golden reference
    SaveBinFile("input_x.bin", xHostData.data(), xHostData.size() * sizeof(uint16_t));

    // 4. Create tensors
    void* xDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* mxscaleDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* mxscaleOut = nullptr;

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create x tensor failed\n"); Finalize(deviceId, stream); return ret);

    // y output: fp4_e2m1 packed — each byte holds 2 fp4 values, so byte size = yElements / 2
    int64_t yByteSize = (yElements + 1) / 2;  // fp4 packed
    ret = CreateOutputAclTensor(yByteSize, yShape, &yDeviceAddr, static_cast<aclDataType>(40), &yOut);  // ACL_FP4_E2M1 = 40
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create yOut tensor failed\n"); Finalize(deviceId, stream); return ret);

    // mxscale output: fp8_e8m0, 1 byte each
    int64_t mxscaleByteSize = mxscaleElements;
    ret = CreateOutputAclTensor(mxscaleByteSize, mxscaleShape, &mxscaleDeviceAddr,
                                aclDataType::ACL_FLOAT8_E8M0, &mxscaleOut);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create mxscaleOut tensor failed\n"); Finalize(deviceId, stream); return ret);

    // 5. Attributes
    bool activateLeft = false;
    int64_t activateDim = -1;    // halve last dim (both activateDim and axis are tail axis)
    int64_t swigluMode = 0;
    double clampLimit = 7.0;
    double gluAlpha = 1.702;
    double gluBias = 1.0;
    int64_t groupMode = 0;
    int64_t axis = -1;           // quantize along last dim
    int64_t dstType = 40;        // FP4_E2M1
    char roundMode[] = "rint";
    int64_t scaleAlg = 0;
    double maxDtypeValue = 0.0;

    // 6. GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    LOG_PRINT("Calling aclnnSwigluMxQuantGetWorkspaceSize...\n");
    ret = aclnnSwigluMxQuantGetWorkspaceSize(
        x, nullptr,  // groupIndexOptional = nullptr
        activateLeft, activateDim, swigluMode,
        clampLimit, gluAlpha, gluBias,
        groupMode, axis, dstType,
        roundMode, scaleAlg, maxDtypeValue,
        yOut, mxscaleOut,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnSwigluMxQuantGetWorkspaceSize failed. ERROR: %d\n", ret);
              Finalize(deviceId, stream); return ret);
    LOG_PRINT("workspaceSize = %lu\n", workspaceSize);

    // 7. Allocate workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("Allocate workspace failed. ERROR: %d\n", ret);
                  Finalize(deviceId, stream); return ret);
    }

    // 8. Execute
    LOG_PRINT("Calling aclnnSwigluMxQuant...\n");
    ret = aclnnSwigluMxQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnSwigluMxQuant failed. ERROR: %d\n", ret);
              Finalize(deviceId, stream); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              Finalize(deviceId, stream); return ret);

    LOG_PRINT("Operator execution completed successfully.\n");

    // 9. Copy results to host
    std::vector<uint8_t> yHostData(yByteSize, 0);
    ret = aclrtMemcpy(yHostData.data(), yByteSize, yDeviceAddr, yByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y from device to host failed. ERROR: %d\n", ret);
              Finalize(deviceId, stream); return ret);

    std::vector<uint8_t> mxscaleHostData(mxscaleByteSize, 0);
    ret = aclrtMemcpy(mxscaleHostData.data(), mxscaleByteSize, mxscaleDeviceAddr,
                      mxscaleByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mxscale from device to host failed. ERROR: %d\n", ret);
              Finalize(deviceId, stream); return ret);

    // 10. Print and save results
    LOG_PRINT("y output (fp4_e2m1 packed, %ld bytes):\n", yByteSize);
    for (int64_t i = 0; i < yByteSize && i < 32; i++) {
        LOG_PRINT("  y_packed[%ld] = 0x%02x\n", i, yHostData[i]);
    }

    LOG_PRINT("mxscale output (%ld bytes):\n", mxscaleByteSize);
    for (int64_t i = 0; i < mxscaleByteSize; i++) {
        LOG_PRINT("  mxscale[%ld] = 0x%02x (e8m0 exponent=%d)\n", i, mxscaleHostData[i], mxscaleHostData[i]);
    }

    SaveBinFile("output_y.bin", yHostData.data(), yByteSize);
    SaveBinFile("output_mxscale.bin", mxscaleHostData.data(), mxscaleByteSize);

    // 11. Cleanup
    aclDestroyTensor(x);
    aclDestroyTensor(yOut);
    aclDestroyTensor(mxscaleOut);
    aclrtFree(xDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(mxscaleDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);

    Finalize(deviceId, stream);
    return 0;
}
