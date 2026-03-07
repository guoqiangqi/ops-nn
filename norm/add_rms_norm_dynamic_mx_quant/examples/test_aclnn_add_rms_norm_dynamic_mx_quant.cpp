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
 *   Inputs:  x1 [2, 128] bf16, x2 [2, 128] bf16, gamma [128] bf16, beta [128] bf16 (optional)
 *   Outputs: y [2, 128] fp8_e4m3fn, mxscale [2, 4] fp8_e8m0, x [2, 128] bf16
 *   Attrs:   epsilon=1e-6, dst_type=36 (FP8_E4M3FN), quant_alg=0, round_mode="rint"
 *
 * Env vars: TEST_ROWS, TEST_COLS, TEST_BETA=1 (enable beta), TEST_ROUND_MODE,
 *           TEST_INPUT_DTYPE=bf16|fp16|fp32 (default: bf16),
 *           TEST_QUANT_ALG=0|1 (default: 0; 1=ceil exponent, FP8 only)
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
        fflush(stdout);                 \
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
// fp32 -> fp16 conversion helper (IEEE 754 round-to-nearest-even)
// ---------------------------------------------------------------------------
static uint16_t Float32ToFp16(float v)
{
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));

    uint32_t sign = (bits >> 31) & 1;
    int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFF) - 127;
    uint32_t mant = bits & 0x7FFFFF;

    uint16_t result;
    if (exp > 15) {
        // overflow -> infinity
        result = static_cast<uint16_t>((sign << 15) | 0x7C00);
    } else if (exp < -24) {
        // underflow -> zero
        result = static_cast<uint16_t>(sign << 15);
    } else if (exp < -14) {
        // subnormal fp16
        mant |= 0x800000;  // implicit leading 1
        int shift = -exp - 14 + 13;  // total right shift for fp16 subnormal
        uint32_t rounded = mant >> shift;
        // round-to-nearest-even
        uint32_t trail = mant & ((1u << shift) - 1);
        uint32_t half  = 1u << (shift - 1);
        if (trail > half || (trail == half && (rounded & 1))) {
            rounded++;
        }
        result = static_cast<uint16_t>((sign << 15) | rounded);
    } else {
        // normal fp16
        uint32_t fp16Exp = static_cast<uint32_t>(exp + 15);
        uint32_t fp16Mant = mant >> 13;
        // round-to-nearest-even
        uint32_t trail = mant & 0x1FFF;
        if (trail > 0x1000 || (trail == 0x1000 && (fp16Mant & 1))) {
            fp16Mant++;
            if (fp16Mant >= 0x400) {
                fp16Mant = 0;
                fp16Exp++;
            }
        }
        if (fp16Exp >= 0x1F) {
            result = static_cast<uint16_t>((sign << 15) | 0x7C00);
        } else {
            result = static_cast<uint16_t>((sign << 15) | (fp16Exp << 10) | fp16Mant);
        }
    }
    return result;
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
    void** deviceAddr, aclDataType dataType, aclTensor** tensor,
    size_t allocBytes = 0)   // 0 = use logical shape size; >0 = use aligned size
{
    auto numElem = GetShapeSize(shape);
    auto size = (allocBytes > 0) ? allocBytes : (numElem * elemBytes);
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

    // Attributes (must be parsed before shape computation)
    double  epsilon  = 1e-6;
    int64_t dstType  = 36;   // ACL_FLOAT8_E4M3FN
    int64_t quantAlg = 0;    // standard MX floor-log2
    const char* envQuantAlg = std::getenv("TEST_QUANT_ALG");
    if (envQuantAlg) quantAlg = std::atol(envQuantAlg);
    char roundMode[16] = "rint";
    const char* envRoundMode = std::getenv("TEST_ROUND_MODE");
    if (envRoundMode) {
        std::strncpy(roundMode, envRoundMode, sizeof(roundMode) - 1);
        roundMode[sizeof(roundMode) - 1] = '\0';
    }
    // TEST_DST_TYPE: 35=FP8_E5M2, 36=FP8_E4M3FN, 40=FP4_E2M1, 41=FP4_E1M2
    const char* envDstType = std::getenv("TEST_DST_TYPE");
    if (envDstType) dstType = std::atol(envDstType);
    bool isFp4 = (dstType == 40 || dstType == 41);  // ACL_FLOAT4_E2M1 or ACL_FLOAT4_E1M2

    // TEST_INPUT_DTYPE: "bf16" (default), "fp16", or "fp32"
    int inputMode = 0;  // 0=bf16, 1=fp16, 2=fp32
    aclDataType inputAclType = aclDataType::ACL_BF16;
    const char* envInputDtype = std::getenv("TEST_INPUT_DTYPE");
    if (envInputDtype && std::string(envInputDtype) == "fp16") {
        inputMode = 1;
        inputAclType = aclDataType::ACL_FLOAT16;
    } else if (envInputDtype && std::string(envInputDtype) == "fp32") {
        inputMode = 2;
        inputAclType = aclDataType::ACL_FLOAT;
    }
    bool useFp16Input = (inputMode == 1);
    bool useFp32Input = (inputMode == 2);

    // Optional beta
    bool useBeta = false;
    const char* envBeta = std::getenv("TEST_BETA");
    if (envBeta && std::string(envBeta) == "1") {
        useBeta = true;
    }

    const char* inputDtypeStr = useFp32Input ? "fp32" : (useFp16Input ? "fp16" : "bf16");
    LOG_PRINT("Config: dst_type=%ld, input_dtype=%s, quant_alg=%ld, round_mode=%s, beta=%d\n",
              dstType, inputDtypeStr, quantAlg, roundMode, useBeta ? 1 : 0);

    // scale_dim computation depends on output dtype
    int64_t scaleNum = ((numCols + 31) / 32);  // ceil(numCols / MX_BLOCK_SIZE)

    LOG_PRINT("Test shape: [%ld, %ld], scaleNum=%ld, isFp4=%d\n",
              numRows, numCols, scaleNum, isFp4);
    fflush(stdout);

    // Compute aligned output buffer sizes.
    // Kernel writes output with aligned strides (all 32-byte multiples) so that
    // DataCopyPad GM destination addresses are always 32-byte aligned.
    // These sizes must match the kernel's yUbStride / scaleUbStride calculations.
    const int64_t ELEM_BYTES_HOST = useFp32Input ? 4 : 2;  // fp32=4, bf16/fp16=2
    int64_t numColAlign_host = ((numCols * ELEM_BYTES_HOST + 31) / 32) * 32 / ELEM_BYTES_HOST;
    const int64_t VL_BF16_HOST = 128;  // VL_SIZE(256) / sizeof(bf16)(2)
    int64_t dataLoopNum_host = (numCols + VL_BF16_HOST * 2 - 1) / (VL_BF16_HOST * 2);  // ceil(numCols/256)
    int64_t yUbStride_host;
    if (isFp4) {
        int64_t fp4Write   = dataLoopNum_host * 2 * 64;
        int64_t fp4Nominal = numColAlign_host / 2;
        yUbStride_host = (fp4Write > fp4Nominal) ? fp4Write : fp4Nominal;
    } else {
        yUbStride_host = dataLoopNum_host * 4 * 64;  // fp8WriteStride (256-byte multiple)
    }
    int64_t scaleNumAlign_host = ((scaleNum + 1) / 2) * 2;  // CeilAlign(scaleNum, 2)
    int64_t scaleUbStride_host = ((scaleNumAlign_host + 31) / 32) * 32;
    LOG_PRINT("AlignedSizes: numColAlign=%ld, yUbStride=%ld, scaleUbStride=%ld\n",
              numColAlign_host, yUbStride_host, scaleUbStride_host);

    // Debug: print critical environment variables
    const char* envVars[] = {"ASCEND_HOME_PATH", "ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH",
                              "ASCEND_TOOLKIT_HOME", "LD_LIBRARY_PATH", nullptr};
    for (int i = 0; envVars[i]; i++) {
        const char* val = std::getenv(envVars[i]);
        LOG_PRINT("ENV %s=%s\n", envVars[i], val ? val : "(null)");
    }
    fflush(stdout);

    std::vector<int64_t> xShape     = {numRows, numCols};
    std::vector<int64_t> gammaShape = {numCols};
    std::vector<int64_t> yShape      = {numRows, numCols};
    // FP4: mxscale shape = [numRows, ceil(scaleNum/2), 2]
    // FP8: mxscale shape = [numRows, ceil_align(scaleNum, 2)]
    std::vector<int64_t> mxscaleShape;
    if (isFp4) {
        int64_t scaleGroupDim = (scaleNum + 1) / 2;
        mxscaleShape = {numRows, scaleGroupDim, 2};
    } else {
        int64_t scaleDim = ((scaleNum + 1) / 2) * 2;  // ceil_align(scaleNum, 2)
        mxscaleShape = {numRows, scaleDim};
    }
    std::vector<int64_t> xOutShape   = {numRows, numCols};
    std::vector<int64_t> rstdShape   = {numRows};
    std::vector<int64_t> betaShape   = {numCols};

    int64_t xShapeSize     = GetShapeSize(xShape);
    int64_t gammaShapeSize = GetShapeSize(gammaShape);

    // -----------------------------------------------------------------------
    // 3. Generate deterministic random input data in fp32, convert to bf16
    //    TEST_DATA_MODE selects boundary-value scenarios (0 = default)
    //    TEST_GAMMA_VAL / TEST_BETA_VAL override gamma/beta fixed values
    // -----------------------------------------------------------------------
    int dataMode = 0;
    const char* envDataMode = std::getenv("TEST_DATA_MODE");
    if (envDataMode) dataMode = std::atoi(envDataMode);

    float gammaFixedVal = 0.0f;
    const char* envGammaVal = std::getenv("TEST_GAMMA_VAL");
    if (envGammaVal) gammaFixedVal = std::atof(envGammaVal);

    float betaFixedVal = 0.0f;
    const char* envBetaVal = std::getenv("TEST_BETA_VAL");
    if (envBetaVal) betaFixedVal = std::atof(envBetaVal);

    LOG_PRINT("DataMode: %d, gammaFixedVal=%f, betaFixedVal=%f\n",
              dataMode, gammaFixedVal, betaFixedVal);

    std::mt19937 gen(42);  // fixed seed for reproducibility
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Generate fp32 data
    std::vector<float> x1Fp32(xShapeSize);
    std::vector<float> x2Fp32(xShapeSize);
    std::vector<float> gammaFp32(gammaShapeSize);
    std::vector<float> betaFp32(gammaShapeSize, 0.0f);

    switch (dataMode) {
    case 0:  // default — existing behavior
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = dist(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = dist(gen);
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 0.5f + 0.5f * dist(gen);
        if (useBeta) {
            for (int64_t i = 0; i < gammaShapeSize; i++) betaFp32[i] = 0.1f * dist(gen);
        }
        break;

    case 1: {  // large: x in [-100, 100], gamma=2
        std::uniform_real_distribution<float> distL(-100.0f, 100.0f);
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = distL(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = distL(gen);
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 2.0f;
        if (useBeta) {
            for (int64_t i = 0; i < gammaShapeSize; i++) betaFp32[i] = dist(gen);
        }
        break;
    }

    case 2: {  // huge: x in [-30000, 30000], gamma=10
        std::uniform_real_distribution<float> distH(-30000.0f, 30000.0f);
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = distH(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = distH(gen);
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 10.0f;
        if (useBeta) {
            for (int64_t i = 0; i < gammaShapeSize; i++) betaFp32[i] = 5.0f * dist(gen);
        }
        break;
    }

    case 3:  // zeros: all zero input
        std::memset(x1Fp32.data(), 0, xShapeSize * sizeof(float));
        std::memset(x2Fp32.data(), 0, xShapeSize * sizeof(float));
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 1.0f;
        // beta stays 0
        break;

    case 4: {  // cancellation: x2 ≈ -x1
        std::uniform_real_distribution<float> distC(100.0f, 200.0f);
        std::uniform_real_distribution<float> noise(-0.01f, 0.01f);
        for (int64_t i = 0; i < xShapeSize; i++) {
            x1Fp32[i] = distC(gen);
            x2Fp32[i] = -x1Fp32[i] + noise(gen);
        }
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 1.0f;
        break;
    }

    case 5: {  // tiny: x in [-1e-4, 1e-4], gamma=0.01
        std::uniform_real_distribution<float> distT(-1e-4f, 1e-4f);
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = distT(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = distT(gen);
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 0.01f;
        break;
    }

    case 6:  // identical: all x1=5.0, x2=0
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = 5.0f;
        std::memset(x2Fp32.data(), 0, xShapeSize * sizeof(float));
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 1.0f;
        break;

    case 7:  // single_spike: row[0]=10000, rest=0
        std::memset(x1Fp32.data(), 0, xShapeSize * sizeof(float));
        for (int64_t r = 0; r < numRows; r++) x1Fp32[r * numCols] = 10000.0f;
        std::memset(x2Fp32.data(), 0, xShapeSize * sizeof(float));
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 1.0f;
        break;

    case 8:  // large_gamma: x in [-1,1], gamma=500 (or TEST_GAMMA_VAL)
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = dist(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = dist(gen);
        {
            float g = (gammaFixedVal > 0.0f) ? gammaFixedVal : 500.0f;
            for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = g;
        }
        break;

    case 9:  // zero_gamma: gamma=0
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = dist(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = dist(gen);
        std::memset(gammaFp32.data(), 0, gammaShapeSize * sizeof(float));
        break;

    case 10:  // neg_gamma: gamma=-1.0
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = dist(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = dist(gen);
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = -1.0f;
        break;

    case 11:  // large_beta: gamma=1, beta=100 (or TEST_BETA_VAL)
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = dist(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = dist(gen);
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 1.0f;
        if (useBeta) {
            float b = (betaFixedVal != 0.0f) ? betaFixedVal : 100.0f;
            for (int64_t i = 0; i < gammaShapeSize; i++) betaFp32[i] = b;
        }
        break;

    case 12: {  // outlier_block: pos0 of each 32-block = 100, rest tiny
        std::uniform_real_distribution<float> distS(-0.1f, 0.1f);
        for (int64_t i = 0; i < xShapeSize; i++)
            x1Fp32[i] = (i % 32 == 0) ? 100.0f : distS(gen);
        std::memset(x2Fp32.data(), 0, xShapeSize * sizeof(float));
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 1.0f;
        break;
    }

    case 13: {  // near_type_max: gamma chosen so y_norm ≈ 95% of type_max
        float typeMax = 448.0f;  // E4M3 default
        if (dstType == 35) typeMax = 57344.0f;
        else if (dstType == 40) typeMax = 6.0f;
        else if (dstType == 41) typeMax = 1.75f;
        float targetGamma = typeMax / 1.73f * 0.95f;
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = dist(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = dist(gen);
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = targetGamma;
        break;
    }

    default:
        LOG_PRINT("WARNING: Unknown TEST_DATA_MODE=%d, using mode 0\n", dataMode);
        for (int64_t i = 0; i < xShapeSize; i++) x1Fp32[i] = dist(gen);
        for (int64_t i = 0; i < xShapeSize; i++) x2Fp32[i] = dist(gen);
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaFp32[i] = 0.5f + 0.5f * dist(gen);
        if (useBeta) {
            for (int64_t i = 0; i < gammaShapeSize; i++) betaFp32[i] = 0.1f * dist(gen);
        }
        break;
    }

    // Save fp32 source data for golden reference
    SaveBinaryFile("input_x1_fp32.bin", x1Fp32.data(), x1Fp32.size() * sizeof(float));
    SaveBinaryFile("input_x2_fp32.bin", x2Fp32.data(), x2Fp32.size() * sizeof(float));
    SaveBinaryFile("input_gamma_fp32.bin", gammaFp32.data(), gammaFp32.size() * sizeof(float));
    if (useBeta) {
        SaveBinaryFile("input_beta_fp32.bin", betaFp32.data(), betaFp32.size() * sizeof(float));
    }

    // Convert fp32 -> bf16/fp16 (stored as uint16_t), or keep fp32
    std::vector<uint16_t> x1Half(xShapeSize);
    std::vector<uint16_t> x2Half(xShapeSize);
    std::vector<uint16_t> gammaHalf(gammaShapeSize);
    std::vector<uint16_t> betaHalf(gammaShapeSize);

    if (!useFp32Input) {
        auto ConvertFn = useFp16Input ? Float32ToFp16 : Float32ToBf16;
        for (int64_t i = 0; i < xShapeSize; i++) x1Half[i] = ConvertFn(x1Fp32[i]);
        for (int64_t i = 0; i < xShapeSize; i++) x2Half[i] = ConvertFn(x2Fp32[i]);
        for (int64_t i = 0; i < gammaShapeSize; i++) gammaHalf[i] = ConvertFn(gammaFp32[i]);
        if (useBeta) {
            for (int64_t i = 0; i < gammaShapeSize; i++) betaHalf[i] = ConvertFn(betaFp32[i]);
        }
        SaveBinaryFile("input_x1.bin", x1Half.data(), x1Half.size() * sizeof(uint16_t));
        SaveBinaryFile("input_x2.bin", x2Half.data(), x2Half.size() * sizeof(uint16_t));
        SaveBinaryFile("input_gamma.bin", gammaHalf.data(), gammaHalf.size() * sizeof(uint16_t));
        if (useBeta) {
            SaveBinaryFile("input_beta.bin", betaHalf.data(), betaHalf.size() * sizeof(uint16_t));
        }
    } else {
        // fp32 mode: save fp32 data as "input_*.bin" (golden script reads input_*_fp32.bin)
        SaveBinaryFile("input_x1.bin", x1Fp32.data(), x1Fp32.size() * sizeof(float));
        SaveBinaryFile("input_x2.bin", x2Fp32.data(), x2Fp32.size() * sizeof(float));
        SaveBinaryFile("input_gamma.bin", gammaFp32.data(), gammaFp32.size() * sizeof(float));
        if (useBeta) {
            SaveBinaryFile("input_beta.bin", betaFp32.data(), betaFp32.size() * sizeof(float));
        }
    }

    // -----------------------------------------------------------------------
    // 4. Create input aclTensors (bf16 on device)
    // -----------------------------------------------------------------------
    void* x1DeviceAddr    = nullptr;
    void* x2DeviceAddr    = nullptr;
    void* gammaDeviceAddr = nullptr;
    aclTensor* x1Tensor    = nullptr;
    aclTensor* x2Tensor    = nullptr;
    aclTensor* gammaTensor = nullptr;

    if (useFp32Input) {
        ret = CreateAclTensor(x1Fp32, xShape, &x1DeviceAddr, inputAclType, &x1Tensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(x2Fp32, xShape, &x2DeviceAddr, inputAclType, &x2Tensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(gammaFp32, gammaShape, &gammaDeviceAddr, inputAclType, &gammaTensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else {
        ret = CreateAclTensor(x1Half, xShape, &x1DeviceAddr, inputAclType, &x1Tensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(x2Half, xShape, &x2DeviceAddr, inputAclType, &x2Tensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(gammaHalf, gammaShape, &gammaDeviceAddr, inputAclType, &gammaTensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    void* betaDeviceAddr = nullptr;
    aclTensor* betaTensor = nullptr;
    if (useBeta) {
        if (useFp32Input) {
            ret = CreateAclTensor(betaFp32, betaShape, &betaDeviceAddr, inputAclType, &betaTensor);
        } else {
            ret = CreateAclTensor(betaHalf, betaShape, &betaDeviceAddr, inputAclType, &betaTensor);
        }
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    // -----------------------------------------------------------------------
    // 5. Create output aclTensors
    // -----------------------------------------------------------------------
    void* yDeviceAddr      = nullptr;
    void* mxscaleDeviceAddr = nullptr;
    void* xOutDeviceAddr   = nullptr;
    aclTensor* yTensor      = nullptr;
    aclTensor* mxscaleTensor = nullptr;
    aclTensor* xOutTensor   = nullptr;

    // y output: allocate aligned buffer (kernel writes with yUbStride per row)
    aclDataType yAclType = static_cast<aclDataType>(dstType);
    ret = CreateOutputAclTensor(yShape, 1, &yDeviceAddr, yAclType, &yTensor,
                                static_cast<size_t>(numRows * yUbStride_host));
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // mxscale: fp8_e8m0, allocate aligned buffer (kernel writes with scaleUbStride per row)
    ret = CreateOutputAclTensor(mxscaleShape, 1, &mxscaleDeviceAddr,
                                aclDataType::ACL_FLOAT8_E8M0, &mxscaleTensor,
                                static_cast<size_t>(numRows * scaleUbStride_host));
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // x_out: same dtype as input, allocate aligned buffer (kernel writes numColAlign elems/row)
    size_t xOutElemBytes = useFp32Input ? 4 : 2;
    ret = CreateOutputAclTensor(xOutShape, xOutElemBytes, &xOutDeviceAddr, inputAclType, &xOutTensor,
                                static_cast<size_t>(numRows * numColAlign_host * xOutElemBytes));
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // rstd: float32, one value per row, aligned to 32 bytes
    void* rstdDeviceAddr = nullptr;
    aclTensor* rstdTensor = nullptr;
    size_t rstdAllocBytes = ((static_cast<size_t>(numRows) * sizeof(float) + 31) / 32) * 32;
    ret = CreateOutputAclTensor(rstdShape, sizeof(float), &rstdDeviceAddr,
                                aclDataType::ACL_FLOAT, &rstdTensor, rstdAllocBytes);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // -----------------------------------------------------------------------
    // 6. Call aclnn API (two-stage: GetWorkspaceSize + Execute)
    // -----------------------------------------------------------------------
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize(
        x1Tensor, x2Tensor, gammaTensor, betaTensor,
        epsilon, dstType, quantAlg, roundMode,
        yTensor, mxscaleTensor, xOutTensor,
        rstdTensor,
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
    // y output: copy back aligned bytes (kernel wrote with yUbStride per row)
    int64_t yBytesAligned = numRows * yUbStride_host;
    std::vector<uint8_t> yHostData(static_cast<size_t>(yBytesAligned));
    ret = aclrtMemcpy(yHostData.data(), static_cast<size_t>(yBytesAligned),
                      yDeviceAddr, static_cast<size_t>(yBytesAligned),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("copy y from device to host failed. ERROR: %d\n", ret); return ret);
    SaveBinaryFile("output_y.bin", yHostData.data(), static_cast<size_t>(yBytesAligned));

    // mxscale: copy back aligned bytes (kernel wrote with scaleUbStride per row)
    int64_t mxscaleBytesAligned = numRows * scaleUbStride_host;
    std::vector<uint8_t> mxscaleHostData(static_cast<size_t>(mxscaleBytesAligned));
    ret = aclrtMemcpy(mxscaleHostData.data(), static_cast<size_t>(mxscaleBytesAligned),
                      mxscaleDeviceAddr, static_cast<size_t>(mxscaleBytesAligned),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("copy mxscale from device to host failed. ERROR: %d\n", ret); return ret);
    SaveBinaryFile("output_mxscale.bin", mxscaleHostData.data(), static_cast<size_t>(mxscaleBytesAligned));

    // x_out: copy back aligned bytes (kernel wrote numColAlign elems/row)
    int64_t xOutBytesAligned = numRows * numColAlign_host * static_cast<int64_t>(xOutElemBytes);
    std::vector<uint8_t> xOutHostData(static_cast<size_t>(xOutBytesAligned));
    ret = aclrtMemcpy(xOutHostData.data(), static_cast<size_t>(xOutBytesAligned),
                      xOutDeviceAddr, static_cast<size_t>(xOutBytesAligned),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("copy x_out from device to host failed. ERROR: %d\n", ret); return ret);
    SaveBinaryFile("output_x.bin", xOutHostData.data(), static_cast<size_t>(xOutBytesAligned));

    // rstd: copy back float32 values
    std::vector<uint8_t> rstdHostData(rstdAllocBytes);
    ret = aclrtMemcpy(rstdHostData.data(), rstdAllocBytes,
                      rstdDeviceAddr, rstdAllocBytes,
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("copy rstd from device to host failed. ERROR: %d\n", ret); return ret);
    SaveBinaryFile("output_rstd.bin", rstdHostData.data(), static_cast<size_t>(numRows * sizeof(float)));

    // Print rstd values
    LOG_PRINT("\n--- rstd (float32) ---\n");
    const float* rstdFloats = reinterpret_cast<const float*>(rstdHostData.data());
    for (int64_t i = 0; i < numRows; i++) {
        LOG_PRINT("  rstd[%ld] = %.8f\n", i, rstdFloats[i]);
    }

    // Print a few output values for quick inspection
    const char* yTypeStr = isFp4 ? (dstType == 40 ? "fp4_e2m1" : "fp4_e1m2") :
                           (dstType == 36 ? "fp8_e4m3fn" : "fp8_e5m2");
    LOG_PRINT("\n--- y (%s, raw hex) first 16 bytes ---\n", yTypeStr);
    for (int64_t i = 0; i < 16 && i < yBytesAligned; i++) {
        LOG_PRINT("  y[%ld] = 0x%02X\n", i, yHostData[static_cast<size_t>(i)]);
    }

    int64_t mxscaleNumElem = GetShapeSize(mxscaleShape);  // logical count for display
    LOG_PRINT("\n--- mxscale (fp8_e8m0, raw hex) all %ld logical elements ---\n", mxscaleNumElem);
    for (int64_t i = 0; i < mxscaleNumElem && i < mxscaleBytesAligned; i++) {
        LOG_PRINT("  mxscale[%ld] = 0x%02X\n", i, mxscaleHostData[static_cast<size_t>(i)]);
    }

    int64_t xOutNumElem = numRows * numCols;  // logical count for display
    LOG_PRINT("\n--- x_out (%s, raw hex) first 16 elements ---\n", inputDtypeStr);
    if (useFp32Input) {
        const float* xOutFloat = reinterpret_cast<const float*>(xOutHostData.data());
        for (int64_t i = 0; i < 16 && i < xOutNumElem; i++) {
            LOG_PRINT("  x_out[%ld] = %f\n", i, xOutFloat[i]);
        }
    } else {
        const uint16_t* xOutHalf = reinterpret_cast<const uint16_t*>(xOutHostData.data());
        for (int64_t i = 0; i < 16 && i < xOutNumElem; i++) {
            LOG_PRINT("  x_out[%ld] = 0x%04X\n", i, xOutHalf[i]);
        }
    }

    // Save test metadata for golden comparison
    {
        FILE* fp = fopen("test_meta.txt", "w");
        if (fp) {
            fprintf(fp, "rows=%ld\n", numRows);
            fprintf(fp, "cols=%ld\n", numCols);
            fprintf(fp, "scale_num=%ld\n", scaleNum);
            fprintf(fp, "is_fp4=%d\n", isFp4 ? 1 : 0);
            fprintf(fp, "dst_type=%ld\n", dstType);
            fprintf(fp, "input_dtype=%s\n", inputDtypeStr);
            fprintf(fp, "quant_alg=%ld\n", quantAlg);
            fprintf(fp, "round_mode=%s\n", roundMode);
            fprintf(fp, "use_beta=%d\n", useBeta ? 1 : 0);
            fprintf(fp, "data_mode=%d\n", dataMode);
            // Aligned stride params (for golden script to read output bins correctly)
            fprintf(fp, "num_col_align=%ld\n", numColAlign_host);
            fprintf(fp, "y_ub_stride=%ld\n", yUbStride_host);
            fprintf(fp, "scale_ub_stride=%ld\n", scaleUbStride_host);
            fclose(fp);
            LOG_PRINT("\nSaved test_meta.txt\n");
        }
    }

    // -----------------------------------------------------------------------
    // 9. Release tensors
    // -----------------------------------------------------------------------
    aclDestroyTensor(x1Tensor);
    aclDestroyTensor(x2Tensor);
    aclDestroyTensor(gammaTensor);
    if (betaTensor) aclDestroyTensor(betaTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(mxscaleTensor);
    aclDestroyTensor(xOutTensor);

    // -----------------------------------------------------------------------
    // 10. Release device memory
    // -----------------------------------------------------------------------
    aclrtFree(x1DeviceAddr);
    aclrtFree(x2DeviceAddr);
    aclrtFree(gammaDeviceAddr);
    if (betaDeviceAddr) aclrtFree(betaDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(mxscaleDeviceAddr);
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
