/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * @file test_rms_norm_dynamic_mx_quant_precision.cpp
 * @brief Precision test for RmsNormDynamicMxQuant - reads input files, saves output files
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include "acl/acl.h"
#include "aclnnop/aclnn_rms_norm_dynamic_mx_quant.h"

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

bool SaveBinaryFile(const char* filename, const void* data, size_t bytes)
{
    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs) {
        LOG_PRINT("Failed to open %s for writing\n", filename);
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(data), bytes);
    ofs.close();
    LOG_PRINT("✓ Saved %s (%zu bytes)\n", filename, bytes);
    return true;
}

bool LoadBinaryFile(const char* filename, void* data, size_t bytes)
{
    std::ifstream ifs(filename, std::ios::binary);
    if (!ifs) {
        LOG_PRINT("Failed to open %s for reading\n", filename);
        return false;
    }
    ifs.read(reinterpret_cast<char*>(data), bytes);
    ifs.close();
    LOG_PRINT("✓ Loaded %s (%zu bytes)\n", filename, bytes);
    return true;
}

struct TestConfig {
    int64_t rows = 4;
    int64_t cols = 128;
    int64_t dstType = 40;  // 40=FP4_E2M1, 36=FP8_E4M3FN, 35=FP8_E5M2, 41=FP4_E1M2
    aclDataType inputDtype = ACL_BF16;
    int64_t quantAlg = 0;
    const char* roundMode = "rint";
    bool useBeta = false;
    bool useRstd = false;
    double epsilon = 1e-6;
};

bool LoadTestConfig(const char* metaFile, TestConfig& config)
{
    std::ifstream ifs(metaFile);
    if (!ifs) {
        LOG_PRINT("Warning: %s not found, using default config\n", metaFile);
        return true;
    }
    
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.find("rows=") == 0) config.rows = std::stoll(line.substr(5));
        else if (line.find("cols=") == 0) config.cols = std::stoll(line.substr(5));
        else if (line.find("dst_type=") == 0) config.dstType = std::stoll(line.substr(9));
        else if (line.find("input_dtype=") == 0) {
            std::string dtype = line.substr(12);
            if (dtype == "bf16") config.inputDtype = ACL_BF16;
            else if (dtype == "fp16") config.inputDtype = ACL_FLOAT16;
            else if (dtype == "fp32") config.inputDtype = ACL_FLOAT;
        }
        else if (line.find("quant_alg=") == 0) config.quantAlg = std::stoll(line.substr(10));
        else if (line.find("round_mode=") == 0) config.roundMode = line.substr(11).c_str();
        else if (line.find("use_beta=") == 0) config.useBeta = (std::stoi(line.substr(9)) == 1);
    }
    ifs.close();
    return true;
}

int RunPrecisionTest(const TestConfig& cfg)
{
    LOG_PRINT("\n========================================\n");
    LOG_PRINT("RmsNormDynamicMxQuant Precision Test\n");
    LOG_PRINT("Shape: [%ld, %ld], dst_type: %ld, input_dtype: %s\n",
              cfg.rows, cfg.cols, cfg.dstType,
              cfg.inputDtype == ACL_BF16 ? "bf16" : (cfg.inputDtype == ACL_FLOAT16 ? "fp16" : "fp32"));
    LOG_PRINT("----------------------------------------\n");

    // Calculate shapes
    int64_t scaleNum = (cfg.cols + 31) / 32;
    int64_t scaleDim = ((scaleNum + 1) / 2) * 2;
    
    // Determine output dtypes
    aclDataType yDtype;
    switch (cfg.dstType) {
        case 35: yDtype = ACL_FLOAT8_E5M2; break;
        case 36: yDtype = ACL_FLOAT8_E4M3FN; break;
        case 40: yDtype = ACL_FLOAT4_E2M1; break;
        case 41: yDtype = ACL_FLOAT4_E1M2; break;
        default: yDtype = ACL_FLOAT8_E4M3FN;
    }
    aclDataType mxscaleDtype = ACL_FLOAT8_E8M0;

    std::vector<int64_t> xShape = {cfg.rows, cfg.cols};
    std::vector<int64_t> gammaShape = {cfg.cols};
    std::vector<int64_t> yShape = {cfg.rows, cfg.cols};
    std::vector<int64_t> mxscaleShape = {cfg.rows, scaleDim};
    std::vector<int64_t> rstdShape = {cfg.rows};

    // Calculate sizes
    size_t xElemSize = (cfg.inputDtype == ACL_FLOAT) ? 4 : 2;
    size_t gammaElemSize = xElemSize;
    size_t yElemSize = (cfg.dstType == 40 || cfg.dstType == 41) ? 1 : 1; // FP4/FP8 packed
    size_t mxscaleElemSize = 1;
    size_t rstdElemSize = 4;

    size_t xBytes = GetShapeSize(xShape) * xElemSize;
    size_t gammaBytes = GetShapeSize(gammaShape) * gammaElemSize;
    size_t yBytes = GetShapeSize(yShape) * yElemSize;
    size_t mxscaleBytes = GetShapeSize(mxscaleShape) * mxscaleElemSize;
    size_t rstdBytes = GetShapeSize(rstdShape) * rstdElemSize;

    // Allocate host buffers
    std::vector<char> xHost(xBytes);
    std::vector<char> gammaHost(gammaBytes);
    std::vector<char> betaHost(cfg.useBeta ? gammaBytes : 0);
    std::vector<char> yHost(yBytes);
    std::vector<char> mxscaleHost(mxscaleBytes);
    std::vector<char> rstdHost(cfg.useRstd ? rstdBytes : 0);

    // Load input data from files - use appropriate dtype file
    std::string dtypeStr;
    if (cfg.inputDtype == ACL_FLOAT) {
        dtypeStr = "fp32";
    } else if (cfg.inputDtype == ACL_BF16) {
        dtypeStr = "bf16";
    } else {
        dtypeStr = "fp16";
    }
    
    std::string xFile = "input_x1_" + dtypeStr + ".bin";
    std::string gammaFile = "input_gamma_" + dtypeStr + ".bin";
    
    if (!LoadBinaryFile(xFile.c_str(), xHost.data(), xBytes)) {
        LOG_PRINT("Error: Cannot load input x1 data from %s (%zu bytes)\n", xFile.c_str(), xBytes);
        return -1;
    }
    
    if (!LoadBinaryFile(gammaFile.c_str(), gammaHost.data(), gammaBytes)) {
        LOG_PRINT("Error: Cannot load input gamma data from %s (%zu bytes)\n", gammaFile.c_str(), gammaBytes);
        return -1;
    }

    if (cfg.useBeta) {
        std::string betaFile = "input_beta_" + dtypeStr + ".bin";
        LoadBinaryFile(betaFile.c_str(), betaHost.data(), gammaBytes); // Optional
    }

    // Allocate device memory and copy input
    void *xDevice = nullptr, *gammaDevice = nullptr, *betaDevice = nullptr;
    void *yDevice = nullptr, *mxscaleDevice = nullptr, *rstdDevice = nullptr;
    
    aclrtMalloc(&xDevice, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&gammaDevice, gammaBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(xDevice, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(gammaDevice, gammaBytes, gammaHost.data(), gammaBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    
    if (cfg.useBeta) {
        aclrtMalloc(&betaDevice, gammaBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(betaDevice, gammaBytes, betaHost.data(), gammaBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    aclrtMalloc(&yDevice, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&mxscaleDevice, mxscaleBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (cfg.useRstd) {
        aclrtMalloc(&rstdDevice, rstdBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // Create tensors
    std::vector<int64_t> stridesX = {cfg.cols, 1};
    std::vector<int64_t> stridesGamma = {1};
    std::vector<int64_t> stridesY = {cfg.cols, 1};
    std::vector<int64_t> stridesMxscale = {scaleDim, 1};
    std::vector<int64_t> stridesRstd = {1};

    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), cfg.inputDtype,
                                         stridesX.data(), 0, ACL_FORMAT_ND, xShape.data(), xShape.size(), xDevice);
    aclTensor* gammaTensor = aclCreateTensor(gammaShape.data(), gammaShape.size(), cfg.inputDtype,
                                             stridesGamma.data(), 0, ACL_FORMAT_ND, gammaShape.data(), gammaShape.size(), gammaDevice);
    aclTensor* betaTensor = cfg.useBeta ? aclCreateTensor(gammaShape.data(), gammaShape.size(), cfg.inputDtype,
                                                           stridesGamma.data(), 0, ACL_FORMAT_ND, gammaShape.data(), gammaShape.size(), betaDevice) : nullptr;
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), yDtype,
                                         stridesY.data(), 0, ACL_FORMAT_ND, yShape.data(), yShape.size(), yDevice);
    aclTensor* mxscaleTensor = aclCreateTensor(mxscaleShape.data(), mxscaleShape.size(), mxscaleDtype,
                                               stridesMxscale.data(), 0, ACL_FORMAT_ND, mxscaleShape.data(), mxscaleShape.size(), mxscaleDevice);
    aclTensor* rstdTensor = cfg.useRstd ? aclCreateTensor(rstdShape.data(), rstdShape.size(), ACL_FLOAT,
                                                           stridesRstd.data(), 0, ACL_FORMAT_ND, rstdShape.data(), rstdShape.size(), rstdDevice) : nullptr;

    // Get workspace and execute
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    auto ret = aclnnRmsNormDynamicMxQuantGetWorkspaceSize(
        xTensor, gammaTensor, betaTensor, cfg.epsilon, cfg.dstType, cfg.quantAlg,
        const_cast<char*>(cfg.roundMode), yTensor, mxscaleTensor, rstdTensor,
        &workspaceSize, &executor);
    
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("❌ GetWorkspaceSize failed. ERROR: %d\n", ret);
        return -1;
    }
    LOG_PRINT("✓ workspaceSize = %lu\n", workspaceSize);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnRmsNormDynamicMxQuant(workspace, workspaceSize, executor, 0);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("❌ RmsNorm execution failed. ERROR: %d\n", ret);
        return -1;
    }
    
    ret = aclrtSynchronizeStream(0);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("❌ Stream sync failed. ERROR: %d\n", ret);
        return -1;
    }

    LOG_PRINT("✓ Operator execution completed successfully.\n");

    // Copy output from device to host
    aclrtMemcpy(yHost.data(), yBytes, yDevice, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(mxscaleHost.data(), mxscaleBytes, mxscaleDevice, mxscaleBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (cfg.useRstd) {
        aclrtMemcpy(rstdHost.data(), rstdBytes, rstdDevice, rstdBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    // Save output files
    SaveBinaryFile("output_y.bin", yHost.data(), yBytes);
    SaveBinaryFile("output_mxscale.bin", mxscaleHost.data(), mxscaleBytes);
    if (cfg.useRstd) {
        SaveBinaryFile("output_rstd.bin", rstdHost.data(), rstdBytes);
    }

    // Cleanup
    aclrtFree(xDevice);
    aclrtFree(gammaDevice);
    if (betaDevice) aclrtFree(betaDevice);
    aclrtFree(yDevice);
    aclrtFree(mxscaleDevice);
    if (rstdDevice) aclrtFree(rstdDevice);
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(gammaTensor);
    if (betaTensor) aclDestroyTensor(betaTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(mxscaleTensor);
    if (rstdTensor) aclDestroyTensor(rstdTensor);

    LOG_PRINT("✓ Test completed. Output files saved.\n");
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("\n");
    LOG_PRINT("╔════════════════════════════════════════════════════════════╗\n");
    LOG_PRINT("║   RmsNormDynamicMxQuant Precision Test                     ║\n");
    LOG_PRINT("║   Reads input files, runs operator, saves output files     ║\n");
    LOG_PRINT("╚════════════════════════════════════════════════════════════╝\n");

    // Load config from test_meta.txt
    TestConfig config;
    LoadTestConfig("test_meta.txt", config);

    // Run test
    ret = RunPrecisionTest(config);
    
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return ret;
}
