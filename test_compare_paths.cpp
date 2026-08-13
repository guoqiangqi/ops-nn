/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Compare INT32 packed vs pure INT4 paths for A16S4 INT4 NZ
 * Build same original weight, print tensor properties before wqbmmv2 NZ
 */

#include <iostream>
#include <fstream>
#include <memory>
#include <vector>
#include <cstring>
#include <cmath>
#include <random>
#include "acl/acl.h"
#include "aclnn/opdev/common_types.h"
#include "aclnnop/aclnn_weight_quant_batch_matmul_nz.h"
#include "aclnn_weight_quant_preprocess.h"

#define CHECK_ACL(ret, msg)                                                      \
    do {                                                                         \
        if ((ret) != ACL_SUCCESS) {                                              \
            std::cerr << "ACL ERROR: " << msg << ", ret=" << (ret) << std::endl; \
            return 1;                                                            \
        }                                                                        \
    } while (0)

extern "C" aclnnStatus aclnnConvertWeightToINT4PackGetWorkspaceSize(const aclTensor* weight,
                                                                    const aclTensor* weightInt4Pack,
                                                                    uint64_t* workspaceSize, aclOpExecutor** executor);
extern "C" aclnnStatus aclnnConvertWeightToINT4Pack(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                    aclrtStream stream);

uint16_t float_to_fp16(float f)
{
    uint32_t x = *reinterpret_cast<uint32_t*>(&f);
    uint16_t h = ((x >> 16) & 0x8000) | ((((x & 0x7f800000) - 0x38000000) >> 13) & 0x7c00) | ((x >> 13) & 0x03ff);
    return h;
}

float fp16_to_float(uint16_t h)
{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exponent = (h & 0x7c00) >> 10;
    uint32_t mantissa = (h & 0x03ff);
    if (exponent == 0) {
        if (mantissa == 0) {
            uint32_t result = sign;
            return *reinterpret_cast<float*>(&result);
        }
        exponent = 1;
    }
    uint32_t result = sign | ((exponent + 112) << 23) | (mantissa << 13);
    return *reinterpret_cast<float*>(&result);
}

int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
int64_t CeilAlign(int64_t a, int64_t b) { return (a + b - 1) / b * b; }

void PrintTensorInfo(const char* name, const aclTensor* tensor)
{
    std::cout << "\n=== " << name << " ===" << std::endl;

    auto viewShape = tensor->GetViewShape();
    std::cout << "  ViewShape: [";
    for (size_t i = 0; i < viewShape.GetDimNum(); i++) {
        std::cout << viewShape.GetDim(i) << (i + 1 < viewShape.GetDimNum() ? ", " : "");
    }
    std::cout << "]" << std::endl;

    auto viewStrides = tensor->GetViewStrides();
    std::cout << "  ViewStrides: [";
    for (size_t i = 0; i < viewStrides.size(); i++) {
        std::cout << viewStrides[i] << (i + 1 < viewStrides.size() ? ", " : "");
    }
    std::cout << "]" << std::endl;

    auto storageShape = tensor->GetStorageShape();
    std::cout << "  StorageShape: [";
    for (size_t i = 0; i < storageShape.GetDimNum(); i++) {
        std::cout << storageShape.GetDim(i) << (i + 1 < storageShape.GetDimNum() ? ", " : "");
    }
    std::cout << "]" << std::endl;

    std::cout << "  ViewFormat: " << static_cast<int>(tensor->GetViewFormat()) << std::endl;
    std::cout << "  StorageFormat: " << static_cast<int>(tensor->GetStorageFormat()) << std::endl;
    std::cout << "  DataType: " << static_cast<int>(tensor->GetDataType()) << std::endl;
    std::cout << "  ViewOffset: " << tensor->GetViewOffset() << std::endl;
}

int main()
{
    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int64_t M = 16, K = 256, N = 128;
    int antiquantGroupSize = 0; // per-channel

    std::cout << "=== Comparison Test: INT32 Packed vs Pure INT4 ===" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    // ========== Common: Build same original weight data ==========
    // Random INT4 weight values in [-8, 7]
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> int4_dist(-8, 7);
    std::uniform_real_distribution<float> scale_dist(0.5f, 2.0f);
    std::uniform_real_distribution<float> mag_dist(0.5f, 1.0f);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    std::vector<int32_t> weight_int32(K * N);
    for (int64_t i = 0; i < K * N; i++) {
        weight_int32[i] = int4_dist(rng);
    }

    // Scale: random in [0.5, 2.0] (FP16)
    std::vector<uint16_t> scale(N);
    for (int64_t i = 0; i < N; i++) {
        scale[i] = float_to_fp16(scale_dist(rng));
    }

    // X: random magnitude in [0.5, 1.0] with random sign (avoid fp16-denormal
    // range because float_to_fp16 truncates and mishandles tiny values)
    std::vector<uint16_t> x(M * K);
    for (int64_t i = 0; i < M * K; i++) {
        float v = mag_dist(rng) * (sign_dist(rng) ? 1.0f : -1.0f);
        x[i] = float_to_fp16(v);
    }

    std::vector<float> yPath1(M * N, 0.0f);
    std::vector<float> yPath2(M * N, 0.0f);

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream), "create stream");

    // ========== PATH 1: INT32 Packed (via aclnnConvertWeightToINT4Pack) ==========
    std::cout << "\n\n========================================" << std::endl;
    std::cout << "PATH 1: INT32 Packed (via aclnnConvertWeightToINT4Pack)" << std::endl;
    std::cout << "========================================" << std::endl;

    // Create INT32 weight tensor [K, N]
    void* weightInt32Device = nullptr;
    CHECK_ACL(aclrtMalloc(&weightInt32Device, K * N * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight int32");
    CHECK_ACL(aclrtMemcpy(weightInt32Device, K * N * 4, weight_int32.data(), K * N * 4, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight int32");

    std::vector<int64_t> weightInt32Shape = {K, N};
    std::vector<int64_t> weightInt32Stride = {N, 1};
    aclTensor* weightInt32 = aclCreateTensor(weightInt32Shape.data(), weightInt32Shape.size(), ACL_INT32,
                                             weightInt32Stride.data(), 0, ACL_FORMAT_ND, weightInt32Shape.data(),
                                             weightInt32Shape.size(), weightInt32Device);

    // Create packed weight tensor [K, N/8], FORMAT_FRACTAL_NZ
    int64_t packedK = K;
    int64_t packedN = N / 8; // 8 INT4 values packed into one INT32
    std::vector<int64_t> weightPackedShape = {packedK, packedN};
    std::vector<int64_t> weightPackedStride = {packedN, 1};

    // NZ storage shape for INT32 packed: [CeilDiv(N/8, 2), CeilDiv(K, 16), 16, 2]
    std::vector<int64_t> weightPackedStorageShape = {CeilDiv(packedN, (int64_t)2), CeilDiv(packedK, (int64_t)16), 16,
                                                     2};

    int64_t packedSize = CeilAlign(packedN, (int64_t)2) * CeilAlign(packedK, (int64_t)16) * 16 * 2 * 4; // *4 for INT32
    void* weightPackedDevice = nullptr;
    CHECK_ACL(aclrtMalloc(&weightPackedDevice, packedSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight packed");

    aclTensor* weightPacked = aclCreateTensor(
        weightPackedShape.data(), weightPackedShape.size(), ACL_INT32, weightPackedStride.data(), 0,
        ACL_FORMAT_FRACTAL_NZ, weightPackedStorageShape.data(), weightPackedStorageShape.size(), weightPackedDevice);

    std::cout << "\n--- Before aclnnConvertWeightToINT4Pack ---" << std::endl;
    PrintTensorInfo("weightInt32 (input)", weightInt32);
    PrintTensorInfo("weightPacked (output)", weightPacked);

    // Convert
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnConvertWeightToINT4PackGetWorkspaceSize(weightInt32, weightPacked, &workspaceSize, &executor);
    CHECK_ACL(ret, "ConvertWeightToINT4Pack GetWorkspaceSize");

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }
    CHECK_ACL(aclnnConvertWeightToINT4Pack(workspace, workspaceSize, executor, stream), "ConvertWeightToINT4Pack");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync ConvertWeightToINT4Pack");

    // DUMP PATH1 weight buffer (first 16384 bytes = NZ data)
    {
        std::vector<int8_t> dump(16384);
        CHECK_ACL(aclrtMemcpy(dump.data(), 16384, weightPackedDevice, 16384, ACL_MEMCPY_DEVICE_TO_HOST), "dump path1");
        std::ofstream ofs("/tmp/path1_weight.bin", std::ios::binary);
        ofs.write(reinterpret_cast<char*>(dump.data()), 16384);
        ofs.close();
        std::cout << "DUMPED /tmp/path1_weight.bin" << std::endl;
    }

    std::cout << "\n--- After aclnnConvertWeightToINT4Pack ---" << std::endl;
    PrintTensorInfo("weightPacked (after conversion)", weightPacked);

    // Create x, scale, y tensors for wqbmmNz
    void* xDevice = nullptr;
    CHECK_ACL(aclrtMalloc(&xDevice, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHECK_ACL(aclrtMemcpy(xDevice, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");

    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), ACL_FLOAT16, xStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, xDevice);

    void* scaleDevice = nullptr;
    CHECK_ACL(aclrtMalloc(&scaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");
    CHECK_ACL(aclrtMemcpy(scaleDevice, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    std::vector<int64_t> scaleShape = {1, N};
    std::vector<int64_t> scaleStride = {N, 1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, nullptr, 0, scaleDevice);

    void* yDevice = nullptr;
    CHECK_ACL(aclrtMalloc(&yDevice, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), ACL_FLOAT16, yStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, yDevice);

    std::cout << "\n--- Before wqbmmNz (PATH 1) ---" << std::endl;
    PrintTensorInfo("x", xTensor);
    PrintTensorInfo("weightPacked (will be passed to wqbmmNz)", weightPacked);
    PrintTensorInfo("scale", scaleTensor);

    // Call wqbmmNz
    workspaceSize = 0;
    executor = nullptr;
    ret = aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(xTensor, weightPacked, scaleTensor, nullptr, nullptr, nullptr,
                                                        nullptr, antiquantGroupSize, yTensor, &workspaceSize,
                                                        &executor);
    std::cout << "\nwqbmmNz GetWorkspaceSize returned: " << ret << std::endl;
    if (ret == ACL_SUCCESS) {
        if (workspace)
            aclrtFree(workspace);
        workspace = nullptr;
        if (workspaceSize > 0) {
            CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
        }
        CHECK_ACL(aclnnWeightQuantBatchMatmulNz(workspace, workspaceSize, executor, stream), "wqbmmNz");
        CHECK_ACL(aclrtSynchronizeStream(stream), "sync wqbmmNz");

        std::vector<uint16_t> yResult(M * N);
        CHECK_ACL(aclrtMemcpy(yResult.data(), M * N * 2, yDevice, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy y");
        for (int64_t i = 0; i < M * N; i++) {
            yPath1[i] = fp16_to_float(yResult[i]);
        }
        std::cout << "PATH 1 done" << std::endl;
    }

    // ========== PATH 2: Pure INT4 (via weight_quant_preprocess) ==========
    std::cout << "\n\n========================================" << std::endl;
    std::cout << "PATH 2: Pure INT4 (via weight_quant_preprocess)" << std::endl;
    std::cout << "========================================" << std::endl;

    // Create INT4 weight tensor [K, N] — pack the same values as PATH 1's weight_int32
    std::vector<int8_t> weight_int4_packed(K * N / 2);
    for (int64_t idx = 0; idx < K * N; idx++) {
        int8_t val = static_cast<int8_t>(weight_int32[idx]);
        int64_t byteIdx = idx / 2;
        if (idx % 2 == 0) {
            weight_int4_packed[byteIdx] = (weight_int4_packed[byteIdx] & 0xF0) | (val & 0x0F);
        } else {
            weight_int4_packed[byteIdx] = (weight_int4_packed[byteIdx] & 0x0F) | ((val & 0x0F) << 4);
        }
    }

    void* weightInt4Device = nullptr;
    CHECK_ACL(aclrtMalloc(&weightInt4Device, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight int4");
    CHECK_ACL(aclrtMemcpy(weightInt4Device, K * N / 2, weight_int4_packed.data(), K * N / 2, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight int4");

    std::vector<int64_t> weightInt4Shape = {K, N};
    std::vector<int64_t> weightInt4Stride = {N, 1};
    std::vector<int64_t> weightInt4StorageShape = {K, N};
    aclTensor* weightInt4 = aclCreateTensor(weightInt4Shape.data(), weightInt4Shape.size(), ACL_INT4,
                                            weightInt4Stride.data(), 0, ACL_FORMAT_ND, weightInt4StorageShape.data(),
                                            weightInt4StorageShape.size(), weightInt4Device);

    // Create output weight tensor for preprocess: FORMAT_FRACTAL_NZ_C0_16
    int64_t outK = CeilDiv(K, (int64_t)16);
    int64_t outN = CeilDiv(N, (int64_t)16);
    std::vector<int64_t> outWeightViewShape = {K, N};
    std::vector<int64_t> outWeightStorageShape = {outN, outK, 16, 16}; // N-first
    std::vector<int64_t> outWeightViewStride = {N, 1};

    int64_t outWeightBytes = outK * outN * 16 * 16 / 2; // INT4: divide by 2
    void* outWeightDevice = nullptr;
    CHECK_ACL(aclrtMalloc(&outWeightDevice, outWeightBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");

    aclTensor* outWeightTensor = aclCreateTensor(
        outWeightViewShape.data(), outWeightViewShape.size(), ACL_INT4, outWeightViewStride.data(), 0,
        ACL_FORMAT_FRACTAL_NZ_C0_16, outWeightStorageShape.data(), outWeightStorageShape.size(), outWeightDevice);

    void* scaleDevice2 = nullptr;
    CHECK_ACL(aclrtMalloc(&scaleDevice2, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale2");
    CHECK_ACL(aclrtMemcpy(scaleDevice2, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale2");

    std::vector<int64_t> scaleShape1D = {N};
    std::vector<int64_t> scaleStride1D = {1};
    aclTensor* scaleTensor2 = aclCreateTensor(scaleShape1D.data(), scaleShape1D.size(), ACL_FLOAT16,
                                              scaleStride1D.data(), 0, ACL_FORMAT_ND, scaleShape1D.data(),
                                              scaleShape1D.size(), scaleDevice2);

    void* outScaleDevice = nullptr;
    CHECK_ACL(aclrtMalloc(&outScaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");
    aclTensor* outScaleTensor = aclCreateTensor(scaleShape1D.data(), scaleShape1D.size(), ACL_FLOAT16,
                                                scaleStride1D.data(), 0, ACL_FORMAT_ND, scaleShape1D.data(),
                                                scaleShape1D.size(), outScaleDevice);

    std::cout << "\n--- Before weight_quant_preprocess ---" << std::endl;
    PrintTensorInfo("weightInt4 (input)", weightInt4);
    PrintTensorInfo("outWeight (output)", outWeightTensor);

    // Call preprocess
    workspaceSize = 0;
    executor = nullptr;
    ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weightInt4, scaleTensor2, nullptr, nullptr, ACL_FLOAT16,
                                                     ACL_DT_UNDEFINED, 0, outWeightTensor, outScaleTensor, nullptr,
                                                     nullptr, &workspaceSize, &executor);
    CHECK_ACL(ret, "preprocess GetWorkspaceSize");

    if (workspace)
        aclrtFree(workspace);
    workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }
    CHECK_ACL(aclnnWeightQuantPreprocess(workspace, workspaceSize, executor, stream), "preprocess");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync preprocess");

    // DUMP PATH2 weight buffer
    {
        std::vector<int8_t> dump(outWeightBytes);
        CHECK_ACL(aclrtMemcpy(dump.data(), outWeightBytes, outWeightDevice, outWeightBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                  "dump path2");
        std::ofstream ofs("/tmp/path2_weight.bin", std::ios::binary);
        ofs.write(reinterpret_cast<char*>(dump.data()), outWeightBytes);
        ofs.close();
        std::cout << "DUMPED /tmp/path2_weight.bin (" << outWeightBytes << " bytes)" << std::endl;
    }
    // DUMP PATH2 outScale buffer
    {
        std::vector<uint16_t> sdump(N, 0xFFFF);
        CHECK_ACL(aclrtMemcpy(sdump.data(), N * 2, outScaleDevice, N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "dump scale");
        std::cout << "PATH2 outScale first 16: ";
        for (int i = 0; i < 16; i++)
            std::cout << fp16_to_float(sdump[i]) << " ";
        std::cout << std::endl;
        int nz = 0;
        for (int64_t i = 0; i < N; i++)
            if (sdump[i] != 0)
                nz++;
        std::cout << "PATH2 outScale non-zero count: " << nz << " / " << N << std::endl;
    }

    std::cout << "\n--- After weight_quant_preprocess ---" << std::endl;
    PrintTensorInfo("outWeight (after preprocess)", outWeightTensor);

    // Create x, scale, y for wqbmmNz (PATH 2)
    void* xDevice2 = nullptr;
    CHECK_ACL(aclrtMalloc(&xDevice2, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x2");
    CHECK_ACL(aclrtMemcpy(xDevice2, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x2");

    aclTensor* xTensor2 = aclCreateTensor(xShape.data(), xShape.size(), ACL_FLOAT16, xStride.data(), 0, ACL_FORMAT_ND,
                                          nullptr, 0, xDevice2);

    std::vector<int64_t> antiScaleShape = {1, N};
    std::vector<int64_t> antiScaleStride = {N, 1};
    aclTensor* antiScaleTensor2 = aclCreateTensor(antiScaleShape.data(), antiScaleShape.size(), ACL_FLOAT16,
                                                  antiScaleStride.data(), 0, ACL_FORMAT_ND, nullptr, 0, outScaleDevice);

    void* yDevice2 = nullptr;
    CHECK_ACL(aclrtMalloc(&yDevice2, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y2");
    aclTensor* yTensor2 = aclCreateTensor(yShape.data(), yShape.size(), ACL_FLOAT16, yStride.data(), 0, ACL_FORMAT_ND,
                                          nullptr, 0, yDevice2);

    std::cout << "\n--- Before wqbmmNz (PATH 2) ---" << std::endl;
    PrintTensorInfo("x", xTensor2);
    PrintTensorInfo("outWeight (will be passed to wqbmmNz)", outWeightTensor);
    PrintTensorInfo("antiScale", antiScaleTensor2);

    // Call wqbmmNz
    workspaceSize = 0;
    executor = nullptr;
    ret = aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(xTensor2, outWeightTensor, antiScaleTensor2, nullptr, nullptr,
                                                        nullptr, nullptr, antiquantGroupSize, yTensor2, &workspaceSize,
                                                        &executor);
    std::cout << "\nwqbmmNz GetWorkspaceSize returned: " << ret << std::endl;
    if (ret == ACL_SUCCESS) {
        if (workspace)
            aclrtFree(workspace);
        workspace = nullptr;
        if (workspaceSize > 0) {
            CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
        }
        CHECK_ACL(aclnnWeightQuantBatchMatmulNz(workspace, workspaceSize, executor, stream), "wqbmmNz");
        CHECK_ACL(aclrtSynchronizeStream(stream), "sync wqbmmNz");

        std::vector<uint16_t> yResult(M * N);
        CHECK_ACL(aclrtMemcpy(yResult.data(), M * N * 2, yDevice2, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy y");
        for (int64_t i = 0; i < M * N; i++) {
            yPath2[i] = fp16_to_float(yResult[i]);
        }
        std::cout << "PATH 2 done" << std::endl;
    }

    // ========== Compare PATH 1 vs PATH 2 ==========
    {
        int errors = 0;
        float maxDiff = 0.0f;
        for (int64_t i = 0; i < M * N; i++) {
            float diff = std::abs(yPath1[i] - yPath2[i]);
            maxDiff = std::max(maxDiff, diff);
            if (diff > 1e-3f) {
                if (errors < 10) {
                    std::cerr << "PATH1 vs PATH2 MISMATCH at [" << i << "]: path1=" << yPath1[i]
                              << ", path2=" << yPath2[i] << std::endl;
                }
                errors++;
            }
        }
        std::cout << "\nPATH1 vs PATH2: max abs diff = " << maxDiff << ", mismatches(>1e-3) = " << errors << " / "
                  << (M * N) << std::endl;
        std::cout << "FINAL RESULT: " << (errors == 0 ? "PASS" : "FAIL") << std::endl;
    }

    // ========== Summary ==========
    std::cout << "\n\n========================================" << std::endl;
    std::cout << "SUMMARY: Key Differences" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "PATH 1 (INT32 Packed):" << std::endl;
    std::cout << "  - weight dtype: INT32 -> INT4 (via PackedWeightPreProcess)" << std::endl;
    std::cout << "  - weight format: FORMAT_FRACTAL_NZ" << std::endl;
    std::cout << "  - weight storage shape: [8, 16, 16, 2] (INT32 packed)" << std::endl;
    std::cout << "  - after preprocess: storage shape [8, 16, 16, 16] (expanded by 8x)" << std::endl;

    std::cout << "\nPATH 2 (Pure INT4):" << std::endl;
    std::cout << "  - weight dtype: INT4" << std::endl;
    std::cout << "  - weight format: FORMAT_FRACTAL_NZ_C0_16" << std::endl;
    std::cout << "  - weight storage shape: [8, 16, 16, 16] (N-first)" << std::endl;
    std::cout << "  - after preprocess: storage shape [8, 16, 16, 16] (unchanged)" << std::endl;

    // Cleanup
    if (workspace)
        aclrtFree(workspace);
    aclrtFree(weightInt32Device);
    aclrtFree(weightPackedDevice);
    aclrtFree(weightInt4Device);
    aclrtFree(outWeightDevice);
    aclrtFree(xDevice);
    aclrtFree(xDevice2);
    aclrtFree(scaleDevice);
    aclrtFree(scaleDevice2);
    aclrtFree(outScaleDevice);
    aclrtFree(yDevice);
    aclrtFree(yDevice2);
    aclDestroyTensor(weightInt32);
    aclDestroyTensor(weightPacked);
    aclDestroyTensor(weightInt4);
    aclDestroyTensor(outWeightTensor);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(xTensor2);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(scaleTensor2);
    aclDestroyTensor(outScaleTensor);
    aclDestroyTensor(antiScaleTensor2);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(yTensor2);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
