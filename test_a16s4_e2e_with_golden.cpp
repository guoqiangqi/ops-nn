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
 * A16S4 INT4 end-to-end test with golden comparison
 * Tests both per-channel and per-group quantization
 */
#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <random>
#include <iomanip>
#include "acl/acl.h"
#include "aclnn_weight_quant_preprocess.h"
#include "aclnn_weight_quant_batch_matmul_nz.h"

#define CHECK_RET(cond, msg)                            \
    do {                                                \
        if (!(cond)) {                                  \
            std::cerr << "ERROR: " << msg << std::endl; \
            return 1;                                   \
        }                                               \
    } while (0)

#define CHECK_ACL(ret, msg)                                                      \
    do {                                                                         \
        if ((ret) != ACL_SUCCESS) {                                              \
            std::cerr << "ACL ERROR: " << msg << ", ret=" << (ret) << std::endl; \
            return 1;                                                            \
        }                                                                        \
    } while (0)

// Convert float to FP16
uint16_t float_to_fp16(float f)
{
    uint32_t x = *reinterpret_cast<uint32_t*>(&f);
    uint16_t h = ((x >> 16) & 0x8000) | ((((x & 0x7f800000) - 0x38000000) >> 13) & 0x7c00) | ((x >> 13) & 0x03ff);
    return h;
}

// Convert FP16 to float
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

// CPU Golden: dequantize INT4 weight to FP16
// weight shape is (K, N), stored in row-major order
void cpu_dequantize_weight(const std::vector<int8_t>& weight_int4, const std::vector<float>& scale,
                           std::vector<float>& weight_fp16, int64_t K, int64_t N, int64_t groupSize,
                           bool is_per_channel)
{
    weight_fp16.resize(K * N);

    if (is_per_channel) {
        // per-channel: scale shape = (N,)
        // weight shape is (K, N), stored in row-major order
        for (int64_t k = 0; k < K; k++) {
            for (int64_t n = 0; n < N; n++) {
                int64_t idx = k * N + n; // row-major: (K, N)
                int8_t w = weight_int4[idx];
                float s = scale[n];
                weight_fp16[idx] = static_cast<float>(w) * s; // output is (K, N)
            }
        }
    } else {
        // per-group: scale shape = (G, N), G = K / groupSize
        int64_t G = K / groupSize;
        for (int64_t k = 0; k < K; k++) {
            int64_t g = k / groupSize;
            for (int64_t n = 0; n < N; n++) {
                int64_t idx = k * N + n; // row-major: (K, N)
                int8_t w = weight_int4[idx];
                float s = scale[g * N + n];
                weight_fp16[idx] = static_cast<float>(w) * s; // output is (K, N)
            }
        }
    }
}

// CPU Golden: matrix multiplication (M, K) x (K, N) -> (M, N)
void cpu_matmul(const std::vector<float>& x, const std::vector<float>& weight, std::vector<float>& y, int64_t M,
                int64_t K, int64_t N)
{
    y.resize(M * N);
    for (int64_t m = 0; m < M; m++) {
        for (int64_t n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; k++) {
                sum += x[m * K + k] * weight[k * N + n];
            }
            y[m * N + n] = sum;
        }
    }
}

// Compare two FP16 arrays
bool compare_arrays(const std::vector<float>& golden, const std::vector<float>& actual, float rtol = 1e-3f,
                    float atol = 1e-3f)
{
    if (golden.size() != actual.size()) {
        std::cerr << "Size mismatch: " << golden.size() << " vs " << actual.size() << std::endl;
        return false;
    }

    int mismatch_count = 0;
    float max_diff = 0.0f;
    float max_rel_diff = 0.0f;

    for (size_t i = 0; i < golden.size(); i++) {
        float diff = std::abs(golden[i] - actual[i]);
        float rel_diff = diff / (std::abs(golden[i]) + 1e-8f);

        max_diff = std::max(max_diff, diff);
        max_rel_diff = std::max(max_rel_diff, rel_diff);

        if (diff > atol && rel_diff > rtol) {
            if (mismatch_count < 10) {
                std::cerr << "Mismatch at [" << i << "]: golden=" << golden[i] << ", actual=" << actual[i]
                          << ", diff=" << diff << ", rel_diff=" << rel_diff << std::endl;
            }
            mismatch_count++;
        }
    }

    std::cout << "Max abs diff: " << max_diff << std::endl;
    std::cout << "Max rel diff: " << max_rel_diff << std::endl;
    std::cout << "Mismatch count: " << mismatch_count << " / " << golden.size() << std::endl;

    return mismatch_count == 0;
}

int test_per_channel(int64_t M, int64_t K, int64_t N)
{
    std::cout << "\n========== Test Per-Channel ==========" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    // Generate random data (disabled for all-1 test)
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> int4_dist(-8, 7);
    std::uniform_real_distribution<float> fp16_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.5f, 2.0f);

    // Generate weight (INT4, random values in [-8, 7])
    std::vector<int8_t> weight_int4_packed(K * N / 2); // packed: 2 INT4 per byte
    std::vector<int8_t> weight_int4_unpacked(K * N);   // unpacked for CPU golden
    for (int64_t i = 0; i < K * N; i++) {
        weight_int4_unpacked[i] = static_cast<int8_t>(int4_dist(rng));
    }
    for (int64_t i = 0; i < K * N; i += 2) {
        int8_t val1 = weight_int4_unpacked[i];
        int8_t val2 = weight_int4_unpacked[i + 1];
        // Pack 2 INT4 values per byte: low 4 bits = val1 (even index), high 4 bits = val2 (odd index)
        uint8_t uval1 = static_cast<uint8_t>(val1 & 0x0F);
        uint8_t uval2 = static_cast<uint8_t>(val2 & 0x0F);
        weight_int4_packed[i / 2] = static_cast<int8_t>((uval2 << 4) | uval1);
    }

    // Generate scale (per-channel, random from FP16-exact values)
    const float scale_choices[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    std::uniform_int_distribution<int> scale_pick(0, 3);
    std::vector<uint16_t> scale(N);
    std::vector<float> scale_fp32(N);
    for (int64_t i = 0; i < N; i++) {
        scale[i] = float_to_fp16(scale_choices[scale_pick(rng)]);
        scale_fp32[i] = fp16_to_float(scale[i]); // golden uses the exact FP16 value seen by NPU
    }

    // Generate x (FP16, random from {-1, -0.5, 0.5, 1}, all exact in FP16)
    const float x_choices[4] = {-1.0f, -0.5f, 0.5f, 1.0f};
    std::uniform_int_distribution<int> x_pick(0, 3);
    std::vector<uint16_t> x(M * K);
    std::vector<float> x_fp32(M * K);
    for (int64_t i = 0; i < M * K; i++) {
        x[i] = float_to_fp16(x_choices[x_pick(rng)]);
        x_fp32[i] = fp16_to_float(x[i]); // golden uses the exact FP16 value seen by NPU
    }

    // CPU Golden
    std::vector<float> weight_dequant;
    cpu_dequantize_weight(weight_int4_unpacked, scale_fp32, weight_dequant, K, N, 0, true);

    std::vector<float> y_golden;
    cpu_matmul(x_fp32, weight_dequant, y_golden, M, K, N);

    // ACL test
    aclDataType xDtype = ACL_FLOAT16;
    aclDataType weightDtype = ACL_INT4;
    aclDataType scaleDtype = ACL_FLOAT16;
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;
    int64_t kGroupSize = 0;
    int antiquantGroupSize = 0;

    // Allocate device memory
    void *xDevice = nullptr, *weightDevice = nullptr, *scaleDevice = nullptr;
    void *outWeightDevice = nullptr, *outScaleDevice = nullptr;
    void *yDevice = nullptr, *workspace = nullptr;

    CHECK_ACL(aclrtMalloc(&xDevice, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHECK_ACL(aclrtMalloc(&weightDevice, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight"); // shape is (K, N)
    CHECK_ACL(aclrtMalloc(&scaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");

    int64_t outK = (K + 15) / 16;
    int64_t outN = (N + 15) / 16;
    // For INT4 NZ format, storage shape should be {N/16, K/16, 16, 16}
    // Each element is 4 bits, so total bytes = elements / 2
    int64_t outWeightBytes = outK * outN * 16 * 16 / 2;
    CHECK_ACL(aclrtMalloc(&outWeightDevice, outWeightBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&outScaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");
    CHECK_ACL(aclrtMalloc(&yDevice, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    // Copy data to device
    CHECK_ACL(aclrtMemcpy(xDevice, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    CHECK_ACL(aclrtMemcpy(weightDevice, K * N / 2, weight_int4_packed.data(), K * N / 2, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight"); // packed INT4
    CHECK_ACL(aclrtMemcpy(scaleDevice, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    // 验证scale拷贝是否正确
    std::vector<uint16_t> scale_verify(N);
    CHECK_ACL(aclrtMemcpy(scale_verify.data(), N * 2, scaleDevice, N * 2, ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy scale_verify");
    std::cout << "scale on device first 8 values: ";
    for (int i = 0; i < 8; i++) {
        std::cout << fp16_to_float(scale_verify[i]) << " ";
    }
    std::cout << std::endl;

    // 打印输入数据
    std::cout << "\n=== Input Data ===" << std::endl;
    std::cout << "weight_int4_packed first 8 bytes: ";
    for (int i = 0; i < 8; i++) {
        std::cout << std::hex << (int)(uint8_t)weight_int4_packed[i] << " ";
    }
    std::cout << std::dec << std::endl;
    std::cout << "weight_int4_unpacked first 16 values: ";
    for (int i = 0; i < 16; i++) {
        std::cout << (int)weight_int4_unpacked[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "scale first 8 values: ";
    for (int i = 0; i < 8; i++) {
        std::cout << fp16_to_float(scale[i]) << " ";
    }
    std::cout << std::endl;

    // Create tensors
    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), xDtype, xStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, xDevice);

    std::vector<int64_t> weightShape = {K, N};        // weight shape should be (K, N) for non-transposed
    std::vector<int64_t> weightStride = {N, 1};       // row-major (non-transposed)
    std::vector<int64_t> weightStorageShape = {K, N}; // INT4 dtype: runtime auto-calculates physical size
    aclTensor* weightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), weightDtype, weightStride.data(),
                                              0, ACL_FORMAT_ND, weightStorageShape.data(), weightStorageShape.size(),
                                              weightDevice);

    std::vector<int64_t> scaleShape = {N};
    std::vector<int64_t> scaleStride = {1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), scaleDtype, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDevice);

    std::cout << "\n=== Tensor Creation ===" << std::endl;
    std::cout << "scaleShape: [" << scaleShape[0] << "]" << std::endl;
    std::cout << "scaleStride: [" << scaleStride[0] << "]" << std::endl;
    std::cout << "scaleDtype: " << scaleDtype << " (ACL_FLOAT16=" << ACL_FLOAT16 << ")" << std::endl;

    std::vector<int64_t> outWeightViewShape = {K, N};
    int64_t outK_blocks = (K + 15) / 16;
    int64_t outN_blocks = (N + 15) / 16;
    std::vector<int64_t> outWeightStorageShape = {outN_blocks, outK_blocks, 16, 16};
    std::vector<int64_t> outWeightViewStride = {N, 1};
    aclTensor* outWeightTensor = aclCreateTensor(
        outWeightViewShape.data(), outWeightViewShape.size(), weightDtype, outWeightViewStride.data(), 0,
        ACL_FORMAT_FRACTAL_NZ_C0_16, outWeightStorageShape.data(), outWeightStorageShape.size(), outWeightDevice);

    aclTensor* outScaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), scaleDtype, scaleStride.data(), 0,
                                                ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), outScaleDevice);

    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), xDtype, yStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, yDevice);

    // Preprocess
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    std::cout << "\n=== Calling preprocess GetWorkspaceSize ===" << std::endl;
    std::cout << "weightDtype: " << weightDtype << " (ACL_INT4=" << ACL_INT4 << ")" << std::endl;
    std::cout << "xDtype: " << xDtype << " (ACL_FLOAT16=" << ACL_FLOAT16 << ")" << std::endl;
    std::cout << "xScaleDtype: " << xScaleDtype << " (ACL_DT_UNDEFINED=" << ACL_DT_UNDEFINED << ")" << std::endl;
    std::cout << "kGroupSize: " << kGroupSize << std::endl;
    std::cout << "weightShape: [" << weightShape[0] << ", " << weightShape[1] << "]" << std::endl;
    std::cout << "weightStorageShape: [" << weightStorageShape[0] << ", " << weightStorageShape[1] << "]" << std::endl;
    std::cout << "scaleShape: [" << scaleShape[0] << "]" << std::endl;
    std::cout << "outWeightViewShape: [" << outWeightViewShape[0] << ", " << outWeightViewShape[1] << "]" << std::endl;
    std::cout << "outWeightStorageShape: [" << outWeightStorageShape[0] << ", " << outWeightStorageShape[1] << ", "
              << outWeightStorageShape[2] << ", " << outWeightStorageShape[3] << "]" << std::endl;
    std::cout << "outWeight format: " << ACL_FORMAT_FRACTAL_NZ_C0_16 << std::endl;
    std::cout << "weightTensor: " << weightTensor << std::endl;
    std::cout << "scaleTensor: " << scaleTensor << std::endl;
    std::cout << "outWeightTensor: " << outWeightTensor << std::endl;
    std::cout << "outScaleTensor: " << outScaleTensor << std::endl;

    // 清零outScaleDevice
    std::vector<uint16_t> zero_scale(N, 0);
    CHECK_ACL(aclrtMemcpy(outScaleDevice, N * 2, zero_scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE),
              "memset outScale");

    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weightTensor, scaleTensor, nullptr, nullptr, xDtype,
                                                          xScaleDtype, kGroupSize, outWeightTensor, outScaleTensor,
                                                          nullptr, nullptr, &workspaceSize, &executor);
    std::cout << "preprocess GetWorkspaceSize returned: " << ret << std::endl;
    CHECK_ACL(ret, "preprocess GetWorkspaceSize");

    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }

    std::cout << "DEBUG: workspaceSize=" << workspaceSize << std::endl;
    std::cout << "DEBUG: executor=" << executor << std::endl;

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream), "create stream");
    std::cout << "DEBUG: Calling preprocess..." << std::endl;
    auto preprocess_ret = aclnnWeightQuantPreprocess(workspace, workspaceSize, executor, stream);
    std::cout << "DEBUG: preprocess returned: " << preprocess_ret << std::endl;
    CHECK_ACL(preprocess_ret, "preprocess");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync preprocess");
    std::cout << "DEBUG: preprocess completed" << std::endl;

    // 只检查preprocess的outWeight输出
    std::cout << "\n=== Preprocess Output (Per-Channel) ===" << std::endl;

    // 先验证输入weight数据
    std::vector<int8_t> weight_verify(K * N / 2);
    CHECK_ACL(aclrtMemcpy(weight_verify.data(), K * N / 2, weightDevice, K * N / 2, ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy weight_verify");
    std::cout << "Input weight first 64 bytes: ";
    for (int i = 0; i < 64; i++) {
        std::cout << std::hex << (int)(uint8_t)weight_verify[i] << " ";
    }
    std::cout << std::dec << std::endl;

    std::vector<int8_t> outWeight_host(outWeightBytes);
    CHECK_ACL(
        aclrtMemcpy(outWeight_host.data(), outWeightBytes, outWeightDevice, outWeightBytes, ACL_MEMCPY_DEVICE_TO_HOST),
        "memcpy outWeight");

    // 打印完整的NZ格式数据
    std::cout << "outWeight total size: " << outWeightBytes << " bytes" << std::endl;
    std::cout << "outK=" << outK << ", outN=" << outN << std::endl;

    // 打印前4个NZ块（每个块128字节，因为INT4是4-bit）
    int64_t blockBytes = 16 * 16 / 2; // 128 bytes per block for INT4
    for (int block = 0; block < 4; block++) {
        std::cout << "\nNZ block " << block << " (bytes " << (block * blockBytes) << "-"
                  << ((block + 1) * blockBytes - 1) << "):" << std::endl;
        for (int i = 0; i < blockBytes; i++) {
            std::cout << std::hex << (int)(uint8_t)outWeight_host[block * blockBytes + i] << " ";
            if ((i + 1) % 16 == 0)
                std::cout << std::endl;
        }
    }
    std::cout << std::dec << std::endl;

    // 统计非零字节数
    int nonzero_count = 0;
    for (int i = 0; i < outWeightBytes; i++) {
        if (outWeight_host[i] != 0)
            nonzero_count++;
    }
    std::cout << "Non-zero bytes: " << nonzero_count << " / " << outWeightBytes << std::endl;

    std::cout << "✓ Per-Channel preprocess completed" << std::endl;

    // wqbmmNz: antiquantScale needs shape {1, N}
    std::vector<int64_t> antiScaleShape = {1, N};
    std::vector<int64_t> antiScaleStride = {N, 1};
    aclTensor* antiScaleTensor = aclCreateTensor(antiScaleShape.data(), antiScaleShape.size(), scaleDtype,
                                                 antiScaleStride.data(), 0, ACL_FORMAT_ND, nullptr, 0, outScaleDevice);

    workspaceSize = 0;
    executor = nullptr;
    auto wqbmm_ret = aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(xTensor, outWeightTensor, antiScaleTensor, nullptr,
                                                                   nullptr, nullptr, nullptr, antiquantGroupSize,
                                                                   yTensor, &workspaceSize, &executor);
    std::cout << "wqbmmNz GetWorkspaceSize returned: " << wqbmm_ret << std::endl;
    std::cout << "wqbmmNz workspaceSize=" << workspaceSize << std::endl;
    std::cout << "wqbmmNz executor=" << executor << std::endl;
    CHECK_ACL(wqbmm_ret, "wqbmmNz GetWorkspaceSize");

    if (workspaceSize > 0) {
        if (workspace)
            aclrtFree(workspace);
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace for wqbmmNz");
    }

    CHECK_ACL(aclnnWeightQuantBatchMatmulNz(workspace, workspaceSize, executor, stream), "wqbmmNz");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync wqbmmNz");

    // Copy result back (FP16)
    std::vector<uint16_t> y_actual_fp16(M * N);
    CHECK_ACL(aclrtMemcpy(y_actual_fp16.data(), M * N * 2, yDevice, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy y");

    // Convert FP16 to float
    std::vector<float> y_actual(M * N);
    for (int64_t i = 0; i < M * N; i++) {
        y_actual[i] = fp16_to_float(y_actual_fp16[i]);
    }

    // Compare
    std::cout << "\nComparing with golden..." << std::endl;
    std::cout << "First 16 golden values: ";
    for (int i = 0; i < 16; i++)
        std::cout << y_golden[i] << " ";
    std::cout << std::endl;
    std::cout << "First 16 actual values: ";
    for (int i = 0; i < 16; i++)
        std::cout << y_actual[i] << " ";
    std::cout << std::endl;
    std::cout << "y shape: M=" << M << ", N=" << N << std::endl;
    // Print first 4 rows x first 8 cols
    for (int m = 0; m < 4; m++) {
        std::cout << "  row " << m << " golden: ";
        for (int n = 0; n < 8; n++)
            std::cout << y_golden[m * N + n] << " ";
        std::cout << std::endl;
        std::cout << "  row " << m << " actual: ";
        for (int n = 0; n < 8; n++)
            std::cout << y_actual[m * N + n] << " ";
        std::cout << std::endl;
    }
    bool pass = compare_arrays(y_golden, y_actual, 1e-2f, 1e-2f);

    // Cleanup
    aclDestroyTensor(xTensor);
    aclDestroyTensor(weightTensor);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(outWeightTensor);
    aclDestroyTensor(outScaleTensor);
    aclDestroyTensor(antiScaleTensor);
    aclDestroyTensor(yTensor);
    if (workspace)
        aclrtFree(workspace);
    aclrtFree(xDevice);
    aclrtFree(weightDevice);
    aclrtFree(scaleDevice);
    aclrtFree(outWeightDevice);
    aclrtFree(outScaleDevice);
    aclrtFree(yDevice);
    aclrtDestroyStream(stream);

    if (pass) {
        std::cout << "✓ Per-Channel test PASSED" << std::endl;
        return 0;
    } else {
        std::cerr << "✗ Per-Channel test FAILED" << std::endl;
        return 1;
    }
}

int test_per_group(int64_t M, int64_t K, int64_t N, int64_t groupSize)
{
    std::cout << "\n========== Test Per-Group ==========" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << ", groupSize=" << groupSize << std::endl;

    CHECK_RET(K % groupSize == 0, "K must be divisible by groupSize");

    int64_t G = K / groupSize;

    // Generate random data
    std::mt19937 rng(123);
    std::uniform_int_distribution<int> int4_dist(-8, 7);
    std::uniform_real_distribution<float> fp16_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.5f, 2.0f);

    // Generate weight (INT4, packed 2 per byte, shape = (K, N))
    std::vector<int8_t> weight_int4_packed(K * N / 2); // packed: 2 INT4 per byte
    std::vector<int8_t> weight_int4_unpacked(K * N);   // unpacked for CPU golden
    for (int64_t i = 0; i < K * N; i += 2) {
        int8_t val1 = static_cast<int8_t>(int4_dist(rng));
        int8_t val2 = static_cast<int8_t>(int4_dist(rng));
        weight_int4_unpacked[i] = val1;
        weight_int4_unpacked[i + 1] = val2;
        // Pack 2 INT4 values per byte: low 4 bits = val2, high 4 bits = val1
        // For INT4, we need to handle sign extension properly
        uint8_t uval1 = static_cast<uint8_t>(val1 & 0x0F);
        uint8_t uval2 = static_cast<uint8_t>(val2 & 0x0F);
        weight_int4_packed[i / 2] = static_cast<int8_t>((uval2 << 4) | uval1);
    }

    // Generate scale (per-group, shape = (G, N), FP16-exact values)
    const float scale_choices[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    std::uniform_int_distribution<int> scale_pick(0, 3);
    std::vector<float> scale_fp32(G * N);
    std::vector<uint16_t> scale(G * N);
    for (int64_t i = 0; i < G * N; i++) {
        scale[i] = float_to_fp16(scale_choices[scale_pick(rng)]);
        scale_fp32[i] = fp16_to_float(scale[i]); // golden uses the exact FP16 value seen by NPU
    }

    // Generate x (FP16-exact values)
    const float x_choices[4] = {-1.0f, -0.5f, 0.5f, 1.0f};
    std::uniform_int_distribution<int> x_pick(0, 3);
    std::vector<float> x_fp32(M * K);
    std::vector<uint16_t> x(M * K);
    for (int64_t i = 0; i < M * K; i++) {
        x[i] = float_to_fp16(x_choices[x_pick(rng)]);
        x_fp32[i] = fp16_to_float(x[i]); // golden uses the exact FP16 value seen by NPU
    }

    // CPU Golden
    std::vector<float> weight_dequant;
    cpu_dequantize_weight(weight_int4_unpacked, scale_fp32, weight_dequant, K, N, groupSize, false);

    std::vector<float> y_golden;
    cpu_matmul(x_fp32, weight_dequant, y_golden, M, K, N);

    // ACL test
    aclDataType xDtype = ACL_FLOAT16;
    aclDataType weightDtype = ACL_INT4;
    aclDataType scaleDtype = ACL_FLOAT16;
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;
    int antiquantGroupSize = groupSize;

    // Allocate device memory
    void *xDevice = nullptr, *weightDevice = nullptr, *scaleDevice = nullptr;
    void *outWeightDevice = nullptr, *outScaleDevice = nullptr;
    void *yDevice = nullptr, *workspace = nullptr;

    CHECK_ACL(aclrtMalloc(&xDevice, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHECK_ACL(aclrtMalloc(&weightDevice, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    CHECK_ACL(aclrtMalloc(&scaleDevice, G * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");

    int64_t outK = (K + 15) / 16;
    int64_t outN = (N + 15) / 16;
    CHECK_ACL(aclrtMalloc(&outWeightDevice, outK * outN * 16 * 16, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&outScaleDevice, G * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");
    CHECK_ACL(aclrtMalloc(&yDevice, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    // Copy data to device
    CHECK_ACL(aclrtMemcpy(xDevice, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    CHECK_ACL(aclrtMemcpy(weightDevice, K * N / 2, weight_int4_packed.data(), K * N / 2, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight");
    CHECK_ACL(aclrtMemcpy(scaleDevice, G * N * 2, scale.data(), G * N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    // Create tensors
    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), xDtype, xStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, xDevice);

    std::vector<int64_t> weightShape = {K, N};
    std::vector<int64_t> weightStride = {N, 1};       // row-major
    std::vector<int64_t> weightStorageShape = {K, N}; // INT4 dtype: runtime auto-calculates physical size
    aclTensor* weightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), weightDtype, weightStride.data(),
                                              0, ACL_FORMAT_ND, weightStorageShape.data(), weightStorageShape.size(),
                                              weightDevice);

    std::vector<int64_t> scaleShape = {G, N};
    std::vector<int64_t> scaleStride = {N, 1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), scaleDtype, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDevice);

    std::vector<int64_t> outWeightViewShape = {K, N};
    int64_t outK_blocks = (K + 15) / 16;
    int64_t outN_blocks = (N + 15) / 16;
    std::vector<int64_t> outWeightStorageShape = {outN_blocks, outK_blocks, 16, 16};
    aclTensor* outWeightTensor = aclCreateTensor(outWeightViewShape.data(), outWeightViewShape.size(), weightDtype,
                                                 nullptr, 0, ACL_FORMAT_FRACTAL_NZ_C0_16, outWeightStorageShape.data(),
                                                 outWeightStorageShape.size(), outWeightDevice);

    aclTensor* outScaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), scaleDtype, scaleStride.data(), 0,
                                                ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), outScaleDevice);

    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), xDtype, yStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, yDevice);

    // Preprocess
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACL(aclnnWeightQuantPreprocessGetWorkspaceSize(weightTensor, scaleTensor, nullptr, nullptr, xDtype,
                                                         xScaleDtype, groupSize, outWeightTensor, outScaleTensor,
                                                         nullptr, nullptr, &workspaceSize, &executor),
              "preprocess GetWorkspaceSize");

    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream), "create stream");
    CHECK_ACL(aclnnWeightQuantPreprocess(workspace, workspaceSize, executor, stream), "preprocess");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync preprocess");

    // wqbmmNz
    workspaceSize = 0;
    executor = nullptr;
    CHECK_ACL(aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(xTensor, outWeightTensor, outScaleTensor, nullptr, nullptr,
                                                            nullptr, nullptr, antiquantGroupSize, yTensor,
                                                            &workspaceSize, &executor),
              "wqbmmNz GetWorkspaceSize");

    if (workspaceSize > 0) {
        if (workspace)
            aclrtFree(workspace);
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace for wqbmmNz");
    }

    CHECK_ACL(aclnnWeightQuantBatchMatmulNz(workspace, workspaceSize, executor, stream), "wqbmmNz");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync wqbmmNz");

    // Copy result back (FP16)
    std::vector<uint16_t> y_actual_fp16(M * N);
    CHECK_ACL(aclrtMemcpy(y_actual_fp16.data(), M * N * 2, yDevice, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy y");

    // Convert FP16 to float
    std::vector<float> y_actual(M * N);
    for (int64_t i = 0; i < M * N; i++) {
        y_actual[i] = fp16_to_float(y_actual_fp16[i]);
    }

    // Compare
    std::cout << "\nComparing with golden..." << std::endl;
    bool pass = compare_arrays(y_golden, y_actual);

    // Cleanup
    aclDestroyTensor(xTensor);
    aclDestroyTensor(weightTensor);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(outWeightTensor);
    aclDestroyTensor(outScaleTensor);
    aclDestroyTensor(yTensor);
    if (workspace)
        aclrtFree(workspace);
    aclrtFree(xDevice);
    aclrtFree(weightDevice);
    aclrtFree(scaleDevice);
    aclrtFree(outWeightDevice);
    aclrtFree(outScaleDevice);
    aclrtFree(yDevice);
    aclrtDestroyStream(stream);

    if (pass) {
        std::cout << "✓ Per-Group test PASSED" << std::endl;
        return 0;
    } else {
        std::cerr << "✗ Per-Group test FAILED" << std::endl;
        return 1;
    }
}

int main()
{
    std::cout << "=== A16S4 INT4 End-to-End Test with Golden ===" << std::endl;

    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int ret = 0;

    // Test per-channel (multiple shapes)
    ret |= test_per_channel(16, 256, 128);
    ret |= test_per_channel(16, 512, 256);
    ret |= test_per_channel(32, 128, 64);
    ret |= test_per_channel(8, 1024, 512);

    // Test per-group with different group sizes
    ret |= test_per_group(16, 256, 128, 64);
    ret |= test_per_group(16, 256, 128, 32);
    ret |= test_per_group(16, 512, 256, 64);
    ret |= test_per_group(16, 1024, 256, 128);

    aclrtResetDevice(0);
    aclFinalize();

    if (ret == 0) {
        std::cout << "\n========== ALL TESTS PASSED ==========" << std::endl;
        return 0;
    } else {
        std::cerr << "\n========== SOME TESTS FAILED ==========" << std::endl;
        return 1;
    }
}
