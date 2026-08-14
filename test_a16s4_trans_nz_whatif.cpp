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
 * What-if 实验（一次性验证，非回归用例）：
 * A16S4 INT4 per-channel NZ 路径，若放开 CheckWeightNotTrans，
 * 转置 ND weight（逻辑 [K,N] strides [1,K]，物理 [N,K/2] 沿 K 打包）
 * 直接走非转置 ProcessWeightNonTransNd2Nz 喂 TransData，完整流程的真实结果是什么。
 *
 * 用法：需先将 registry 中 NZ per-channel 条目的 CheckWeightNotTrans 注释掉并重建 libopapi_math.so。
 * 对照组（非转置）应 bit-exact；实验组观察每一阶段的返回码与最终精度。
 */
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include "acl/acl.h"
#include "aclnn_weight_quant_preprocess.h"
#include "aclnn_weight_quant_batch_matmul_nz.h"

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

// 运行一条完整链路：preprocess -> wqbmmNz，返回各阶段返回码与精度，不中途 abort
int run_case(int64_t M, int64_t K, int64_t N, bool transposed)
{
    std::cout << "\n========== " << (transposed ? "实验组：转置 weight 直走 NZ" : "对照组：非转置")
              << " ==========" << std::endl;
    std::mt19937 rng(42); // 固定种子，两组逻辑数据完全一致
    std::uniform_int_distribution<int> int4_dist(-8, 7);

    std::vector<int8_t> w_unpacked(K * N);
    for (int64_t i = 0; i < K * N; i++) {
        w_unpacked[i] = static_cast<int8_t>(int4_dist(rng));
    }
    // 打包：非转置沿 N（低 nibble=偶数 n）；转置沿 K（物理 [N, K/2]，低 nibble=偶数 k）
    std::vector<uint8_t> w_packed(K * N / 2);
    if (!transposed) {
        for (int64_t k = 0; k < K; k++) {
            for (int64_t n = 0; n < N; n += 2) {
                w_packed[k * (N / 2) + n / 2] = (static_cast<uint8_t>(w_unpacked[k * N + n + 1] & 0xF) << 4) |
                                                static_cast<uint8_t>(w_unpacked[k * N + n] & 0xF);
            }
        }
    }
    if (transposed) {
        for (int64_t n = 0; n < N; n++) {
            for (int64_t j = 0; j < K / 2; j++) {
                w_packed[n * (K / 2) + j] = (static_cast<uint8_t>(w_unpacked[(2 * j + 1) * N + n] & 0xF) << 4) |
                                            static_cast<uint8_t>(w_unpacked[(2 * j) * N + n] & 0xF);
            }
        }
    }

    std::vector<uint16_t> scale(N);
    std::vector<float> scale_fp32(N);
    const float scale_choices[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    for (int64_t n = 0; n < N; n++) {
        scale[n] = float_to_fp16(scale_choices[n % 4]);
        scale_fp32[n] = fp16_to_float(scale[n]);
    }
    std::vector<uint16_t> x(M * K);
    std::vector<float> x_fp32(M * K);
    const float x_choices[4] = {-1.0f, -0.5f, 0.5f, 1.0f};
    for (int64_t i = 0; i < M * K; i++) {
        x[i] = float_to_fp16(x_choices[i % 4]);
        x_fp32[i] = fp16_to_float(x[i]);
    }

    // CPU golden：y = x @ (w * scale)
    std::vector<float> y_golden(M * N, 0.0f);
    for (int64_t m = 0; m < M; m++) {
        for (int64_t n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; k++) {
                sum += x_fp32[m * K + k] * static_cast<float>(w_unpacked[k * N + n]) * scale_fp32[n];
            }
            y_golden[m * N + n] = sum;
        }
    }

    void *xDev = nullptr, *wDev = nullptr, *scaleDev = nullptr, *outWDev = nullptr, *outSDev = nullptr, *yDev = nullptr,
         *ws = nullptr;
    aclrtMalloc(&xDev, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&wDev, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&scaleDev, N * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    int64_t outWBytes = (K / 16) * (N / 16) * 16 * 16 / 2;
    aclrtMalloc(&outWDev, outWBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&outSDev, N * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&yDev, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(xDev, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(wDev, K * N / 2, w_packed.data(), K * N / 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(scaleDev, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE);

    std::vector<int64_t> xShape = {M, K}, xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), 2, ACL_FLOAT16, xStride.data(), 0, ACL_FORMAT_ND, nullptr, 0,
                                         xDev);
    std::vector<int64_t> wShape = {K, N};
    std::vector<int64_t> wStride = transposed ? std::vector<int64_t>{1, K} : std::vector<int64_t>{N, 1};
    aclTensor* wTensor = aclCreateTensor(wShape.data(), 2, ACL_INT4, wStride.data(), 0, ACL_FORMAT_ND, wShape.data(), 2,
                                         wDev);
    std::vector<int64_t> sShape = {N}, sStride = {1};
    aclTensor* sTensor = aclCreateTensor(sShape.data(), 1, ACL_FLOAT16, sStride.data(), 0, ACL_FORMAT_ND, sShape.data(),
                                         1, scaleDev);
    std::vector<int64_t> outWView = {K, N}, outWStorage = {N / 16, K / 16, 16, 16}, outWStride = {N, 1};
    aclTensor* outWTensor = aclCreateTensor(outWView.data(), 2, ACL_INT4, outWStride.data(), 0,
                                            ACL_FORMAT_FRACTAL_NZ_C0_16, outWStorage.data(), 4, outWDev);
    aclTensor* outSTensor = aclCreateTensor(sShape.data(), 1, ACL_FLOAT16, sStride.data(), 0, ACL_FORMAT_ND,
                                            sShape.data(), 1, outSDev);
    std::vector<int64_t> yShape = {M, N}, yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), 2, ACL_FLOAT16, yStride.data(), 0, ACL_FORMAT_ND, nullptr, 0,
                                         yDev);

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(wTensor, sTensor, nullptr, nullptr, ACL_FLOAT16,
                                                          ACL_DT_UNDEFINED, 0, outWTensor, outSTensor, nullptr, nullptr,
                                                          &wsSize, &executor);
    std::cout << "[阶段1] preprocess GetWorkspaceSize ret=" << ret << std::endl;
    if (ret != ACL_SUCCESS) {
        std::cout << "-> 在 preprocess 参数校验阶段被拒绝（不进入转换）" << std::endl;
        return 1;
    }
    if (wsSize > 0) {
        aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    ret = aclnnWeightQuantPreprocess(ws, wsSize, executor, stream);
    aclrtSynchronizeStream(stream);
    std::cout << "[阶段2] preprocess 执行 ret=" << ret << std::endl;
    if (ret != ACL_SUCCESS) {
        std::cout << "-> 在 preprocess 执行阶段失败" << std::endl;
        return 2;
    }

    // 转 NZ 后的字节与逻辑数据的对应性（抽样：打印前 32 字节）
    std::vector<uint8_t> outW(outWBytes);
    aclrtMemcpy(outW.data(), outWBytes, outWDev, outWBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << "[阶段2] outWeight NZ 前 16 字节(hex): ";
    for (int i = 0; i < 16; i++) {
        printf("%02x ", outW[i]);
    }
    std::cout << std::endl;

    std::vector<int64_t> antiShape = {1, N}, antiStride = {N, 1};
    aclTensor* antiSTensor = aclCreateTensor(antiShape.data(), 2, ACL_FLOAT16, antiStride.data(), 0, ACL_FORMAT_ND,
                                             nullptr, 0, outSDev);
    wsSize = 0;
    executor = nullptr;
    ret = aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(xTensor, outWTensor, antiSTensor, nullptr, nullptr, nullptr,
                                                        nullptr, 0, yTensor, &wsSize, &executor);
    std::cout << "[阶段3] wqbmmNz GetWorkspaceSize ret=" << ret << std::endl;
    if (ret != ACL_SUCCESS) {
        std::cout << "-> 在 wqbmm 参数校验阶段被拒绝" << std::endl;
        return 3;
    }
    if (ws)
        aclrtFree(ws);
    ws = nullptr;
    if (wsSize > 0) {
        aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    ret = aclnnWeightQuantBatchMatmulNz(ws, wsSize, executor, stream);
    aclrtSynchronizeStream(stream);
    std::cout << "[阶段4] wqbmmNz 执行 ret=" << ret << std::endl;
    if (ret != ACL_SUCCESS) {
        std::cout << "-> 在 wqbmm 执行阶段失败" << std::endl;
        return 4;
    }

    std::vector<uint16_t> y_fp16(M * N);
    aclrtMemcpy(y_fp16.data(), M * N * 2, yDev, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST);
    int mismatch = 0;
    float maxDiff = 0;
    for (int64_t i = 0; i < M * N; i++) {
        float diff = std::abs(y_golden[i] - fp16_to_float(y_fp16[i]));
        maxDiff = std::max(maxDiff, diff);
        if (diff > 1e-2f) {
            mismatch++;
        }
    }
    std::cout << "[结果] 与 CPU golden 对比: mismatch=" << mismatch << "/" << M * N << ", max diff=" << maxDiff
              << std::endl;
    std::cout << "golden[0,:4]: " << y_golden[0] << " " << y_golden[1] << " " << y_golden[2] << " " << y_golden[3]
              << std::endl;
    std::cout << "actual[0,:4]: " << fp16_to_float(y_fp16[0]) << " " << fp16_to_float(y_fp16[1]) << " "
              << fp16_to_float(y_fp16[2]) << " " << fp16_to_float(y_fp16[3]) << std::endl;

    aclDestroyTensor(xTensor);
    aclDestroyTensor(wTensor);
    aclDestroyTensor(sTensor);
    aclDestroyTensor(outWTensor);
    aclDestroyTensor(outSTensor);
    aclDestroyTensor(antiSTensor);
    aclDestroyTensor(yTensor);
    aclrtFree(xDev);
    aclrtFree(wDev);
    aclrtFree(scaleDev);
    aclrtFree(outWDev);
    aclrtFree(outSDev);
    aclrtFree(yDev);
    if (ws)
        aclrtFree(ws);
    aclrtDestroyStream(stream);
    return (mismatch == 0) ? 0 : 100;
}

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    int64_t M = 16, K = 256, N = 128;

    int retControl = run_case(M, K, N, false);
    int retWhatif = run_case(M, K, N, true);

    std::cout << "\n========== 汇总 ==========" << std::endl;
    std::cout << "对照组(非转置): " << (retControl == 0 ? "PASS(bit-exact)" : "code=" + std::to_string(retControl))
              << std::endl;
    std::cout << "实验组(转置直走NZ): code=" << retWhatif
              << " (1=preprocess校验拒绝, 2=preprocess执行失败, 3=wqbmm校验拒绝, 4=wqbmm执行失败, "
                 "100=全链路成功但数值错误, 0=全链路成功且bit-exact)"
              << std::endl;
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
