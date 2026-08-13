/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include "acl/acl.h"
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

// 将 int8_t 值（-8 到 7）打包为 INT4 格式
void packInt4Data(const std::vector<int8_t>& unpacked, std::vector<uint8_t>& packed)
{
    packed.resize((unpacked.size() + 1) / 2);
    for (size_t i = 0; i < unpacked.size(); i += 2) {
        uint8_t low = static_cast<uint8_t>(unpacked[i]) & 0x0F;
        uint8_t high = (i + 1 < unpacked.size()) ? (static_cast<uint8_t>(unpacked[i + 1]) & 0x0F) : 0;
        packed[i / 2] = (high << 4) | low;
    }
}

int main()
{
    int64_t K = 256;
    int64_t N = 128;

    std::cout << "=== Memory Layout Comparison Test ===" << std::endl;
    std::cout << "K=" << K << ", N=" << N << std::endl;

    // 初始化 ACL
    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream), "create stream");

    // 生成随机 INT4 数据（-8 到 7）
    std::srand(42); // 固定种子以便复现
    std::vector<int8_t> weight_unpacked(K * N);
    for (int64_t i = 0; i < K * N; i++) {
        weight_unpacked[i] = static_cast<int8_t>((std::rand() % 16) - 8);
    }

    std::cout << "Generated random INT4 data (first 16 values): ";
    for (int i = 0; i < 16; i++) {
        std::cout << static_cast<int>(weight_unpacked[i]) << " ";
    }
    std::cout << std::endl;

    // 准备 INT32 版本（每个 INT32 包含一个 INT4 值）
    std::vector<int32_t> weight_int32(K * N);
    for (int64_t i = 0; i < K * N; i++) {
        weight_int32[i] = static_cast<int32_t>(weight_unpacked[i]);
    }

    // 准备 INT4 packed 版本
    std::vector<uint8_t> weight_int4_packed;
    packInt4Data(weight_unpacked, weight_int4_packed);

    std::cout << "Packed INT4 data (first 8 bytes): ";
    for (int i = 0; i < 8; i++) {
        printf("%02x ", weight_int4_packed[i]);
    }
    std::cout << std::endl;

    // ========== PATH 1: INT32 -> aclnnConvertWeightToINT4Pack -> NZ ==========
    std::cout << "\n=== PATH 1: INT32 -> aclnnConvertWeightToINT4Pack ===" << std::endl;

    void* weightInt32Device = nullptr;
    CHECK_ACL(aclrtMalloc(&weightInt32Device, K * N * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight int32");
    CHECK_ACL(aclrtMemcpy(weightInt32Device, K * N * 4, weight_int32.data(), K * N * 4, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight int32");

    std::vector<int64_t> weightInt32Shape = {K, N};
    std::vector<int64_t> weightInt32Stride = {N, 1};
    aclTensor* weightInt32 = aclCreateTensor(weightInt32Shape.data(), weightInt32Shape.size(), ACL_INT32,
                                             weightInt32Stride.data(), 0, ACL_FORMAT_ND, weightInt32Shape.data(),
                                             weightInt32Shape.size(), weightInt32Device);

    int64_t outK = (K + 15) / 16;
    int64_t outN = (N + 15) / 16;

    // PATH 1 的 weightPacked shape 是 [K, N/8]，因为 8 个 INT4 打包到一个 INT32
    std::vector<int64_t> weightPackedShape = {K, N / 8};
    std::vector<int64_t> weightPackedStride = {N / 8, 1};

    // NZ storage shape for INT32 packed INT4 on DAV_3510:
    // [CeilDiv(N/8, 2), CeilDiv(K, 16), 16, 2]
    int64_t packedN = N / 8;
    std::vector<int64_t> outWeightStorageShape1 = {(packedN + 1) / 2, outK, 16, 2};

    int64_t outWeightBytes1 = ((packedN + 1) / 2) * outK * 16 * 2 * 4; // *4 for INT32
    void* outWeightDevice1 = nullptr;
    CHECK_ACL(aclrtMalloc(&outWeightDevice1, outWeightBytes1, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight1");

    aclTensor* outWeightTensor1 = aclCreateTensor(
        weightPackedShape.data(), weightPackedShape.size(), ACL_INT32, weightPackedStride.data(), 0,
        ACL_FORMAT_FRACTAL_NZ, outWeightStorageShape1.data(), outWeightStorageShape1.size(), outWeightDevice1);

    uint64_t workspaceSize1 = 0;
    aclOpExecutor* executor1 = nullptr;
    auto ret1 = aclnnConvertWeightToINT4PackGetWorkspaceSize(weightInt32, outWeightTensor1, &workspaceSize1,
                                                             &executor1);
    CHECK_ACL(ret1, "ConvertWeightToINT4Pack GetWorkspaceSize");

    void* workspace1 = nullptr;
    if (workspaceSize1 > 0) {
        CHECK_ACL(aclrtMalloc(&workspace1, workspaceSize1, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace1");
    }

    CHECK_ACL(aclnnConvertWeightToINT4Pack(workspace1, workspaceSize1, executor1, stream), "ConvertWeightToINT4Pack");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync ConvertWeightToINT4Pack");

    std::vector<uint8_t> outWeightHost1(outWeightBytes1);
    CHECK_ACL(aclrtMemcpy(outWeightHost1.data(), outWeightBytes1, outWeightDevice1, outWeightBytes1,
                          ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy outWeight1");

    std::cout << "PATH1 output (first 256 bytes):" << std::endl;
    for (int i = 0; i < 256; i++) {
        printf("%02x ", outWeightHost1[i]);
        if ((i + 1) % 16 == 0)
            printf("\n");
    }

    // ========== PATH 2: INT4 -> weight_quant_preprocess -> NZ_C0_16 ==========
    std::cout << "\n=== PATH 2: INT4 -> weight_quant_preprocess ===" << std::endl;

    void* weightInt4Device = nullptr;
    CHECK_ACL(aclrtMalloc(&weightInt4Device, weight_int4_packed.size(), ACL_MEM_MALLOC_HUGE_FIRST),
              "malloc weight int4");
    CHECK_ACL(aclrtMemcpy(weightInt4Device, weight_int4_packed.size(), weight_int4_packed.data(),
                          weight_int4_packed.size(), ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight int4");

    std::vector<int64_t> weightInt4Shape = {K, N};
    std::vector<int64_t> weightInt4Stride = {N, 1};
    std::vector<int64_t> weightInt4StorageShape = {K, N};
    aclTensor* weightInt4 = aclCreateTensor(weightInt4Shape.data(), weightInt4Shape.size(), ACL_INT4,
                                            weightInt4Stride.data(), 0, ACL_FORMAT_ND, weightInt4StorageShape.data(),
                                            weightInt4StorageShape.size(), weightInt4Device);

    std::vector<int64_t> scaleShape = {N};
    std::vector<int64_t> scaleStride = {1};
    std::vector<uint16_t> scale(N, 0x3C00); // FP16 1.0
    void* scaleDevice = nullptr;
    CHECK_ACL(aclrtMalloc(&scaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");
    CHECK_ACL(aclrtMemcpy(scaleDevice, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, nullptr, 0, scaleDevice);

    std::vector<int64_t> outWeightShape2 = {K, N};
    std::vector<int64_t> outWeightStorageShape2 = {outN, outK, 16, 16};

    int64_t outWeightBytes2 = outK * outN * 16 * 16 / 2;
    void* outWeightDevice2 = nullptr;
    CHECK_ACL(aclrtMalloc(&outWeightDevice2, outWeightBytes2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight2");

    aclTensor* outWeightTensor2 = aclCreateTensor(outWeightShape2.data(), outWeightShape2.size(), ACL_INT4, nullptr, 0,
                                                  ACL_FORMAT_FRACTAL_NZ_C0_16, outWeightStorageShape2.data(),
                                                  outWeightStorageShape2.size(), outWeightDevice2);

    void* outScaleDevice2 = nullptr;
    CHECK_ACL(aclrtMalloc(&outScaleDevice2, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale2");
    aclTensor* outScaleTensor2 = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(),
                                                 0, ACL_FORMAT_ND, nullptr, 0, outScaleDevice2);

    uint64_t workspaceSize2 = 0;
    aclOpExecutor* executor2 = nullptr;
    auto ret2 = aclnnWeightQuantPreprocessGetWorkspaceSize(weightInt4, scaleTensor, nullptr, nullptr, ACL_FLOAT16,
                                                           ACL_DT_UNDEFINED, 0, outWeightTensor2, outScaleTensor2,
                                                           nullptr, nullptr, &workspaceSize2, &executor2);
    CHECK_ACL(ret2, "preprocess GetWorkspaceSize");

    void* workspace2 = nullptr;
    if (workspaceSize2 > 0) {
        CHECK_ACL(aclrtMalloc(&workspace2, workspaceSize2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace2");
    }

    CHECK_ACL(aclnnWeightQuantPreprocess(workspace2, workspaceSize2, executor2, stream), "preprocess");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync preprocess");

    std::vector<uint8_t> outWeightHost2(outWeightBytes2);
    CHECK_ACL(aclrtMemcpy(outWeightHost2.data(), outWeightBytes2, outWeightDevice2, outWeightBytes2,
                          ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy outWeight2");

    std::cout << "PATH2 output (first 256 bytes):" << std::endl;
    for (int i = 0; i < 256; i++) {
        printf("%02x ", outWeightHost2[i]);
        if ((i + 1) % 16 == 0)
            printf("\n");
    }

    // ========== 比较两条路径的输出 ==========
    std::cout << "\n=== Comparison ===" << std::endl;
    std::cout << "PATH1 output size: " << outWeightBytes1 << " bytes" << std::endl;
    std::cout << "PATH2 output size: " << outWeightBytes2 << " bytes" << std::endl;

    if (outWeightBytes1 != outWeightBytes2) {
        std::cout << "ERROR: Output sizes differ!" << std::endl;
    } else {
        int mismatchCount = 0;
        int firstMismatch = -1;
        for (int64_t i = 0; i < outWeightBytes1; i++) {
            if (outWeightHost1[i] != outWeightHost2[i]) {
                if (firstMismatch == -1)
                    firstMismatch = i;
                mismatchCount++;
            }
        }

        if (mismatchCount == 0) {
            std::cout << "SUCCESS: Memory layouts are identical!" << std::endl;
        } else {
            std::cout << "FAILURE: " << mismatchCount << " bytes differ out of " << outWeightBytes1 << std::endl;
            std::cout << "First mismatch at byte " << firstMismatch << std::endl;
            std::cout << "PATH1[" << firstMismatch << "] = " << std::hex
                      << static_cast<int>(outWeightHost1[firstMismatch]) << std::dec << std::endl;
            std::cout << "PATH2[" << firstMismatch << "] = " << std::hex
                      << static_cast<int>(outWeightHost2[firstMismatch]) << std::dec << std::endl;

            // 显示第一个不匹配附近的字节
            int start = std::max(0, firstMismatch - 16);
            int end = std::min(static_cast<int>(outWeightBytes1), firstMismatch + 16);
            std::cout << "\nBytes around first mismatch [" << start << "-" << end << "]:" << std::endl;
            std::cout << "PATH1: ";
            for (int i = start; i < end; i++) {
                printf("%02x ", outWeightHost1[i]);
            }
            std::cout << "\nPATH2: ";
            for (int i = start; i < end; i++) {
                printf("%02x ", outWeightHost2[i]);
            }
            std::cout << std::endl;
        }
    }

    // 清理
    if (workspace1)
        aclrtFree(workspace1);
    if (workspace2)
        aclrtFree(workspace2);
    aclrtFree(weightInt32Device);
    aclrtFree(weightInt4Device);
    aclrtFree(outWeightDevice1);
    aclrtFree(outWeightDevice2);
    aclrtFree(scaleDevice);
    aclrtFree(outScaleDevice2);
    aclDestroyTensor(weightInt32);
    aclDestroyTensor(weightInt4);
    aclDestroyTensor(outWeightTensor1);
    aclDestroyTensor(outWeightTensor2);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(outScaleTensor2);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
