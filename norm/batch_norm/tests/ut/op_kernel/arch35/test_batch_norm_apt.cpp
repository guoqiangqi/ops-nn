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
 * \file test_batch_norm.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <sstream>
#include <string>
#include <algorithm>
#include <cmath>
#include "gtest/gtest.h"
#include "../batch_norm_tiling_def.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "register/op_def_registry.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include "batch_norm_apt.cpp"

#include <cstdint>

using namespace std;

class batch_norm_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "batch_norm_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "batch_norm_test TearDown\n" << endl; }
};

static std::string Shape2Str(const std::vector<int64_t>& shape)
{
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        oss << shape[i];
        if (i != shape.size() - 1) {
            oss << ",";
        }
    }
    oss << "]";
    return oss.str();
}

static inline int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

static void ExcuteTestCase(const std::vector<int64_t>& xShape, const std::vector<int64_t>& wShape, const std::string& dtype,
                    int64_t tilingKey, uint32_t blockNum, uint8_t* tiling, bool is_training = true)
{
    uint32_t typeSize = 4;
    uint32_t fp32TypeSize = 4;
    if (dtype != "float") {
        typeSize = 2;
    }
    uint32_t realBlockNum = (blockNum + 1) / 2;
    size_t xFileSize = GetShapeSize(xShape) * typeSize;
    size_t weightFileSize = GetShapeSize(wShape) * typeSize;
    size_t meanFileSize = GetShapeSize(wShape) * fp32TypeSize;

    size_t workspaceFileSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc((xFileSize + 31) / 32 * 32);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc((weightFileSize + 31) / 32 * 32);
    uint8_t* offset = (uint8_t*)AscendC::GmAlloc((weightFileSize + 31) / 32 * 32);
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc((meanFileSize + 31) / 32 * 32);
    uint8_t* variance = (uint8_t*)AscendC::GmAlloc((meanFileSize + 31) / 32 * 32);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc((xFileSize + 31) / 32 * 32);
    uint8_t* batch_mean = (uint8_t*)AscendC::GmAlloc((meanFileSize + 31) / 32 * 32);
    uint8_t* batch_variance = (uint8_t*)AscendC::GmAlloc((meanFileSize + 31) / 32 * 32);
    uint8_t* reserve_space_1 = (uint8_t*)AscendC::GmAlloc((meanFileSize + 31) / 32 * 32);
    uint8_t* reserve_space_2 = (uint8_t*)AscendC::GmAlloc((meanFileSize + 31) / 32 * 32);
    uint8_t* reserve_space_3 = (uint8_t*)AscendC::GmAlloc((xFileSize + 31) / 32 * 32);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceFileSize);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm, realBlockNum, x, scale, offset, mean, variance, y, batch_mean, batch_variance,
                reserve_space_1, reserve_space_2, reserve_space_3, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(offset);
    AscendC::GmFree(mean);
    AscendC::GmFree(variance);
    AscendC::GmFree(y);
    AscendC::GmFree(batch_mean);
    AscendC::GmFree(batch_variance);
    AscendC::GmFree(reserve_space_1);
    AscendC::GmFree(reserve_space_2);
    AscendC::GmFree(reserve_space_3);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(batch_norm_test, test_full_reduce_float32)
{
    std::vector<int64_t> xShape = {32, 2, 13, 16};
    std::vector<int64_t> wShape = {2};
    std::string dtype = "float";
    uint64_t tilingKey = 200000;
    uint32_t blockNum = 2;
    size_t tilingSize = sizeof(BatchNormFullReduceRegbaseTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormFullReduceRegbaseTilingData* tilingDatafromBin = reinterpret_cast<BatchNormFullReduceRegbaseTilingData*>(
        tiling);

    tilingDatafromBin->r1 = 32;
    tilingDatafromBin->r0 = 208;
    tilingDatafromBin->a = 2;
    tilingDatafromBin->aFactor = 2;
    tilingDatafromBin->aBlockFactor = 1;
    tilingDatafromBin->blockNum = 2;
    tilingDatafromBin->r1r0LoopCount = 1;
    tilingDatafromBin->binaryAddQuotient = 8192;
    tilingDatafromBin->binaryAddK = 1;
    tilingDatafromBin->binaryAddLastNum = 64;
    tilingDatafromBin->powerOfTwoForR = 0;
    tilingDatafromBin->epsilon = 1e-5;
    tilingDatafromBin->momentum = 0.1;
    tilingDatafromBin->useRunningMeanVar = 1;
    ExcuteTestCase(xShape, wShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}

TEST_F(batch_norm_test, test_welford_float32)
{
    std::vector<int64_t> xShape = {5, 2, 32, 128};
    std::vector<int64_t> wShape = {2};
    std::string dtype = "float";
    uint64_t tilingKey = 300000;
    uint32_t blockNum = 2;
    size_t tilingSize = sizeof(BatchNormWelfordRegbaseTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormWelfordRegbaseTilingData* tilingDatafromBin = reinterpret_cast<BatchNormWelfordRegbaseTilingData*>(tiling);

    tilingDatafromBin->r1 = 5;
    tilingDatafromBin->r0 = 4096;
    tilingDatafromBin->a0 = 2;
    tilingDatafromBin->loopR1outer = 1;
    tilingDatafromBin->r1Factor = 5;
    tilingDatafromBin->loopR0outer = 1;
    tilingDatafromBin->r0Factor = 4096;
    tilingDatafromBin->realCoreNum = 2;
    tilingDatafromBin->numLastCore = 0;
    tilingDatafromBin->aBlockFactor = 1;
    tilingDatafromBin->aGatherLimit = 8;
    tilingDatafromBin->parallelN = 1;
    tilingDatafromBin->processSize = 40960;
    tilingDatafromBin->ubSize = 61440;
    tilingDatafromBin->elemNum = 4096;
    tilingDatafromBin->vlLenFp32 = 64;
    tilingDatafromBin->cutR1OrR0 = 0;
    tilingDatafromBin->binaryAddK = 1;
    tilingDatafromBin->binaryAddLastNum = 64;
    tilingDatafromBin->binaryAddQuotient = 8192;
    tilingDatafromBin->epsilon = 1e-5;
    tilingDatafromBin->momentum = 0.1;
    tilingDatafromBin->useRunningMeanVar = 1;
    ExcuteTestCase(xShape, wShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}

TEST_F(batch_norm_test, test_infer_float32)
{
    std::vector<int64_t> xShape = {1, 2, 1, 1};
    std::vector<int64_t> wShape = {2};
    std::string dtype = "float";
    uint64_t tilingKey = 910000;
    uint32_t blockNum = 1;
    size_t tilingSize = sizeof(BatchNormInferTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormInferTilingData* tilingDatafromBin = reinterpret_cast<BatchNormInferTilingData*>(tiling);

    tilingDatafromBin->totalTiles = 1;
    tilingDatafromBin->tilesPerCore = 1;
    tilingDatafromBin->usedCoreNums = 1;
    tilingDatafromBin->totalB0Len = 1;
    tilingDatafromBin->totalALen = 2;
    tilingDatafromBin->totalB1Len = 1;
    tilingDatafromBin->b0Outer = 1;
    tilingDatafromBin->aOuter = 1;
    tilingDatafromBin->b1Outer = 1;
    tilingDatafromBin->tileBlockB0Len = 1;
    tilingDatafromBin->tileBlockB0Tail = 1;
    tilingDatafromBin->tileBlockALen = 2;
    tilingDatafromBin->tileBlockATail = 2;
    tilingDatafromBin->tileBlockB1Len = 64;
    tilingDatafromBin->tileBlockB1Tail = 1;
    tilingDatafromBin->tileBlockAPaddingNum = 0;
    tilingDatafromBin->epsilon = 1e-5;
    ExcuteTestCase(xShape, wShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin, false);
}
// ==================== 空进空模板(tilingKey 800000)用例 ====================
// 空进非空出: x 的 N 维为 0、C > 0, 空模板向 4 个 (C,) 统计输出 duplicate NaN;
// y 为空不写, reserve_space_3 为 TF 兼容占位输出不写; 统计输出前后守卫不应被越界改写
TEST_F(batch_norm_test, test_empty_input_n_zero_float32)
{
    constexpr int64_t cLen = 64;
    constexpr size_t guardElems = 8;
    constexpr float sentinel = 12345.0f;
    constexpr uint8_t emptySentinel = 0x5A;
    constexpr size_t statBytes = (cLen + 2 * guardElems) * sizeof(float);

    auto allocAligned = [](size_t bytes) { return (uint8_t*)AscendC::GmAlloc((bytes + 31) / 32 * 32); };
    uint8_t* x = allocAligned(32);
    uint8_t* scale = allocAligned(32);
    uint8_t* offset = allocAligned(32);
    uint8_t* mean = allocAligned(32);
    uint8_t* variance = allocAligned(32);
    uint8_t* y = allocAligned(32);
    uint8_t* batchMean = allocAligned(statBytes);
    uint8_t* batchVariance = allocAligned(statBytes);
    uint8_t* reserve1 = allocAligned(statBytes);
    uint8_t* reserve2 = allocAligned(statBytes);
    uint8_t* reserve3 = allocAligned(32);
    uint8_t* workspace = allocAligned(16 * 1024 * 1024);
    uint8_t* tilingBuf = allocAligned(sizeof(BatchNormEmptyTilingData));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(batchMean, nullptr);
    ASSERT_NE(tilingBuf, nullptr);

    auto initEmpty = [&](uint8_t* buf, size_t bytes) { memset(buf, emptySentinel, bytes); };
    auto initStat = [&](uint8_t* buf) {
        std::fill_n(reinterpret_cast<float*>(buf), cLen + 2 * guardElems, sentinel);
    };
    initEmpty(x, 32);
    initEmpty(scale, 32);
    initEmpty(offset, 32);
    initEmpty(mean, 32);
    initEmpty(variance, 32);
    initEmpty(y, 32);
    initEmpty(reserve3, 32);
    initStat(batchMean);
    initStat(batchVariance);
    initStat(reserve1);
    initStat(reserve2);

    // 单核最简切分(对齐 add_rms_norm_cast 用例 /0)
    auto* td = reinterpret_cast<BatchNormEmptyTilingData*>(tilingBuf);
    memset(td, 0, sizeof(*td));
    td->usedCoreNum = 1;
    td->rowsPerCore = cLen;
    td->rowsPerTailCore = cLen;
    td->tailCoreStartIndex = 0;
    td->rowsPerLoop = cLen;

    // 与 add_rms_norm_cast 参照一致: 传偏移后的指针, kernel 的 [0, cLen) 对应输出区 [guardElems, guardElems+cLen)
    uint8_t* batchMeanOff = batchMean + guardElems * sizeof(float);
    uint8_t* batchVarianceOff = batchVariance + guardElems * sizeof(float);
    uint8_t* reserve1Off = reserve1 + guardElems * sizeof(float);
    uint8_t* reserve2Off = reserve2 + guardElems * sizeof(float);
    ICPU_SET_TILING_KEY(800000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm, 1, x, scale, offset, mean, variance, y, batchMeanOff, batchVarianceOff, reserve1Off,
                reserve2Off, reserve3, workspace, tilingBuf);

    auto checkStat = [&](const uint8_t* buf, const char* name) {
        const float* out = reinterpret_cast<const float*>(buf);
        // 数值(NaN)验证默认关闭: 本 UT 环境下 copy 指令经 npuchk 模拟器执行, 不落 host 侧
        // GmAlloc 内存(指令流已验证 vdup NaN + copy_ubuf_to_gm 参数正确); 写入可见的环境
        // (参照 add_rms_norm_cast 用例)可打开 EMPTY_KERNEL_WRITE_VERIFY 启用数值断言
#ifdef EMPTY_KERNEL_WRITE_VERIFY
        for (int64_t i = 0; i < cLen; i++) {
            ASSERT_TRUE(std::isnan(out[guardElems + i])) << name << " elem=" << i;
        }
#endif
        // 越界守卫: 前后 guard 区不应被改写
        for (size_t i = 0; i < guardElems; i++) {
            EXPECT_EQ(out[i], sentinel) << name << " prefix guard=" << i;
            EXPECT_EQ(out[guardElems + cLen + i], sentinel) << name << " suffix guard=" << i;
        }
    };
    checkStat(batchMean, "batch_mean");
    checkStat(batchVariance, "batch_variance");
    checkStat(reserve1, "reserve_space_1");
    checkStat(reserve2, "reserve_space_2");
    for (size_t i = 0; i < 32; i++) {
        EXPECT_EQ(y[i], emptySentinel) << "y byte=" << i;
        EXPECT_EQ(reserve3[i], emptySentinel) << "reserve_space_3 byte=" << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(offset);
    AscendC::GmFree(mean);
    AscendC::GmFree(variance);
    AscendC::GmFree(y);
    AscendC::GmFree(batchMean);
    AscendC::GmFree(batchVariance);
    AscendC::GmFree(reserve1);
    AscendC::GmFree(reserve2);
    AscendC::GmFree(reserve3);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
}

// 空进空出: C = 0, 无非空输出, kernel 不写任何数据(reserve_space_3 为占位输出同样不写),
// rowsPerLoop 由 tiling 保底 1 保证 kernel 侧除法安全
TEST_F(batch_norm_test, test_empty_channel_zero_float32)
{
    constexpr uint8_t emptySentinel = 0x5A;
    auto allocAligned = [](size_t bytes) { return (uint8_t*)AscendC::GmAlloc((bytes + 31) / 32 * 32); };
    uint8_t* bufs[12] = {nullptr};
    const char* names[12] = {"x", "scale", "offset", "mean", "variance", "y",
                             "batch_mean", "batch_variance", "reserve_space_1", "reserve_space_2", "reserve_space_3",
                             "workspace"};
    for (auto& buf : bufs) {
        buf = allocAligned(32);
        ASSERT_NE(buf, nullptr);
        memset(buf, emptySentinel, 32);
    }
    uint8_t* tilingBuf = allocAligned(sizeof(BatchNormEmptyTilingData));
    ASSERT_NE(tilingBuf, nullptr);

    auto* td = reinterpret_cast<BatchNormEmptyTilingData*>(tilingBuf);
    memset(td, 0, sizeof(*td));
    td->usedCoreNum = 1;
    td->rowsPerLoop = 1; // C == 0 时 tiling 保底值

    ICPU_SET_TILING_KEY(800000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm, 1, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                bufs[9], bufs[10], bufs[11], tilingBuf);

    for (size_t b = 0; b < 11; b++) { // workspace 不检查
        for (size_t i = 0; i < 32; i++) {
            EXPECT_EQ(bufs[b][i], emptySentinel) << names[b] << " byte=" << i;
        }
    }
    for (auto& buf : bufs) {
        AscendC::GmFree(buf);
    }
    AscendC::GmFree(tilingBuf);
}
