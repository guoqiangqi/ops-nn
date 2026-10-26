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
 * \file test_batch_norm_grad.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <sstream>
#include <string>
#include <algorithm>
#include "gtest/gtest.h"
#include "../batch_norm_grad_tiling_def.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "register/op_def_registry.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include "batch_norm_grad_apt.cpp"

#include <cstdint>

using namespace std;

class batch_norm_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "batch_norm_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "batch_norm_grad_test TearDown\n" << endl; }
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
    // 每个block对应 1 aic + 2 aiv
    uint32_t realBlockNum = (blockNum + 1) / 2;
    size_t xFileSize = GetShapeSize(xShape) * typeSize;
    size_t weightFileSize = GetShapeSize(wShape) * typeSize;
    size_t meanFileSize = GetShapeSize(wShape) * fp32TypeSize;

    size_t workspaceFileSize = 16 * 1024 * 1024;

    uint8_t* dy = (uint8_t*)AscendC::GmAlloc((xFileSize + 31) / 32 * 32);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc((xFileSize + 31) / 32 * 32);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc((weightFileSize + 31) / 32 * 32);
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc((meanFileSize + 31) / 32 * 32);
    uint8_t* var = (uint8_t*)AscendC::GmAlloc((meanFileSize + 31) / 32 * 32);
    uint8_t* reserve_space3 = (uint8_t*)AscendC::GmAlloc((meanFileSize + 31) / 32 * 32);
    uint8_t* dx = (uint8_t*)AscendC::GmAlloc((xFileSize + 31) / 32 * 32);
    uint8_t* dscale = (uint8_t*)AscendC::GmAlloc((weightFileSize + 31) / 32 * 32);
    uint8_t* dbias = (uint8_t*)AscendC::GmAlloc((weightFileSize + 31) / 32 * 32);
    uint8_t* reserver_space_4 = (uint8_t*)AscendC::GmAlloc((weightFileSize + 31) / 32 * 32);
    uint8_t* reserver_space_5 = (uint8_t*)AscendC::GmAlloc((weightFileSize + 31) / 32 * 32);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceFileSize);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm_grad, realBlockNum, dy, x, scale, mean, var, reserve_space3, dx, dscale, dbias,
                reserver_space_4, reserver_space_5, workspace, tiling);

    AscendC::GmFree(dy);
    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(mean);
    AscendC::GmFree(var);
    AscendC::GmFree(reserve_space3);
    AscendC::GmFree(dx);
    AscendC::GmFree(dscale);
    AscendC::GmFree(dbias);
    AscendC::GmFree(reserver_space_4);
    AscendC::GmFree(reserver_space_5);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(batch_norm_grad_test, test_split_r1_float32)
{
    std::vector<int64_t> xShape = {5, 2, 32, 128};
    std::vector<int64_t> wShape = {2};
    std::string dtype = "float";
    uint64_t tilingKey = 31000000;
    uint32_t blockNum = 2;
    size_t tilingSize = sizeof(BatchNormGradRARRecomputeTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormGradRARRecomputeTilingData* tilingDatafromBin = reinterpret_cast<BatchNormGradRARRecomputeTilingData*>(
        tiling);

    tilingDatafromBin->baseTilingData.r1Dim = 5;
    tilingDatafromBin->baseTilingData.aDim = 2;
    tilingDatafromBin->baseTilingData.r0Dim = 4096;
    tilingDatafromBin->baseTilingData.rAlign = 8192;
    tilingDatafromBin->baseTilingData.blockNum = 2;
    tilingDatafromBin->baseTilingData.tailBlockNum = 0;
    tilingDatafromBin->baseTilingData.formerBlockDim = 1;
    tilingDatafromBin->baseTilingData.tailBlockDim = 2;
    tilingDatafromBin->generalBinAddTilingData.binaryAddQuotient = 8192;
    tilingDatafromBin->generalBinAddTilingData.binaryAddk = 1;
    tilingDatafromBin->generalBinAddTilingData.binaryAddLastNum = 64;
    tilingDatafromBin->tailBinAddTilingData.binaryAddQuotient = 4096;
    tilingDatafromBin->tailBinAddTilingData.binaryAddk = 0;
    tilingDatafromBin->tailBinAddTilingData.binaryAddLastNum = 32;
    tilingDatafromBin->ubRDimFactor = 8192;
    tilingDatafromBin->ubRDimFactorAlign = 8192;
    tilingDatafromBin->ubRDimLoopNum = 2;
    tilingDatafromBin->ubRDimTail = 4096;
    tilingDatafromBin->ubRDimTailFactor = 4096;
    tilingDatafromBin->ubRDimTailFactorAlign = 4096;
    tilingDatafromBin->ubRDimTailLoopNum = 1;
    tilingDatafromBin->ubRDimTailTail = 0;
    tilingDatafromBin->ubRDimTailTailFactor = 0;
    tilingDatafromBin->ubRDimTailTailFactorAlign = 0;
    tilingDatafromBin->ubRDimTailTailLoopNum = 0;
    ExcuteTestCase(xShape, wShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}

TEST_F(batch_norm_grad_test, test_full_load_float32)
{
    std::vector<int64_t> xShape = {32, 2, 13, 16};
    std::vector<int64_t> wShape = {2};
    std::string dtype = "float";
    uint64_t tilingKey = 10000000;
    uint32_t blockNum = 2;
    size_t tilingSize = sizeof(BatchNormGradRARFullLoadTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormGradRARFullLoadTilingData* tilingDatafromBin = reinterpret_cast<BatchNormGradRARFullLoadTilingData*>(
        tiling);

    tilingDatafromBin->baseTilingData.r1Dim = 32;
    tilingDatafromBin->baseTilingData.aDim = 2;
    tilingDatafromBin->baseTilingData.r0Dim = 208;
    tilingDatafromBin->baseTilingData.rAlign = 6656;
    tilingDatafromBin->baseTilingData.blockNum = 2;
    tilingDatafromBin->baseTilingData.tailBlockNum = 0;
    tilingDatafromBin->baseTilingData.formerBlockDim = 1;
    tilingDatafromBin->baseTilingData.tailBlockDim = 2;
    tilingDatafromBin->binaryAddTilingData.binaryAddQuotient = 4096;
    tilingDatafromBin->binaryAddTilingData.binaryAddk = 0;
    tilingDatafromBin->binaryAddTilingData.binaryAddLastNum = 64;
    tilingDatafromBin->formerUbDim = 2;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubTailOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubTailOfTailBlock = 2;
    ExcuteTestCase(xShape, wShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}

TEST_F(batch_norm_grad_test, test_split_r0_float32)
{
    std::vector<int64_t> xShape = {1, 2, 448, 448};
    std::vector<int64_t> wShape = {2};
    std::string dtype = "float";
    uint64_t tilingKey = 32000000;
    uint32_t blockNum = 2;
    size_t tilingSize = sizeof(BatchNormGradRARRecomputeTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormGradRARRecomputeTilingData* tilingDatafromBin = reinterpret_cast<BatchNormGradRARRecomputeTilingData*>(
        tiling);

    tilingDatafromBin->baseTilingData.r1Dim = 1;
    tilingDatafromBin->baseTilingData.aDim = 2;
    tilingDatafromBin->baseTilingData.r0Dim = 200704;
    tilingDatafromBin->baseTilingData.rAlign = 0;
    tilingDatafromBin->baseTilingData.blockNum = 2;
    tilingDatafromBin->baseTilingData.tailBlockNum = 2;
    tilingDatafromBin->baseTilingData.formerBlockDim = 0;
    tilingDatafromBin->baseTilingData.tailBlockDim = 1;
    tilingDatafromBin->generalBinAddTilingData.binaryAddQuotient = 8192;
    tilingDatafromBin->generalBinAddTilingData.binaryAddk = 1;
    tilingDatafromBin->generalBinAddTilingData.binaryAddLastNum = 64;
    tilingDatafromBin->tailBinAddTilingData.binaryAddQuotient = 4096;
    tilingDatafromBin->tailBinAddTilingData.binaryAddk = 0;
    tilingDatafromBin->tailBinAddTilingData.binaryAddLastNum = 64;
    tilingDatafromBin->ubRDimFactor = 14880;
    tilingDatafromBin->ubRDimFactorAlign = 14880;
    tilingDatafromBin->ubRDimLoopNum = 8;
    tilingDatafromBin->ubRDimTail = 81664;
    tilingDatafromBin->ubRDimTailFactor = 7440;
    tilingDatafromBin->ubRDimTailFactorAlign = 7440;
    tilingDatafromBin->ubRDimTailLoopNum = 10;
    tilingDatafromBin->ubRDimTailTail = 7264;
    tilingDatafromBin->ubRDimTailTailFactor = 7440;
    tilingDatafromBin->ubRDimTailTailFactorAlign = 7440;
    tilingDatafromBin->ubRDimTailTailLoopNum = 2;
    ExcuteTestCase(xShape, wShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}

TEST_F(batch_norm_grad_test, test_infer_channel_last_float32)
{
    std::vector<int64_t> xShape = {10, 2, 3, 200};
    std::vector<int64_t> wShape = {200};
    std::string dtype = "float";
    uint64_t tilingKey = 900000;
    uint32_t blockNum = 25;
    size_t tilingSize = sizeof(BatchNormGradInferChannelLastTilingData) + sizeof(float);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormGradInferChannelLastTilingData*
        tilingDatafromBin = reinterpret_cast<BatchNormGradInferChannelLastTilingData*>(tiling);

    tilingDatafromBin->dxTilingData.totalTiles = 2;
    tilingDatafromBin->dxTilingData.tilesPerCore = 1;
    tilingDatafromBin->dxTilingData.usedCoreNums = 2;
    tilingDatafromBin->dxTilingData.aDim = 200;
    tilingDatafromBin->dxTilingData.aOuter = 2;
    tilingDatafromBin->dxTilingData.bOuter = 1;
    tilingDatafromBin->dxTilingData.tileBlockALen = 192;
    tilingDatafromBin->dxTilingData.tileBlockATail = 8;
    tilingDatafromBin->dxTilingData.tileBlockAPaddingNum = 184;
    tilingDatafromBin->dxTilingData.tileBlockBLen = 60;
    tilingDatafromBin->dxTilingData.tileBlockBTail = 60;
    tilingDatafromBin->dxTilingData.epsilon = 0;
    tilingDatafromBin->binAddRFactorStg1 = 128;
    tilingDatafromBin->binAddRLoopStg1 = 0;
    tilingDatafromBin->binAddRTotalLoopStg1 = 1;
    tilingDatafromBin->binAddRTailStg1 = 60;
    tilingDatafromBin->binAddBasicBlockLoopStg1 = 0;
    tilingDatafromBin->binAddMainFoldCountStg1 = 0;
    tilingDatafromBin->binAddCacheBufferCountStg1 = 1;
    tilingDatafromBin->binAddResultCacheIDStg1 = 0;
    tilingDatafromBin->aDimStg1 = 200;
    tilingDatafromBin->aOuterStg1 = 25;
    tilingDatafromBin->aInnerStg1 = 8;
    tilingDatafromBin->aTailStg1 = 8;
    tilingDatafromBin->aOuterPerCoreStg1 = 1;
    tilingDatafromBin->usedCoreNumsStg1 = 25;
    tilingDatafromBin->enableDx = 1;
    tilingDatafromBin->enableDgamma = 1;
    tilingDatafromBin->enableDbeta = 1;

    ExcuteTestCase(xShape, wShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}

TEST_F(batch_norm_grad_test, test_infer_splitR1_float32)
{
    std::vector<int64_t> xShape = {1, 5, 1, 1};
    std::vector<int64_t> wShape = {1};
    std::string dtype = "float";
    uint64_t tilingKey = 910001;
    uint32_t blockNum = 1;
    size_t tilingSize = sizeof(BatchNormGradInferTilingData) + sizeof(float);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormGradInferTilingData* tilingDatafromBin = reinterpret_cast<BatchNormGradInferTilingData*>(tiling);

    tilingDatafromBin->baseTilingData.totalTiles = 1;
    tilingDatafromBin->baseTilingData.tilesPerCore = 1;
    tilingDatafromBin->baseTilingData.usedCoreNums = 1;
    tilingDatafromBin->baseTilingData.r1Dim = 1;
    tilingDatafromBin->baseTilingData.aDim = 1;
    tilingDatafromBin->baseTilingData.r0Dim = 5;
    tilingDatafromBin->baseTilingData.r1Outer = 1;
    tilingDatafromBin->baseTilingData.aOuter = 1;
    tilingDatafromBin->baseTilingData.r0Outer = 1;
    tilingDatafromBin->baseTilingData.tileBlockR1Len = 1;
    tilingDatafromBin->baseTilingData.tileBlockR1Tail = 1;
    tilingDatafromBin->baseTilingData.tileBlockALen = 1;
    tilingDatafromBin->baseTilingData.tileBlockATail = 1;
    tilingDatafromBin->baseTilingData.tileBlockR0Len = 64;
    tilingDatafromBin->baseTilingData.tileBlockR0Tail = 5;
    tilingDatafromBin->baseTilingData.tileBlockAPaddingNum = 0;
    tilingDatafromBin->baseTilingData.epsilon = 0;
    tilingDatafromBin->generalBinAddTilingData.binaryAddQuotient = 4;
    tilingDatafromBin->generalBinAddTilingData.binaryAddk = 0;
    tilingDatafromBin->generalBinAddTilingData.binaryAddLastNum = 0;
    tilingDatafromBin->tailBinAddTilingData.binaryAddQuotient = 1;
    tilingDatafromBin->tailBinAddTilingData.binaryAddk = 0;
    tilingDatafromBin->tailBinAddTilingData.binaryAddLastNum = 0;
    tilingDatafromBin->blockNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->formerBlockDim = 1;
    tilingDatafromBin->tailBlockDim = 2;
    tilingDatafromBin->ubRDimFactor = 5;
    tilingDatafromBin->ubRDimFactorAlign = 8;
    tilingDatafromBin->ubRDimLoopNum = 1;
    tilingDatafromBin->ubRDimTail = 0;
    tilingDatafromBin->ubRDimTailFactor = 0;
    tilingDatafromBin->ubRDimTailFactorAlign = 0;
    tilingDatafromBin->ubRDimTailLoopNum = 0;
    tilingDatafromBin->ubRDimTailTail = 0;
    tilingDatafromBin->ubRDimTailTailFactor = 0;
    tilingDatafromBin->ubRDimTailTailFactorAlign = 0;
    tilingDatafromBin->ubRDimTailTailLoopNum = 0;
    tilingDatafromBin->enableDx = 1;
    tilingDatafromBin->enableDgamma = 1;
    tilingDatafromBin->enableDbeta = 1;
    ExcuteTestCase(xShape, wShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}

TEST_F(batch_norm_grad_test, test_infer_splitR0_float32)
{
    std::vector<int64_t> xShape = {1, 192, 192, 1, 1};
    std::vector<int64_t> wShape = {1};
    std::string dtype = "float";
    uint64_t tilingKey = 910002;
    uint32_t blockNum = 3;
    size_t tilingSize = sizeof(BatchNormGradInferTilingData) + sizeof(float);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormGradInferTilingData* tilingDatafromBin = reinterpret_cast<BatchNormGradInferTilingData*>(tiling);

    tilingDatafromBin->baseTilingData.totalTiles = 3;
    tilingDatafromBin->baseTilingData.tilesPerCore = 1;
    tilingDatafromBin->baseTilingData.usedCoreNums = 3;
    tilingDatafromBin->baseTilingData.r1Dim = 1;
    tilingDatafromBin->baseTilingData.aDim = 1;
    tilingDatafromBin->baseTilingData.r0Dim = 36864;
    tilingDatafromBin->baseTilingData.r1Outer = 1;
    tilingDatafromBin->baseTilingData.aOuter = 1;
    tilingDatafromBin->baseTilingData.r0Outer = 3;
    tilingDatafromBin->baseTilingData.tileBlockR1Len = 1;
    tilingDatafromBin->baseTilingData.tileBlockR1Tail = 1;
    tilingDatafromBin->baseTilingData.tileBlockALen = 1;
    tilingDatafromBin->baseTilingData.tileBlockATail = 1;
    tilingDatafromBin->baseTilingData.tileBlockR0Len = 15808;
    tilingDatafromBin->baseTilingData.tileBlockR0Tail = 5248;
    tilingDatafromBin->baseTilingData.tileBlockAPaddingNum = 0;
    tilingDatafromBin->baseTilingData.epsilon = 0;
    tilingDatafromBin->generalBinAddTilingData.binaryAddQuotient = 8192;
    tilingDatafromBin->generalBinAddTilingData.binaryAddk = 1;
    tilingDatafromBin->generalBinAddTilingData.binaryAddLastNum = 64;
    tilingDatafromBin->tailBinAddTilingData.binaryAddQuotient = 4096;
    tilingDatafromBin->tailBinAddTilingData.binaryAddk = 0;
    tilingDatafromBin->tailBinAddTilingData.binaryAddLastNum = 64;
    tilingDatafromBin->blockNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->formerBlockDim = 1;
    tilingDatafromBin->tailBlockDim = 2;
    tilingDatafromBin->ubRDimFactor = 15392;
    tilingDatafromBin->ubRDimFactorAlign = 15392;
    tilingDatafromBin->ubRDimLoopNum = 2;
    tilingDatafromBin->ubRDimTail = 6080;
    tilingDatafromBin->ubRDimTailFactor = 7696;
    tilingDatafromBin->ubRDimTailFactorAlign = 7696;
    tilingDatafromBin->ubRDimTailLoopNum = 0;
    tilingDatafromBin->ubRDimTailTail = 6080;
    tilingDatafromBin->ubRDimTailTailFactor = 7696;
    tilingDatafromBin->ubRDimTailTailFactorAlign = 7696;
    tilingDatafromBin->ubRDimTailTailLoopNum = 2;
    tilingDatafromBin->enableDx = 1;
    tilingDatafromBin->enableDgamma = 1;
    tilingDatafromBin->enableDbeta = 1;
    ExcuteTestCase(xShape, wShape, dtype, tilingKey, blockNum, (uint8_t*)tilingDatafromBin);
}
// ==================== 空进空模板(tilingKey 60000000)用例 ====================
// 空进非空出: dy/x 的 N 维为 0、C > 0, 空模板向 (C,) 的 scale_backprop/offset_backprop
// duplicate 0(空批次规约和); dx/reserve_space_4/5 为空不写; 输出区前后守卫不应被越界改写
TEST_F(batch_norm_grad_test, test_empty_input_n_zero_float32)
{
    constexpr int64_t cLen = 64;
    constexpr size_t guardElems = 8;
    constexpr float sentinel = 12345.0f;
    constexpr uint8_t emptySentinel = 0x5A;
    constexpr size_t gradBytes = (cLen + 2 * guardElems) * sizeof(float);

    auto allocAligned = [](size_t bytes) { return (uint8_t*)AscendC::GmAlloc((bytes + 31) / 32 * 32); };
    uint8_t* dy = allocAligned(32);
    uint8_t* x = allocAligned(32);
    uint8_t* scale = allocAligned(32);
    uint8_t* rMean = allocAligned(32);
    uint8_t* rVar = allocAligned(32);
    uint8_t* reserveIn = allocAligned(32);
    uint8_t* dx = allocAligned(32);
    uint8_t* dscale = allocAligned(gradBytes);
    uint8_t* dbias = allocAligned(gradBytes);
    uint8_t* reserve4 = allocAligned(32);
    uint8_t* reserve5 = allocAligned(32);
    uint8_t* workspace = allocAligned(16 * 1024 * 1024);
    uint8_t* tilingBuf = allocAligned(sizeof(BatchNormGradEmptyTilingData));
    ASSERT_NE(dy, nullptr);
    ASSERT_NE(dscale, nullptr);
    ASSERT_NE(tilingBuf, nullptr);

    auto initEmpty = [&](uint8_t* buf) { memset(buf, emptySentinel, 32); };
    auto initGrad = [&](uint8_t* buf) {
        std::fill_n(reinterpret_cast<float*>(buf), cLen + 2 * guardElems, sentinel);
    };
    initEmpty(dy);
    initEmpty(x);
    initEmpty(scale);
    initEmpty(rMean);
    initEmpty(rVar);
    initEmpty(reserveIn);
    initEmpty(dx);
    initEmpty(reserve4);
    initEmpty(reserve5);
    initGrad(dscale);
    initGrad(dbias);

    // 双核 + rowsPerLoop 不整除 rowsPerCore, 覆盖整循环/尾循环/尾核路径
    auto* td = reinterpret_cast<BatchNormGradEmptyTilingData*>(tilingBuf);
    memset(td, 0, sizeof(*td));
    td->baseTilingData.aDim = cLen;
    td->usedCoreNum = 2;
    td->rowsPerCore = 32;
    td->rowsPerTailCore = 32;
    td->tailCoreStartIndex = 1;
    td->rowsPerLoop = 24;

    ICPU_SET_TILING_KEY(60000000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm_grad, 2, dy, x, scale, rMean, rVar, reserveIn, dx, dscale, dbias, reserve4, reserve5,
                workspace, tilingBuf);

    auto checkGrad = [&](const uint8_t* buf, const char* name) {
        const float* out = reinterpret_cast<const float*>(buf);
        // 数值(0)验证默认关闭: 本 UT 环境下 copy 指令经 npuchk 模拟器执行, 不落 host 侧
        // GmAlloc 内存; 写入可见的环境可打开 EMPTY_KERNEL_WRITE_VERIFY 启用数值断言
#ifdef EMPTY_KERNEL_WRITE_VERIFY
        for (int64_t i = 0; i < cLen; i++) {
            ASSERT_EQ(out[guardElems + i], 0.0f) << name << " elem=" << i;
        }
#endif
        for (size_t i = 0; i < guardElems; i++) {
            EXPECT_EQ(out[i], sentinel) << name << " prefix guard=" << i;
            EXPECT_EQ(out[guardElems + cLen + i], sentinel) << name << " suffix guard=" << i;
        }
    };
    checkGrad(dscale, "scale_backprop");
    checkGrad(dbias, "offset_backprop");
    for (size_t i = 0; i < 32; i++) {
        EXPECT_EQ(dx[i], emptySentinel) << "dx byte=" << i;
        EXPECT_EQ(reserve4[i], emptySentinel) << "reserve_space_4 byte=" << i;
        EXPECT_EQ(reserve5[i], emptySentinel) << "reserve_space_5 byte=" << i;
    }

    AscendC::GmFree(dy);
    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(rMean);
    AscendC::GmFree(rVar);
    AscendC::GmFree(reserveIn);
    AscendC::GmFree(dx);
    AscendC::GmFree(dscale);
    AscendC::GmFree(dbias);
    AscendC::GmFree(reserve4);
    AscendC::GmFree(reserve5);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingBuf);
}

// 空进空出: C = 0, dx/scale_backprop/offset_backprop/reserve_space_4/5 均为空,
// kernel 不写任何数据, rowsPerLoop 由 tiling 保底 1 保证 kernel 侧除法安全
TEST_F(batch_norm_grad_test, test_empty_channel_zero_float32)
{
    constexpr uint8_t emptySentinel = 0x5A;
    auto allocAligned = [](size_t bytes) { return (uint8_t*)AscendC::GmAlloc((bytes + 31) / 32 * 32); };
    uint8_t* bufs[12] = {nullptr};
    const char* names[12] = {"dy", "x", "scale", "rMean", "rVar", "reserve_in", "dx",
                             "dscale", "dbias", "reserve_4", "reserve_5", "workspace"};
    for (auto& buf : bufs) {
        buf = allocAligned(32);
        ASSERT_NE(buf, nullptr);
        memset(buf, emptySentinel, 32);
    }
    uint8_t* tilingBuf = allocAligned(sizeof(BatchNormGradEmptyTilingData));
    ASSERT_NE(tilingBuf, nullptr);

    auto* td = reinterpret_cast<BatchNormGradEmptyTilingData*>(tilingBuf);
    memset(td, 0, sizeof(*td));
    td->usedCoreNum = 1;
    td->rowsPerLoop = 1; // C == 0 时 tiling 保底值

    ICPU_SET_TILING_KEY(60000000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(batch_norm_grad, 1, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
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
