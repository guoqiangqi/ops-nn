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
#include "gtest/gtest.h"
#include "batch_norm_grad_tiling_def.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "register/op_def_registry.h"
#include "string.h"
#include <iostream>
#include <string>
#include "kernel_operator.h"
#endif

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void batch_norm_grad(GM_ADDR y_backprop, GM_ADDR x, GM_ADDR scale,
                                                      GM_ADDR reserve_space1, GM_ADDR reserve_space2,
                                                      GM_ADDR reserve_space3, GM_ADDR x_backprop,
                                                      GM_ADDR scale_backprop, GM_ADDR offset_backprop,
                                                      GM_ADDR reserve_space4, GM_ADDR reserve_space5, GM_ADDR workspace,
                                                      GM_ADDR tiling);

#ifdef __CCE_KT_TEST__
// ============ 账本 #760 前置探针: UpdateMask(count) 截断语义 (CPU 仿真器 ICPU 实测) ============
// 输出布局 (fp32):
//   [0,64)    : Select(v2, v1, mask105)  -> mask 开=2.0 关=1.0
//   [64,128)  : Select(v2, v1, mask65)
//   [128,192) : Select(v2, v1, mask41)
//   [192,256) : Select(v2, v1, mask64)
//   [256,320) : Select(v2, v1, mask128)
//   [320,384) : Add(dst100, add1, mask65)  -> 激活=101(mask65 截断全开)
//   [384,448) : Add(dst100, add1, mask105) -> 激活=101
//   [448,512) : Add(dst100, add1, mask41)  -> 激活=101; 关闭 lane=100 表示 dst 保持原值(ZEROING 则为 0)
extern "C" __global__ __aicore__ void bng760_mask_probe(GM_ADDR out)
{
    using namespace AscendC;
    GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer((__gm__ float*)out);
    TPipe pipe;
    TBuf<TPosition::VECCALC> probeBuf;
    pipe.InitBuffer(probeBuf, 512 * sizeof(float));
    LocalTensor<float> ub = probeBuf.Get<float>();

    __VEC_SCOPE__
    {
        Reg::RegTensor<float> one;
        Reg::RegTensor<float> two;
        Reg::RegTensor<float> r105, r65, r41, r64, r128;
        Reg::RegTensor<float> addDst, addOne, addHundred;
        Reg::MaskReg preg = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::Duplicate(one, 1.0f, preg);
        Reg::Muls(two, one, 2.0f, preg);

        uint32_t cnt105 = 105;
        uint32_t cnt65 = 65;
        uint32_t cnt41 = 41;
        uint32_t cnt64 = 64;
        uint32_t cnt128 = 128;
        Reg::MaskReg m105 = Reg::UpdateMask<float>(cnt105);
        Reg::MaskReg m65 = Reg::UpdateMask<float>(cnt65);
        Reg::MaskReg m41 = Reg::UpdateMask<float>(cnt41);
        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
        Reg::MaskReg m128 = Reg::UpdateMask<float>(cnt128);

        Reg::Select(r105, two, one, m105);
        Reg::Select(r65, two, one, m65);
        Reg::Select(r41, two, one, m41);
        Reg::Select(r64, two, one, m64);
        Reg::Select(r128, two, one, m128);

        Reg::Duplicate(addHundred, 100.0f, preg);
        Reg::Duplicate(addOne, 1.0f, preg);
        Reg::Duplicate(addDst, 100.0f, preg);
        Reg::Add(addDst, addDst, addOne, m65);
        Reg::StoreAlign((__ubuf__ float*)ub.GetPhyAddr() + 320, addDst, preg);
        Reg::Duplicate(addDst, 100.0f, preg);
        Reg::Add(addDst, addDst, addOne, m105);
        Reg::StoreAlign((__ubuf__ float*)ub.GetPhyAddr() + 384, addDst, preg);
        Reg::Duplicate(addDst, 100.0f, preg);
        Reg::Add(addDst, addDst, addOne, m41);
        Reg::StoreAlign((__ubuf__ float*)ub.GetPhyAddr() + 448, addDst, preg);

        Reg::StoreAlign((__ubuf__ float*)ub.GetPhyAddr() + 0, r105, preg);
        Reg::StoreAlign((__ubuf__ float*)ub.GetPhyAddr() + 64, r65, preg);
        Reg::StoreAlign((__ubuf__ float*)ub.GetPhyAddr() + 128, r41, preg);
        Reg::StoreAlign((__ubuf__ float*)ub.GetPhyAddr() + 192, r64, preg);
        Reg::StoreAlign((__ubuf__ float*)ub.GetPhyAddr() + 256, r128, preg);
    }
    DataCopy(outGm, ub, 512);
}

// 探针 2: DataCopyPad<Compact> + LoopMode 是否生效, 以及 pad 区([r0Dim, rAlign))是否清零
// in: 256 floats (值 = i); 拷 r0Dim=193, rAlign=224; UB 预填 777.0 (残留模拟)
// out: 224 floats -> [0,193)=i 表示拷贝生效; [193,224)=777 表示 pad 不清零(残留), =0 表示清零
extern "C" __global__ __aicore__ void bng760_copy_probe(GM_ADDR out, GM_ADDR in)
{
    using namespace AscendC;
    GlobalTensor<float> inGm;
    inGm.SetGlobalBuffer((__gm__ float*)in);
    GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer((__gm__ float*)out);
    TPipe pipe;
    TBuf<TPosition::VECCALC> probeBuf;
    pipe.InitBuffer(probeBuf, 1024 * sizeof(float));
    LocalTensor<float> ub = probeBuf.Get<float>();

    // UB 预填 777.0 模拟残留
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> resid;
        Reg::MaskReg preg = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::Duplicate(resid, 777.0f, preg);
        for (uint32_t off = 0; off < 224; off += 64) {
            Reg::StoreAlign((__ubuf__ float*)ub.GetPhyAddr() + off, resid, preg);
        }
    }

    // 复刻 full_load CopyInRAR: LoopMode + DataCopyPad Compact, r1Dim=1, a=1, r0Dim=193, rAlign=224
    LoopModeParams loopParams;
    loopParams.loop2Size = 1;
    loopParams.loop1Size = 1;
    loopParams.loop2SrcStride = 0;
    loopParams.loop2DstStride = 0;
    loopParams.loop1SrcStride = 193 * sizeof(float);
    loopParams.loop1DstStride = 224 * sizeof(float);
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);

    DataCopyPadExtParams<float> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = 1;
    copyInParams.blockLen = 193 * sizeof(float);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    DataCopyPad<float, PaddingMode::Compact>(ub, inGm, copyInParams, dataCopyPadExtParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    DataCopy(outGm, ub, 224);
}
#endif

class batch_norm_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "batch_norm_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "batch_norm_grad_test TearDown\n" << endl; }
};

std::string Shape2Str(const std::vector<int64_t>& shape)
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

void ExcuteTestCase(const std::vector<int64_t>& xShape, const std::vector<int64_t>& wShape, const std::string& dtype,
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

// ==================== 账本 #760: 二分累加余数尾块掩码数值校验 ====================
// full_load 路径: r = r1Dim * r0Dim, GM 布局紧凑 [r1][a][r0], UB 行宽 rAlign。
// 触发条件: R > 128 且 (R - Q) mod 64 != 0 (Q 为小于 R 的最大 2 的幂)。

// 前置探针: UpdateMask(count) 的截断语义 + Add 关闭 lane 的 dst 行为
TEST_F(batch_norm_grad_test, test_updatemask_semantics_probe)
{
    const uint32_t total = 512;
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(total * sizeof(float));
    memset(out, 0, total * sizeof(float));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(bng760_mask_probe, 1, out);
    float* r = (float*)out;
    auto countActive = [&](uint32_t base) {
        uint32_t n = 0;
        for (uint32_t i = 0; i < 64; i++) {
            if (r[base + i] == 2.0f) {
                n++;
            }
        }
        return n;
    };
    uint32_t a105 = countActive(0);
    uint32_t a65 = countActive(64);
    uint32_t a41 = countActive(128);
    uint32_t a64 = countActive(192);
    uint32_t a128 = countActive(256);
    std::cout << "[MaskProbe] UpdateMask(105) active lanes = " << a105 << " (截断全开=64 / 取模=41)" << std::endl;
    std::cout << "[MaskProbe] UpdateMask(65)  active lanes = " << a65 << " (截断全开=64 / 取模=1)" << std::endl;
    std::cout << "[MaskProbe] UpdateMask(41)  active lanes = " << a41 << " (expect 41)" << std::endl;
    std::cout << "[MaskProbe] UpdateMask(64)  active lanes = " << a64 << " (expect 64)" << std::endl;
    std::cout << "[MaskProbe] UpdateMask(128) active lanes = " << a128 << " (expect 64)" << std::endl;
    std::cout << "[MaskProbe] Add(100, 1, mask65): lane0=" << r[320] << " lane63=" << r[320 + 63]
              << " (激活=101; 截断全开应=101)" << std::endl;
    std::cout << "[MaskProbe] Add(100, 1, mask105): lane0=" << r[384] << " lane63=" << r[384 + 63] << std::endl;
    std::cout << "[MaskProbe] Add(100, 1, mask41): lane0=" << r[448] << " lane40=" << r[448 + 40]
              << " lane41=" << r[448 + 41] << " lane63=" << r[448 + 63]
              << " (激活=101; 关闭=100 表示 dst 保持原值)" << std::endl;
    EXPECT_EQ(a41, 41u);
    EXPECT_EQ(a64, 64u);
    EXPECT_EQ(a128, 64u);
    // 结论记录: a105/a65 = 64 -> count > VL 截断为全激活, 数值污染成立; = 取模值 -> 另一种语义
    AscendC::GmFree(out);
}

// 前置探针 2: CopyInRAR 的 DataCopyPad<Compact> + LoopMode 在 ICPU 上是否生效; pad 区行为
TEST_F(batch_norm_grad_test, test_datapad_compact_probe)
{
    const uint32_t inLen = 256;
    const uint32_t outLen = 224;
    uint8_t* in = (uint8_t*)AscendC::GmAlloc(inLen * sizeof(float));
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(outLen * sizeof(float));
    float* inF = (float*)in;
    for (uint32_t i = 0; i < inLen; i++) {
        inF[i] = (float)i;
    }
    memset(out, 0, outLen * sizeof(float));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(bng760_copy_probe, 1, out, in);
    float* r = (float*)out;
    uint32_t copied = 0;
    for (uint32_t i = 0; i < 193; i++) {
        if (r[i] == (float)i) {
            copied++;
        }
    }
    std::cout << "[CopyProbe] [0,193) 与输入一致个数 = " << copied << "/193 "
              << "(193 -> Compact 拷贝生效; 0 -> 未生效)" << std::endl;
    std::cout << "[CopyProbe] pad 区 [193,224): r[193]=" << r[193] << " r[200]=" << r[200] << " r[223]=" << r[223]
              << " (777 -> pad 不清零即 UB 残留可被尾轮读进; 0 -> pad 被清零)" << std::endl;
    EXPECT_EQ(copied, 193u);
    AscendC::GmFree(in);
    AscendC::GmFree(out);
}

struct FullLoadNumericResult {
    std::vector<float> dbeta;
    std::vector<float> dgamma;
    std::vector<float> dx;
};

// 执行 full_load 数值用例: 输入由调用方填充, 返回 GM 输出
static FullLoadNumericResult RunFullLoadNumericCase(int64_t r1Dim, int64_t aDim, int64_t r0Dim, int64_t rAlign,
                                                    int64_t quotient, int64_t lastNum, std::vector<float>& dyIn,
                                                    std::vector<float>& xIn, std::vector<float>& meanIn,
                                                    std::vector<float>& rstdIn, std::vector<float>& gammaIn)
{
    const int64_t totalElems = r1Dim * aDim * r0Dim;
    const size_t dataSize = (totalElems * 4 + 31) / 32 * 32;
    const size_t wSize = (aDim * 4 + 31) / 32 * 32;
    uint64_t tilingKey = 10000000;
    uint32_t blockNum = 2;

    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* var = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* reserve_space3 = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* dx = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* dscale = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* dbias = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* rs4 = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* rs5 = (uint8_t*)AscendC::GmAlloc(wSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    memset(dy, 0, dataSize);
    memset(x, 0, dataSize);
    memset(dx, 0, dataSize);
    memset(dscale, 0, wSize);
    memset(dbias, 0, wSize);
    memcpy(dy, dyIn.data(), dyIn.size() * sizeof(float));
    memcpy(x, xIn.data(), xIn.size() * sizeof(float));
    memcpy(scale, gammaIn.data(), gammaIn.size() * sizeof(float));
    memcpy(mean, meanIn.data(), meanIn.size() * sizeof(float));
    memcpy(var, rstdIn.data(), rstdIn.size() * sizeof(float));

    size_t tilingSize = sizeof(BatchNormGradRARFullLoadTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    BatchNormGradRARFullLoadTilingData* td = reinterpret_cast<BatchNormGradRARFullLoadTilingData*>(tiling);
    memset(td, 0, tilingSize);
    td->baseTilingData.r1Dim = r1Dim;
    td->baseTilingData.aDim = aDim;
    td->baseTilingData.r0Dim = r0Dim;
    td->baseTilingData.rAlign = rAlign;
    td->baseTilingData.blockNum = 2;
    td->baseTilingData.tailBlockNum = 0;
    td->baseTilingData.formerBlockDim = aDim;
    td->baseTilingData.tailBlockDim = aDim;
    td->binaryAddTilingData.binaryAddQuotient = quotient;
    td->binaryAddTilingData.binaryAddk = 0;
    td->binaryAddTilingData.binaryAddLastNum = lastNum;
    td->formerUbDim = aDim;
    td->ubLoopOfFormerBlock = 1;
    td->ubTailOfFormerBlock = aDim;
    td->ubLoopOfTailBlock = 1;
    td->ubTailOfTailBlock = aDim;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(batch_norm_grad, (blockNum + 1) / 2, dy, x, scale, mean, var, reserve_space3, dx, dscale, dbias, rs4,
                rs5, workspace, tiling);

    FullLoadNumericResult ret;
    ret.dbeta.assign((float*)dbias, (float*)dbias + aDim);
    ret.dgamma.assign((float*)dscale, (float*)dscale + aDim);
    ret.dx.assign((float*)dx, (float*)dx + totalElems);

    AscendC::GmFree(dy);
    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(mean);
    AscendC::GmFree(var);
    AscendC::GmFree(reserve_space3);
    AscendC::GmFree(dx);
    AscendC::GmFree(dscale);
    AscendC::GmFree(dbias);
    AscendC::GmFree(rs4);
    AscendC::GmFree(rs5);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    return ret;
}

// CPU 参考: dbeta[c] = sum dy; dgamma[c] = sum dy*(x-mean)*rstd; dx 与 kernel 公式一致
static void CalcReference(int64_t r1Dim, int64_t aDim, int64_t r0Dim, const std::vector<float>& dy,
                          const std::vector<float>& x, const std::vector<float>& mean,
                          const std::vector<float>& rstd, const std::vector<float>& gamma, std::vector<double>& dbetaRef,
                          std::vector<double>& dgammaRef, std::vector<double>& dxRef)
{
    const int64_t R = r1Dim * r0Dim;
    dbetaRef.assign(aDim, 0.0);
    dgammaRef.assign(aDim, 0.0);
    dxRef.assign(dy.size(), 0.0);
    for (int64_t c = 0; c < aDim; c++) {
        for (int64_t i = 0; i < r1Dim; i++) {
            for (int64_t j = 0; j < r0Dim; j++) {
                int64_t idx = (i * aDim + c) * r0Dim + j;
                dbetaRef[c] += dy[idx];
                dgammaRef[c] += dy[idx] * (x[idx] - mean[c]) * rstd[c];
            }
        }
    }
    for (int64_t c = 0; c < aDim; c++) {
        for (int64_t i = 0; i < r1Dim; i++) {
            for (int64_t j = 0; j < r0Dim; j++) {
                int64_t idx = (i * aDim + c) * r0Dim + j;
                double xhat = x[idx] - mean[c];
                dxRef[idx] = gamma[c] * rstd[c] * (dy[idx] - (xhat * rstd[c] * dgammaRef[c] + dbetaRef[c]) / R);
            }
        }
    }
}

static bool NearEnough(float actual, double ref)
{
    double diff = fabs((double)actual - ref);
    return diff <= 1e-3 * (1.0 + fabs(ref));
}

// Case A: R=193 (rem=65, rem mod 64=1, 尾轮右块 [192,256) 越出 rAlign=224 与 dyBuf=224 元素,
// 越界区 = [200,224) UB 残留脏值 + [224,256) dyBuf 外(xBuf 脏值))
// aDim=1: 单行, 行 0 拷贝正确(避开 ICPU LoopMode 多行拷贝问题), 污染全部来自 #760 尾轮掩码
// 修复前 dbeta[0] = 0 + 越界脏值和; 修复后 = 0 (与参考一致)
TEST_F(batch_norm_grad_test, test_full_load_R193_rem65_numeric)
{
    const int64_t r1Dim = 1;
    const int64_t aDim = 1;
    const int64_t r0Dim = 193;
    const int64_t rAlign = 224; // RoundUp(193, 32)
    const int64_t R = r1Dim * r0Dim;
    const int64_t quotient = 128; // Q: 小于 193 的最大 2 的幂, rem = 65
    const int64_t lastNum = quotient / 64;

    std::vector<float> dy(R * aDim, 0.0f);
    std::vector<float> x(R * aDim, 1.0f);
    std::vector<float> mean = {0.0f};
    std::vector<float> rstd = {1.0f};
    std::vector<float> gamma = {1.0f};

    FullLoadNumericResult ret = RunFullLoadNumericCase(r1Dim, aDim, r0Dim, rAlign, quotient, lastNum, dy, x, mean, rstd,
                                                       gamma);
    std::cout << "[R193 probe] dbeta = {" << ret.dbeta[0] << "}, dgamma = {" << ret.dgamma[0] << "}"
              << " (expect 0/0; 修复前应混入 [200,256) 越界脏值)" << std::endl;

    std::vector<double> dbetaRef, dgammaRef, dxRef;
    CalcReference(r1Dim, aDim, r0Dim, dy, x, mean, rstd, gamma, dbetaRef, dgammaRef, dxRef);
    EXPECT_TRUE(NearEnough(ret.dbeta[0], dbetaRef[0])) << "dbeta[0] polluted, actual=" << ret.dbeta[0]
                                                       << " ref=" << dbetaRef[0];
    EXPECT_TRUE(NearEnough(ret.dgamma[0], dgammaRef[0])) << "dgamma[0] polluted, actual=" << ret.dgamma[0]
                                                         << " ref=" << dgammaRef[0];
    for (int64_t j = 0; j < r0Dim; j++) {
        EXPECT_TRUE(NearEnough(ret.dx[j], dxRef[j])) << "dx[" << j << "] actual=" << ret.dx[j] << " ref=" << dxRef[j];
    }
}

// Case B: R=233 (账本 ST 实例, rem=105, rem mod 64=41, 尾轮右块 [192,256): 有效 41 + pad 清零 7 +
// UB 残留脏值 16), aDim=1, 一般数值
TEST_F(batch_norm_grad_test, test_full_load_R233_rem105_numeric)
{
    const int64_t r1Dim = 1;
    const int64_t aDim = 1;
    const int64_t r0Dim = 233;
    const int64_t rAlign = 256; // RoundUp(233, 32)
    const int64_t R = r1Dim * r0Dim;
    const int64_t quotient = 128; // rem = 105
    const int64_t lastNum = quotient / 64;

    std::vector<float> dy(R * aDim, 0.0f);
    std::vector<float> x(R * aDim, 0.0f);
    std::vector<float> mean = {0.5f};
    std::vector<float> rstd = {0.8f};
    std::vector<float> gamma = {1.2f};
    for (int64_t idx = 0; idx < R * aDim; idx++) {
        dy[idx] = ((idx % 7) - 3.0f) * 0.5f;
        x[idx] = ((idx % 11) - 5.0f) * 0.25f;
    }

    FullLoadNumericResult ret = RunFullLoadNumericCase(r1Dim, aDim, r0Dim, rAlign, quotient, lastNum, dy, x, mean, rstd,
                                                       gamma);
    std::vector<double> dbetaRef, dgammaRef, dxRef;
    CalcReference(r1Dim, aDim, r0Dim, dy, x, mean, rstd, gamma, dbetaRef, dgammaRef, dxRef);
    std::cout << "[R233] dbeta[0] actual=" << ret.dbeta[0] << " ref=" << dbetaRef[0] << "; "
              << "dgamma[0] actual=" << ret.dgamma[0] << " ref=" << dgammaRef[0] << std::endl;
    EXPECT_TRUE(NearEnough(ret.dbeta[0], dbetaRef[0]));
    EXPECT_TRUE(NearEnough(ret.dgamma[0], dgammaRef[0]));
    for (int64_t idx = 0; idx < R * aDim; idx++) {
        EXPECT_TRUE(NearEnough(ret.dx[idx], dxRef[idx])) << "dx[" << idx << "] actual=" << ret.dx[idx]
                                                         << " ref=" << dxRef[idx];
    }
}

// Case C: R=320 边界回归(rem=64 恰满块, 尾轮掩码恰全开, 修复前后行为应一致)
TEST_F(batch_norm_grad_test, test_full_load_R320_rem64_boundary_numeric)
{
    const int64_t r1Dim = 1;
    const int64_t aDim = 1;
    const int64_t r0Dim = 320;
    const int64_t rAlign = 320;
    const int64_t R = r1Dim * r0Dim;
    const int64_t quotient = 256; // rem = 64
    const int64_t lastNum = quotient / 64;

    std::vector<float> dy(R * aDim, 0.0f);
    std::vector<float> x(R * aDim, 0.0f);
    std::vector<float> mean = {0.25f};
    std::vector<float> rstd = {1.5f};
    std::vector<float> gamma = {0.9f};
    for (int64_t idx = 0; idx < R * aDim; idx++) {
        dy[idx] = ((idx % 5) - 2.0f) * 0.4f;
        x[idx] = ((idx % 9) - 4.0f) * 0.2f;
    }

    FullLoadNumericResult ret = RunFullLoadNumericCase(r1Dim, aDim, r0Dim, rAlign, quotient, lastNum, dy, x, mean, rstd,
                                                       gamma);
    std::vector<double> dbetaRef, dgammaRef, dxRef;
    CalcReference(r1Dim, aDim, r0Dim, dy, x, mean, rstd, gamma, dbetaRef, dgammaRef, dxRef);
    EXPECT_TRUE(NearEnough(ret.dbeta[0], dbetaRef[0]));
    EXPECT_TRUE(NearEnough(ret.dgamma[0], dgammaRef[0]));
    for (int64_t idx = 0; idx < R * aDim; idx++) {
        EXPECT_TRUE(NearEnough(ret.dx[idx], dxRef[idx])) << "dx[" << idx << "] actual=" << ret.dx[idx]
                                                         << " ref=" << dxRef[idx];
    }
}
