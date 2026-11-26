/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file test_batch_norm_grad_apt_gm_offset.cpp
 * \brief GM 偏移 64 位域算式级单测（见 issue #10316）
 *
 * 1) 回绕判定：用使 gmOffset * r0Dim == 2^32 的假想 tiling 驱动 Kernel，经成员张量 dxGm_ 的
 *    SetGlobalBuffer 基址断言 64 位寻址（旧代码 uint32 域回绕为 0，新代码按 int64 落在 GM + 8G 处）。
 *    超过 4G 元素的完整张量不在设备上分配，仅在稀疏标记位置断言（GmAlloc 底层为 MAP_SHARED 映射，
 *    ICPU_RUN_KF fork 出的子进程写回对父进程可见）。
 * 2) 小步距对照：stride 不足以触发回绕，验证块间寻址语义（blockLen + stride）与拷贝接口回归。
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
#include "../../../op_kernel/arch35/batch_norm_grad_full_load_regbase.h"

using namespace AscendC;
using namespace BatchNormGrad;

#if defined(ASCENDC_CPU_DEBUG)
extern int32_t g_coreType;
#endif

namespace {
constexpr int64_t TEST_R1_DIM = 2;
constexpr int64_t TEST_R0_DIM = 16;
constexpr int64_t TEST_R_ALIGN = 32;
constexpr uint64_t WRAP_STRIDE_ELEMS = 1ULL << 32; // gmOffset * r0Dim，uint32 域回绕点
constexpr uint64_t GM_TAIL_GUARD_BYTES = 512;
constexpr uint64_t HALF_BLOCK_ELEMS = TEST_R0_DIM;
constexpr uint64_t LOCAL_OBSERVE_BYTES = 128;
constexpr float MARKER_HEAD = 1.0f;
constexpr float MARKER_TAIL = 255.0f;

class batch_norm_grad_gm_offset_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "batch_norm_grad_gm_offset_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "batch_norm_grad_gm_offset_test TearDown\n" << std::endl; }
};

// 与 BatchNormGradRARFullLoadTilingData 布局一致的假想 tiling：只构造拷贝接口依赖的字段
static void BuildWrapTiling(BatchNormGradRARFullLoadTilingData& tilingData)
{
    tilingData.baseTilingData.r1Dim = TEST_R1_DIM;
    tilingData.baseTilingData.aDim = 2;
    tilingData.baseTilingData.r0Dim = TEST_R0_DIM;
    tilingData.baseTilingData.rAlign = TEST_R_ALIGN;
    tilingData.baseTilingData.blockNum = 1;
    tilingData.baseTilingData.tailBlockNum = 0;
    tilingData.baseTilingData.formerBlockDim = 1;
    tilingData.baseTilingData.tailBlockDim = 1;
    tilingData.binaryAddTilingData.binaryAddQuotient = 4096;
    tilingData.binaryAddTilingData.binaryAddk = 0;
    tilingData.binaryAddTilingData.binaryAddLastNum = 64;
    tilingData.formerUbDim = 1;
    tilingData.ubLoopOfFormerBlock = 1;
    tilingData.ubTailOfFormerBlock = 1;
    tilingData.ubLoopOfTailBlock = 1;
    tilingData.ubTailOfTailBlock = 1;
}

static void FillHalfBlock(uint8_t* gm, uint64_t offsetElems, float value)
{
    half* block = reinterpret_cast<half*>(gm) + offsetElems;
    for (uint64_t i = 0; i < HALF_BLOCK_ELEMS; i++) {
        block[i] = static_cast<half>(value);
    }
}

static uint64_t CountHalfValue(const half* buffer, uint64_t elemNum, float value)
{
    uint64_t count = 0;
    for (uint64_t i = 0; i < elemNum; i++) {
        if (buffer[i] == static_cast<half>(value)) {
            count++;
        }
    }
    return count;
}

#if defined(ASCENDC_CPU_DEBUG)
// CPU 仿真直调 kernel 类时核类型未装配（g_coreType 未定时 AIV/AIC 判定均为假，MTE 拷贝静默跳过），显式按 AIV 执行
#define BNG_UT_FORCE_AIV() (g_coreType = static_cast<int32_t>(EngineType::AIV))
#else
#define BNG_UT_FORCE_AIV() ((void)0)
#endif

// 回绕判定 kernel：blockIdx == 1 的核经 dxGm_（基址 = dx + gmOffset_ * r0Dim_）回写，
// gmOffset_ * r0Dim_ == 2^32 → 旧代码 uint32 域回绕为 0（写 GM 头部），新代码按 int64 落在 GM + 8G 处
static void BngGmOffsetBaseWrapKernel(GM_ADDR dx, GM_ADDR unused, GM_ADDR tiling)
{
    (void)unused;
    if (GetBlockIdx() != 1) {
        return; // 只让 blockIdx==1 的核写，其余核直接返回，避免多个核的写回互相干扰断言
    }
    GET_TILING_DATA_WITH_STRUCT(BatchNormGradRARFullLoadTilingData, tilingDataIn, tiling);
    BNG_UT_FORCE_AIV();
    TPipe pipe;
    BatchNormGradRARFullLoad<half, float, 2> op(&pipe);
    op.Init(dx, dx, dx, dx, dx, dx, dx, dx, dx, &tilingDataIn);

    TBuf<TPosition::VECCALC> localBuf;
    pipe.InitBuffer(localBuf, 256);
    LocalTensor<half> local = localBuf.Get<half>();
    for (uint32_t i = 0; i < 64; i++) {
        local.SetValue(i, static_cast<half>(MARKER_TAIL));
    }
    // 经成员张量 dxGm_ 写回：基址由 Init 内 gmOffset_ * r0Dim_ 决定（本用例的回绕判定点）
    op.CopyOutDx(local, 0, 1);
}

// 小步距对照 kernel：blockIdx == 1 的核经自定义 gm 拷入，验证 blockLen + stride 的块间寻址语义
static void BngGmOffsetSmallStrideKernel(GM_ADDR dy, GM_ADDR observeOut, GM_ADDR tiling)
{
    if (GetBlockIdx() != 1) {
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(BatchNormGradRARFullLoadTilingData, tilingDataIn, tiling);
    BNG_UT_FORCE_AIV();
    TPipe pipe;
    BatchNormGradRARFullLoad<half, float, 2> op(&pipe);
    op.Init(dy, dy, dy, dy, dy, dy, dy, dy, dy, &tilingDataIn);

    TBuf<TPosition::VECCALC> localBuf;
    pipe.InitBuffer(localBuf, 256);
    LocalTensor<half> local = localBuf.Get<half>();
    for (uint32_t i = 0; i < 64; i++) {
        local.SetValue(i, static_cast<half>(0.0f));
    }
    GlobalTensor<half> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dy));
    op.CopyInRAR(local, gm, 0, 0, 1);
    // UB 在子进程内，观测结果经共享 GM 映射回传父进程
    memcpy(observeOut, local.GetPhyAddr(), LOCAL_OBSERVE_BYTES);
}

TEST_F(batch_norm_grad_gm_offset_test, test_gm_base_offset_not_wrapped_in_uint32_domain)
{
    // gmOffset(2^30) * r0Dim(4) == 2^32：uint32 域回绕点；r1=1（单块拷贝即可判定基址，避开大跨距第二块）
    // blockNum=2、tailBlockNum=0、formerBlockDim=2^30 → blockIdx==1 的核 gmOffset_ == 2^30（aDim==2^31 不越过 uint32）
    constexpr int64_t wrapR0Dim = 4;
    constexpr int64_t wrapRAlign = 16; // ceil(r1 * r0 * 2B / 32B) / 2B
    constexpr int64_t wrapFormerBlockDim = 1LL << 30;
    const uint64_t baseOffsetElems = WRAP_STRIDE_ELEMS; // gmOffset_ * r0Dim_
    const uint64_t gmBytes = (baseOffsetElems + HALF_BLOCK_ELEMS) * sizeof(half) + GM_TAIL_GUARD_BYTES;
    uint8_t* dx = static_cast<uint8_t*>(AscendC::GmAlloc(gmBytes));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(BatchNormGradRARFullLoadTilingData)));
    if ((dx == nullptr) || (tiling == nullptr)) {
        GTEST_SKIP() << "skip: cannot allocate " << gmBytes << " bytes sparse shared GM for the wrap-inducing "
                     << "base offset case";
    }
    FillHalfBlock(dx, 0, MARKER_HEAD);
    // 预触碰远端判定页（提交物理页），规避 CPU 仿真内存模型对超远地址惰性建页的缺陷
    FillHalfBlock(dx, baseOffsetElems, 0.0f);

    BatchNormGradRARFullLoadTilingData tilingData;
    BuildWrapTiling(tilingData);
    tilingData.baseTilingData.r1Dim = 1;
    tilingData.baseTilingData.aDim = 2 * wrapFormerBlockDim;
    tilingData.baseTilingData.r0Dim = wrapR0Dim;
    tilingData.baseTilingData.rAlign = wrapRAlign;
    tilingData.baseTilingData.blockNum = 2;
    tilingData.baseTilingData.tailBlockNum = 0;
    tilingData.baseTilingData.formerBlockDim = wrapFormerBlockDim;
    tilingData.baseTilingData.tailBlockDim = wrapFormerBlockDim;
    *reinterpret_cast<BatchNormGradRARFullLoadTilingData*>(tiling) = tilingData;

    ICPU_RUN_KF(BngGmOffsetBaseWrapKernel, 2, dx, dx, tiling);

    const half* gmBase = reinterpret_cast<const half*>(dx) + baseOffsetElems;
    ASSERT_GE(CountHalfValue(gmBase, HALF_BLOCK_ELEMS, MARKER_TAIL), 1)
        << "dxGm_ base offset lost: gmOffset_ * r0Dim_ still wrapped in uint32 domain";

    AscendC::GmFree(dx);
    AscendC::GmFree(tiling);
}

TEST_F(batch_norm_grad_gm_offset_test, test_copy_in_rar_small_stride_control)
{
    // (aDim - 1) * r0Dim = 64 元素 → srcStride = 128B；DataCopyPad 块间寻址 = blockLen + srcStride，
    // 第 2 个 r1 块源 = 头部 + 128B + 32B = 元素 80 处的 TAIL 标记
    constexpr int64_t smallADim = 5;
    const uint64_t tailBlockElems = 4 * TEST_R0_DIM + HALF_BLOCK_ELEMS;
    uint8_t* dy = static_cast<uint8_t*>(AscendC::GmAlloc(1024));
    uint8_t* observeOut = static_cast<uint8_t*>(AscendC::GmAlloc(LOCAL_OBSERVE_BYTES));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(BatchNormGradRARFullLoadTilingData)));
    if ((dy == nullptr) || (observeOut == nullptr) || (tiling == nullptr)) {
        GTEST_SKIP() << "skip: cannot allocate GM for the small stride control case";
    }
    FillHalfBlock(dy, 0, MARKER_HEAD);
    FillHalfBlock(dy, tailBlockElems, MARKER_TAIL);

    BatchNormGradRARFullLoadTilingData tilingData;
    BuildWrapTiling(tilingData);
    tilingData.baseTilingData.aDim = smallADim;
    tilingData.baseTilingData.blockNum = 2;
    *reinterpret_cast<BatchNormGradRARFullLoadTilingData*>(tiling) = tilingData;

    ICPU_RUN_KF(BngGmOffsetSmallStrideKernel, 2, dy, observeOut, tiling);

    const half* localAddr = reinterpret_cast<const half*>(observeOut);
    ASSERT_GE(CountHalfValue(localAddr, LOCAL_OBSERVE_BYTES / sizeof(half), MARKER_HEAD), HALF_BLOCK_ELEMS)
        << "first r1 block missing";
    ASSERT_GE(CountHalfValue(localAddr, LOCAL_OBSERVE_BYTES / sizeof(half), MARKER_TAIL), HALF_BLOCK_ELEMS)
        << "second r1 block lost in small-stride control: harness layout assumption wrong";

    AscendC::GmFree(dy);
    AscendC::GmFree(observeOut);
    AscendC::GmFree(tiling);
}
} // namespace
