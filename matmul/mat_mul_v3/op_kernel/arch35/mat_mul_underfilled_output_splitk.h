/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mat_mul_underfilled_output_splitk.h
 * \brief Dedicated Split-K path for low-output-tile MatMulV3.
 */
#pragma once

#include "mat_mul_tiling_data.h"

namespace MatmulV3Advanced {
namespace UnderfilledOutputSplitK {

constexpr uint32_t CUBE_BLOCK = 16U;
constexpr uint32_t BASE_M = 128U;
constexpr uint32_t BASE_N = 128U;
constexpr uint32_t BASE_K = 64U;
constexpr uint32_t L1_K = 256U;
constexpr uint32_t L1_PASS = 2U;
constexpr uint32_t L0_PER_L1 = L1_K / BASE_K;
constexpr uint32_t K_PER_SPLIT = L1_PASS * L0_PER_L1 * BASE_K;
constexpr uint32_t AIC_NUM = 32U;
constexpr uint32_t AIV_NUM = 64U;
constexpr uint32_t TILE_ELEMS = BASE_M * BASE_N;
constexpr uint16_t ALL_AIC_FLAG = 0U;
constexpr uint16_t AIC_TO_AIV_FLAG = 8U;

template <class A_TYPE, class B_TYPE, uint32_t SPLIT_COUNT, uint32_t M_TILES, uint32_t N_TILES>
__aicore__ inline void ComputePartial(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR workspaceGM)
{
    static_assert(AscendC::IsSameType<A_TYPE, half>::value, "underfilled-output split-K path requires FP16 A");
    static_assert(AscendC::IsSameType<B_TYPE, half>::value, "underfilled-output split-K path requires FP16 B");
    static_assert(SPLIT_COUNT == 8U || SPLIT_COUNT == 16U, "unsupported underfilled-output split count");
    static_assert(M_TILES > 0U && N_TILES > 0U, "tile counts must be non-zero");
    static_assert(M_TILES * N_TILES * SPLIT_COUNT == AIC_NUM,
                  "output tiles times split count must cover all AIC tasks");
    static_assert(L1_K % BASE_K == 0U, "L1 K tile must contain whole L0 K tiles");
    static_assert(K_PER_SPLIT == 512U, "one AIC must compute exactly K=512");

    constexpr uint32_t N = N_TILES * BASE_N;
    constexpr uint32_t K = SPLIT_COUNT * K_PER_SPLIT;
    constexpr uint32_t OUTPUT_TILES = M_TILES * N_TILES;
    constexpr uint32_t kPass = L1_PASS * L0_PER_L1;

    const uint32_t taskIdx = AscendC::GetBlockIdx();
    static_assert(OUTPUT_TILES * SPLIT_COUNT == AIC_NUM, "AIC task count must be 32");
    if (taskIdx >= AIC_NUM) {
        return;
    }

    const uint32_t tileIdx = taskIdx / SPLIT_COUNT;
    const uint32_t splitIdx = taskIdx % SPLIT_COUNT;
    const uint32_t tileM = tileIdx / N_TILES;
    const uint32_t tileN = tileIdx % N_TILES;
    const uint32_t startK = splitIdx * K_PER_SPLIT;

    AscendC::GlobalTensor<A_TYPE> aGlobal;
    AscendC::GlobalTensor<B_TYPE> bGlobal;
    AscendC::GlobalTensor<float> partialGlobal;
    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ A_TYPE*>(aGM) + tileM * BASE_M * K + startK);
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ B_TYPE*>(bGM) + startK * N + tileN * BASE_N);
    partialGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceGM) + taskIdx * TILE_ELEMS);

    AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1Alloc;
    AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0aAlloc;
    AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0bAlloc;
    AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0cAlloc;

    constexpr uint32_t a1StageElems = BASE_M * L1_K;
    constexpr uint32_t b1StageElems = L1_K * BASE_N;
    AscendC::LocalTensor<A_TYPE> a1Local = l1Alloc.Alloc<AscendC::TPosition::A1, A_TYPE>(L1_PASS * a1StageElems);
    AscendC::LocalTensor<B_TYPE> b1Local = l1Alloc.Alloc<AscendC::TPosition::B1, B_TYPE>(L1_PASS * b1StageElems);
    AscendC::LocalTensor<A_TYPE> a2Local = l0aAlloc.Alloc<AscendC::TPosition::A2, A_TYPE>(2U * BASE_M * BASE_K);
    AscendC::LocalTensor<B_TYPE> b2Local = l0bAlloc.Alloc<AscendC::TPosition::B2, B_TYPE>(2U * BASE_K * BASE_N);
    AscendC::LocalTensor<float> cLocal = l0cAlloc.Alloc<AscendC::TPosition::CO1, float>(TILE_ELEMS);

    constexpr int32_t L1_READY[L1_PASS] = {EVENT_ID0, EVENT_ID1};
    constexpr int32_t L0_READY[2] = {EVENT_ID4, EVENT_ID5};
    constexpr int32_t L0_FREE[2] = {EVENT_ID6, EVENT_ID7};

    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_FREE[0]);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_FREE[1]);

    for (uint32_t l1Idx = 0U; l1Idx < L1_PASS; ++l1Idx) {
        const uint32_t l1KOffset = l1Idx * L1_K;
        AscendC::DataCopy(a1Local[l1Idx * a1StageElems], aGlobal[l1KOffset],
                          AscendC::Nd2NzParams{1U, static_cast<uint16_t>(BASE_M), static_cast<uint16_t>(L1_K), 0U,
                                               static_cast<uint16_t>(K), static_cast<uint16_t>(BASE_M), 1U, 0U});
        AscendC::DataCopy(b1Local[l1Idx * b1StageElems], bGlobal[l1KOffset * N],
                          AscendC::Nd2NzParams{1U, static_cast<uint16_t>(L1_K), static_cast<uint16_t>(BASE_N), 0U,
                                               static_cast<uint16_t>(N), static_cast<uint16_t>(L1_K), 1U, 0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1_READY[l1Idx]);
    }

    for (uint32_t kp = 0U; kp < kPass; ++kp) {
        const uint32_t l1Idx = kp / L0_PER_L1;
        const uint32_t kInL1 = (kp % L0_PER_L1) * BASE_K;
        const uint32_t l0Slot = kp % 2U;
        const uint32_t a2Offset = l0Slot * BASE_M * BASE_K;
        const uint32_t b2Offset = l0Slot * BASE_K * BASE_N;

        if (kp % L0_PER_L1 == 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1_READY[l1Idx]);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_FREE[l0Slot]);

        AscendC::LoadData(a2Local[a2Offset], a1Local[l1Idx * a1StageElems],
                          AscendC::LoadData2DParamsV2{
                              0U, kInL1 / CUBE_BLOCK, static_cast<uint16_t>(BASE_M / CUBE_BLOCK),
                              static_cast<int32_t>(BASE_K / CUBE_BLOCK), static_cast<int32_t>(BASE_M / CUBE_BLOCK),
                              static_cast<uint16_t>(BASE_M / CUBE_BLOCK), false, 0U});
        AscendC::LoadData(b2Local[b2Offset], b1Local[l1Idx * b1StageElems],
                          AscendC::LoadData2DParamsV2{kInL1 / CUBE_BLOCK, 0U, BASE_K / CUBE_BLOCK,
                                                      static_cast<uint16_t>(BASE_N / CUBE_BLOCK),
                                                      static_cast<uint16_t>(L1_K / CUBE_BLOCK),
                                                      static_cast<uint16_t>(BASE_N / CUBE_BLOCK), true, 0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0_READY[l0Slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0_READY[l0Slot]);

        AscendC::Mmad(cLocal, a2Local[a2Offset], b2Local[b2Offset],
                      AscendC::MmadParams{static_cast<uint16_t>(BASE_M), static_cast<uint16_t>(BASE_N),
                                          static_cast<uint16_t>(BASE_K), 0U, false, kp == 0U});
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0_FREE[l0Slot]);
    }

    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_FREE[0]);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0_FREE[1]);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

    AscendC::FixpipeParamsV220 fixpipeParams;
    fixpipeParams.ndNum = 1U;
    fixpipeParams.srcNdStride = 0U;
    fixpipeParams.dstNdStride = 0U;
    fixpipeParams.mSize = BASE_M;
    fixpipeParams.srcStride = BASE_M;
    fixpipeParams.nSize = BASE_N;
    fixpipeParams.dstStride = BASE_N;
    fixpipeParams.quantPre = QuantMode_t::NoQuant;
    AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(partialGlobal, cLocal, fixpipeParams);

    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <class C_TYPE, uint32_t SPLIT_COUNT, uint32_t M_TILES, uint32_t N_TILES>
__aicore__ inline void ReducePartial(GM_ADDR workspaceGM, GM_ADDR cGM)
{
    static_assert(AscendC::IsSameType<C_TYPE, half>::value, "underfilled-output split-K path requires FP16 C");
    static_assert(SPLIT_COUNT == 8U || SPLIT_COUNT == 16U, "unsupported underfilled-output split count");
    static_assert(M_TILES > 0U && N_TILES > 0U, "tile counts must be non-zero");
    static_assert(M_TILES * N_TILES * SPLIT_COUNT == AIC_NUM,
                  "output tiles times split count must cover all AIC tasks");

    constexpr uint32_t M = M_TILES * BASE_M;
    constexpr uint32_t N = N_TILES * BASE_N;
    constexpr uint32_t TOTAL_ELEMS = M * N;
    constexpr uint32_t REDUCE_ELEMS = TOTAL_ELEMS / AIV_NUM;
    constexpr uint32_t CHUNKS_PER_TILE = TILE_ELEMS / REDUCE_ELEMS;
    constexpr uint32_t ROWS_PER_CHUNK = REDUCE_ELEMS / BASE_N;
    static_assert(TOTAL_ELEMS % AIV_NUM == 0U, "output must divide across all AIV tasks");
    static_assert(TILE_ELEMS % REDUCE_ELEMS == 0U, "each output tile must divide into AIV chunks");
    static_assert(REDUCE_ELEMS % BASE_N == 0U, "AIV chunk must contain whole output rows");

    const uint32_t taskIdx = AscendC::GetBlockIdx();
    if (taskIdx >= AIV_NUM) {
        return;
    }

    const uint32_t tileIdx = taskIdx / CHUNKS_PER_TILE;
    const uint32_t chunkIdx = taskIdx % CHUNKS_PER_TILE;
    const uint32_t tileM = tileIdx / N_TILES;
    const uint32_t tileN = tileIdx % N_TILES;
    const uint32_t partialOffset = tileIdx * SPLIT_COUNT * TILE_ELEMS + chunkIdx * REDUCE_ELEMS;
    const uint32_t cOffset = (tileM * BASE_M + chunkIdx * ROWS_PER_CHUNK) * N + tileN * BASE_N;

    AscendC::GlobalTensor<float> partialGlobal;
    AscendC::GlobalTensor<C_TYPE> cGlobal;
    partialGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceGM) + partialOffset);
    cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ C_TYPE*>(cGM), TOTAL_ELEMS);

    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    AscendC::LocalTensor<float> partials = ubAlloc.Alloc<float>(SPLIT_COUNT * REDUCE_ELEMS);
    AscendC::LocalTensor<float> acc = ubAlloc.Alloc<float>(REDUCE_ELEMS);
    AscendC::LocalTensor<C_TYPE> out = ubAlloc.Alloc<C_TYPE>(REDUCE_ELEMS);

    AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(SPLIT_COUNT),
                                          static_cast<uint32_t>(REDUCE_ELEMS * sizeof(float)),
                                          static_cast<uint32_t>((TILE_ELEMS - REDUCE_ELEMS) * sizeof(float)), 0U, 0U};
    AscendC::DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0U};
    AscendC::DataCopyPad(partials, partialGlobal[0], copyParams, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    AscendC::Duplicate(acc, 0.0f, REDUCE_ELEMS);
    for (uint32_t split = 0U; split < SPLIT_COUNT; ++split) {
        AscendC::Add(acc, acc, partials[split * REDUCE_ELEMS], REDUCE_ELEMS);
    }
    AscendC::Cast(out, acc, AscendC::RoundMode::CAST_RINT, REDUCE_ELEMS);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

    AscendC::DataCopyExtParams outParams{static_cast<uint16_t>(ROWS_PER_CHUNK),
                                         static_cast<uint32_t>(BASE_N * sizeof(C_TYPE)), 0U,
                                         static_cast<uint32_t>((N - BASE_N) * sizeof(C_TYPE)), 0U};
    AscendC::DataCopyPad<C_TYPE>(cGlobal[cOffset], out, outParams);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <class A_TYPE, class B_TYPE>
__aicore__ inline void DispatchComputePartial(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR workspaceGM,
                                              const MatMulV3BasicTilingData& tilingData)
{
    const uint32_t mTiles = tilingData.m / BASE_M;
    const uint32_t nTiles = tilingData.n / BASE_N;
    const uint32_t splitCount = tilingData.k / K_PER_SPLIT;

    if (splitCount == 8U) {
        if (mTiles == 4U && nTiles == 1U) {
            ComputePartial<A_TYPE, B_TYPE, 8U, 4U, 1U>(aGM, bGM, workspaceGM);
        } else if (mTiles == 2U && nTiles == 2U) {
            ComputePartial<A_TYPE, B_TYPE, 8U, 2U, 2U>(aGM, bGM, workspaceGM);
        } else if (mTiles == 1U && nTiles == 4U) {
            ComputePartial<A_TYPE, B_TYPE, 8U, 1U, 4U>(aGM, bGM, workspaceGM);
        }
    } else if (splitCount == 16U) {
        if (mTiles == 2U && nTiles == 1U) {
            ComputePartial<A_TYPE, B_TYPE, 16U, 2U, 1U>(aGM, bGM, workspaceGM);
        } else if (mTiles == 1U && nTiles == 2U) {
            ComputePartial<A_TYPE, B_TYPE, 16U, 1U, 2U>(aGM, bGM, workspaceGM);
        }
    }
}

template <class C_TYPE>
__aicore__ inline void DispatchReducePartial(GM_ADDR workspaceGM, GM_ADDR cGM,
                                             const MatMulV3BasicTilingData& tilingData)
{
    const uint32_t mTiles = tilingData.m / BASE_M;
    const uint32_t nTiles = tilingData.n / BASE_N;
    const uint32_t splitCount = tilingData.k / K_PER_SPLIT;

    if (splitCount == 8U) {
        if (mTiles == 4U && nTiles == 1U) {
            ReducePartial<C_TYPE, 8U, 4U, 1U>(workspaceGM, cGM);
        } else if (mTiles == 2U && nTiles == 2U) {
            ReducePartial<C_TYPE, 8U, 2U, 2U>(workspaceGM, cGM);
        } else if (mTiles == 1U && nTiles == 4U) {
            ReducePartial<C_TYPE, 8U, 1U, 4U>(workspaceGM, cGM);
        }
    } else if (splitCount == 16U) {
        if (mTiles == 2U && nTiles == 1U) {
            ReducePartial<C_TYPE, 16U, 2U, 1U>(workspaceGM, cGM);
        } else if (mTiles == 1U && nTiles == 2U) {
            ReducePartial<C_TYPE, 16U, 1U, 2U>(workspaceGM, cGM);
        }
    }
}

} // namespace UnderfilledOutputSplitK

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT>
__aicore__ inline void MatMulUnderfilledOutputSplitKKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                           GM_ADDR workspaceGM,
                                                           const MatMulV3BasicTilingData& tilingData)
{
    (void)biasGM;
    static_assert(AscendC::IsSameType<A_TYPE, half>::value, "underfilled-output split-K path requires FP16 A");
    static_assert(AscendC::IsSameType<B_TYPE, half>::value, "underfilled-output split-K path requires FP16 B");
    static_assert(AscendC::IsSameType<C_TYPE, half>::value, "underfilled-output split-K path requires FP16 C");

    if ASCEND_IS_AIC {
        UnderfilledOutputSplitK::DispatchComputePartial<A_TYPE, B_TYPE>(aGM, bGM, workspaceGM, tilingData);
        AscendC::CrossCoreSetFlag<0, PIPE_FIX>(UnderfilledOutputSplitK::ALL_AIC_FLAG);
        AscendC::CrossCoreWaitFlag<0>(UnderfilledOutputSplitK::ALL_AIC_FLAG);
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(UnderfilledOutputSplitK::AIC_TO_AIV_FLAG);
    }

    if ASCEND_IS_AIV {
        AscendC::CrossCoreWaitFlag(UnderfilledOutputSplitK::AIC_TO_AIV_FLAG);
        UnderfilledOutputSplitK::DispatchReducePartial<C_TYPE>(workspaceGM, cGM, tilingData);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace MatmulV3Advanced
