/**
 * Copyright (c) 2026 yiweiyun.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * Research spike for evaluating direct L0C-to-UB forwarding.
 * See the accompanying validation notes before enabling this path.
 */
#pragma once

namespace FusedLinearOnlineMaxSum::UbSpike {
using namespace AscendC;

constexpr uint32_t M = 128;
constexpr uint32_t N = 256;
constexpr uint32_t K = 64;
constexpr uint32_t HIDDEN = 1024;
constexpr uint32_t FRACTAL = 16;
constexpr uint32_t L0_EVENT_BASE = 6;
// Keep the two L0A stages in separate 32 KiB halves of the 950PR L0A.
constexpr uint32_t A2_STAGE_BYTES = 32 * 1024;
constexpr uint32_t A2_STAGE_ELEMENTS = A2_STAGE_BYTES / sizeof(bfloat16_t);
static_assert(M * K * sizeof(bfloat16_t) <= A2_STAGE_BYTES);
constexpr uint32_t BANK_ELEMENTS = M / 2 * N;
constexpr uint32_t BANK_BYTES = BANK_ELEMENTS * sizeof(float);
// Two logits banks plus the existing OnlineMaxSumProcess scratch layout.
constexpr uint32_t MIN_UB_BYTES = 144 * 1024;
constexpr FixpipeConfig ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};

__aicore__ inline void WaitFree(uint64_t bank)
{
    if (bank == 0) {
        CrossCoreWaitFlag<0x2, PIPE_FIX>(9);
    } else {
        CrossCoreWaitFlag<0x2, PIPE_FIX>(11);
    }
}

__aicore__ inline void WaitReady(uint64_t bank)
{
    if (bank == 0) {
        CrossCoreWaitFlag(8);
    } else {
        CrossCoreWaitFlag(10);
    }
}

__aicore__ inline void Release(uint64_t bank)
{
    if (bank == 0) {
        CrossCoreSetFlag<0x2, PIPE_V>(9);
    } else {
        CrossCoreSetFlag<0x2, PIPE_V>(11);
    }
}

class CubeProducer {
public:
    __aicore__ inline void Init(GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> weight, TPipe& pipe)
    {
        xGm_ = x;
        wGm_ = weight;
        pipe.InitBuffer(a1Buf_, 2 * M * K * sizeof(bfloat16_t));
        pipe.InitBuffer(b1Buf_, 2 * N * K * sizeof(bfloat16_t));
        pipe.InitBuffer(a2Buf_, 2 * A2_STAGE_BYTES);
        pipe.InitBuffer(b2Buf_, 2 * N * K * sizeof(bfloat16_t));
        pipe.InitBuffer(cBuf_, M * N * sizeof(float));
        a1_ = a1Buf_.Get<bfloat16_t>();
        b1_ = b1Buf_.Get<bfloat16_t>();
        a2_ = a2Buf_.Get<bfloat16_t>();
        b2_ = b2Buf_.Get<bfloat16_t>();
        c_ = cBuf_.Get<float>();
        SetMMRowMajor();

        // Each stage starts free. The producer leaves these credits available
        // after every Compute, so the same event IDs can be reused next tile.
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(L0_EVENT_BASE));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(L0_EVENT_BASE + 1U));
    }

    __aicore__ inline void Compute(uint64_t xOffset, uint64_t wOffset)
    {
        const Nd2NzParams copyA{1, M, K, 0, HIDDEN, M, 1, 0};
        const Nd2NzParams copyB{1, N, K, 0, HIDDEN, N, 1, 0};
        const LoadData2DParamsV2 loadA{0, 0, M / FRACTAL, K / FRACTAL,
                                      M / FRACTAL, M / FRACTAL, false, 0};
        const LoadData2DParamsV2 loadB{0, 0, N / FRACTAL, K / FRACTAL,
                                      N / FRACTAL, N / FRACTAL, false, 0};

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        DataCopy(a1_, xGm_[xOffset], copyA);
        DataCopy(b1_, wGm_[wOffset], copyB);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        for (uint32_t depth = 0; depth < HIDDEN; depth += K) {
            const uint32_t stage = depth / K & 1U;
            const auto stageEvent = static_cast<event_t>(stage);
            const auto l0Event = static_cast<event_t>(stage + L0_EVENT_BASE);
            const uint32_t nextDepth = depth + K;
            const bool finalPanel = nextDepth == HIDDEN;
            if (!finalPanel) {
                const uint32_t nextStage = stage ^ 1U;
                const auto nextEvent = static_cast<event_t>(nextStage);
                WaitFlag<HardEvent::MTE1_MTE2>(nextEvent);
                DataCopy(a1_[nextStage * M * K], xGm_[xOffset + nextDepth], copyA);
                DataCopy(b1_[nextStage * N * K], wGm_[wOffset + nextDepth], copyB);
                SetFlag<HardEvent::MTE2_MTE1>(nextEvent);
            }

            WaitFlag<HardEvent::MTE2_MTE1>(stageEvent);
            WaitFlag<HardEvent::M_MTE1>(l0Event);
            LoadData(a2_[stage * A2_STAGE_ELEMENTS], a1_[stage * M * K], loadA);
            LoadData(b2_[stage * N * K], b1_[stage * N * K], loadB);
            SetFlag<HardEvent::MTE1_M>(l0Event);
            SetFlag<HardEvent::MTE1_MTE2>(stageEvent);

            WaitFlag<HardEvent::MTE1_M>(l0Event);
            const MmadParams params{M, N, K, static_cast<uint8_t>(finalPanel ? 3 : 2), false, depth == 0};
            Mmad(c_, a2_[stage * A2_STAGE_ELEMENTS], b2_[stage * N * K], params);
            SetFlag<HardEvent::M_MTE1>(l0Event);
        }

        // Publish uses Fixpipe on this single L0C buffer. Wait for the last
        // Mmad before allowing that pipeline to read its result.
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    }

    __aicore__ inline void Publish(uint64_t bank)
    {
        // The AIV's first TBuf spans UB from offset zero. Match its two
        // reserved banks. This descriptor is a remote destination for Fixpipe.
        LocalTensor<float> peerUb(TPosition::VECIN, bank * BANK_BYTES, BANK_ELEMENTS);
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> params{};
        params.mSize = M;
        params.nSize = N;
        params.srcStride = M;
        params.dstStride = N;
        params.dualDstCtl = 0b01;
        params.unitFlag = 3;
        Fixpipe<float, float, ROW_MAJOR_UB>(peerUb, c_, params);
        if (bank == 0) {
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        } else {
            CrossCoreSetFlag<0x2, PIPE_FIX>(10);
        }
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    }

private:
    TBuf<TPosition::A1> a1Buf_;
    TBuf<TPosition::B1> b1Buf_;
    TBuf<TPosition::A2> a2Buf_;
    TBuf<TPosition::B2> b2Buf_;
    TBuf<TPosition::CO1> cBuf_;
    GlobalTensor<bfloat16_t> xGm_;
    GlobalTensor<bfloat16_t> wGm_;
    LocalTensor<bfloat16_t> a1_;
    LocalTensor<bfloat16_t> b1_;
    LocalTensor<bfloat16_t> a2_;
    LocalTensor<bfloat16_t> b2_;
    LocalTensor<float> c_;
};
} // namespace FusedLinearOnlineMaxSum::UbSpike
