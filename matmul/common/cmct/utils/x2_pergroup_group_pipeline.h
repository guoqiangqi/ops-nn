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
 * \file x2_pergroup_group_pipeline.h
 * \brief Shared FIX/Vector slot ownership; lifecycle is managed by Kernel.
 */
#pragma once
#include "qbmm_x2_pergroup_utils.h"

namespace Cmct {
namespace Gemm {

// Kernel owns the lifecycle. FIX acquires/commits writable slots; Vector waits
// for committed data and releases a slot after its final read. Pair reduction
// gives one credit ownership of two FP16 results, including an odd final group.
class X2PerGroupPipeline {
public:
    static constexpr uint8_t SLOT_COUNT = 2U;
    static constexpr uint8_t GROUPS_PER_BATCH = 2U;
    static constexpr uint8_t MAX_RESULT_SLOTS = SLOT_COUNT * GROUPS_PER_BATCH;

    struct Params {
        bool pairReduction{false};
        uint64_t groupCount{0};
    };

    __aicore__ inline void Init(const Params& params, AscendC::TPipe* pipe)
    {
        pipe_ = pipe;
        pairReduction_ = params.pairReduction;
        groupCount_ = params.groupCount;
        for (uint8_t slot = 0; slot < SLOT_COUNT; ++slot) {
            inputReadyEvent_[slot] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
            slotReadDoneEvent_[slot] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
        }
    }

    __aicore__ inline void Begin()
    {
        // Idle cores seed and drain the same two credits without waiting for data.
        for (uint8_t slot = 0; slot < SLOT_COUNT; ++slot) {
            NotifyCredit(slot);
        }
    }

    // All producer/consumer interfaces take a group index. For pair reduction,
    // consumers pass the pair's first group; one credit owns both result slots.
    __aicore__ inline uint8_t GetResultSlot(uint64_t group) const
    {
        return static_cast<uint8_t>(group % GetResultSlotCount());
    }

    __aicore__ inline uint8_t GetResultSlotCount() const
    {
        return pairReduction_ ? MAX_RESULT_SLOTS : SLOT_COUNT;
    }

    // FIX owns the result storage after this wait. The second group of a pair
    // uses the same credit, without waiting for another consumer release.
    __aicore__ inline void Acquire(uint64_t group)
    {
        if (!pairReduction_ || group % GROUPS_PER_BATCH == 0UL) {
            WaitCredit(CreditSlot(group));
        }
    }

    // Publish only after the complete pair (or odd final group) reaches FIX.
    __aicore__ inline void Commit(uint64_t group)
    {
        if (!pairReduction_ || (group + 1UL) % GROUPS_PER_BATCH == 0UL ||
            group + 1UL == groupCount_) {
            SetCvFlag<PIPE_FIX, VECTOR_PIPE>(CUBE2VEC_FLAG + CreditSlot(group));
        }
    }

    // Vector may read the result storage after the matching FIX commit.
    __aicore__ inline void Wait(uint64_t group)
    {
        const uint8_t slot = CreditSlot(group);
        WaitCvFlag<PIPE_FIX, VECTOR_PIPE>(CUBE2VEC_FLAG + slot);
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5102)
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
#endif
    }

    // Queue the credit on Vector after its final read, preserving overlap with FIX.
    __aicore__ inline void Release(uint64_t group)
    {
        const uint8_t slot = CreditSlot(group);
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5102)
        // The relay orders the credit after Vector's final input read.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
#endif
        NotifyCredit(slot);
    }

    __aicore__ inline void BeforeBiasOverwrite()
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        // Bias writes slot zero through MTE2, which needs its own V->MTE2 fence.
        const auto biasReadDone = pipe_->FetchEventID<AscendC::HardEvent::V_MTE2>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(biasReadDone);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(biasReadDone);
#endif
    }

    __aicore__ inline void WaitBiasReady()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
    }

    __aicore__ inline void Drain()
    {
        // Reclaim all writable credits before Kernel ends the pipeline lifecycle.
        for (uint8_t slot = 0; slot < SLOT_COUNT; ++slot) {
            WaitCredit(slot);
        }
    }

    __aicore__ inline void End()
    {
        // Called after Epilogue drains its Vector work and asynchronous output.
        for (uint8_t slot = 0; slot < SLOT_COUNT; ++slot) {
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
        }
    }

private:
    // Scale owns IDs 0/1; SDK reserves 6/7. Retain the existing ring IDs.
    static constexpr uint16_t VEC2CUBE_FLAG = 2U;
    static constexpr uint16_t CUBE2VEC_FLAG = 4U;
    static_assert(SLOT_COUNT > 0U && VEC2CUBE_FLAG >= 2U &&
                  VEC2CUBE_FLAG + SLOT_COUNT <= CUBE2VEC_FLAG && CUBE2VEC_FLAG + SLOT_COUNT <= 6U,
                  "fusion ring events must avoid scale IDs 0/1 and SDK IDs 6/7");
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
    static constexpr pipe_t VECTOR_PIPE = PIPE_V;
#else
    static constexpr pipe_t VECTOR_PIPE = PIPE_MTE2;
#endif

    template <pipe_t SrcPipe, pipe_t DstPipe>
    __aicore__ inline void SetCvFlag(uint16_t flagId)
    {
        AscendC::TQueSync<SrcPipe, DstPipe> sync;
        sync.SetFlag(flagId);
    }

    template <pipe_t SrcPipe, pipe_t DstPipe>
    __aicore__ inline void WaitCvFlag(uint16_t flagId)
    {
        AscendC::TQueSync<SrcPipe, DstPipe> sync;
        sync.WaitFlag(flagId);
    }

    __aicore__ inline uint8_t CreditSlot(uint64_t group) const
    {
        const uint64_t batch = pairReduction_ ? group / GROUPS_PER_BATCH : group;
        return static_cast<uint8_t>(batch % SLOT_COUNT);
    }

    __aicore__ inline void NotifyCredit(uint8_t slot)
    {
        SetCvFlag<VECTOR_PIPE, PIPE_FIX>(VEC2CUBE_FLAG + slot);
    }

    __aicore__ inline void WaitCredit(uint8_t slot)
    {
        WaitCvFlag<VECTOR_PIPE, PIPE_FIX>(VEC2CUBE_FLAG + slot);
    }

    AscendC::TPipe* pipe_{nullptr};
    bool pairReduction_{false};
    uint64_t groupCount_{0};
    AscendC::TEventID inputReadyEvent_[SLOT_COUNT]{};
    AscendC::TEventID slotReadDoneEvent_[SLOT_COUNT]{};
};

} // namespace Gemm
} // namespace Cmct
