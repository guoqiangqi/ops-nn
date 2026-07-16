/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * CrossCore synchronization contract for the AIC/AIV mixed kernel.
 */
#ifndef MUON_BMM_SCALE_ADD_SYNC_H_
#define MUON_BMM_SCALE_ADD_SYNC_H_

#include "kernel_operator.h"

using AscendC::GetSubBlockIdx;

namespace MuonBmmScaleAdd::Arch35 {

enum MuonSyncMode {
    SYNC_MODE4 = 4,
};

class MuonBmmScaleAddSync {
public:
    // Phase-0 provisional mapping.  The board micro-kernel must validate
    // mode, pipe and the +16 AIV1 offset before enabling production launch.
    static constexpr uint32_t READY_AIV0 = 3;
    static constexpr uint32_t READY_AIV1 = READY_AIV0 + 16;
    static constexpr uint32_t CONSUMED_AIV0 = 2;
    static constexpr uint32_t CONSUMED_AIV1 = CONSUMED_AIV0 + 16;

    __aicore__ inline void SetReady(uint32_t channel) const
    {
        if ASCEND_IS_AIC {
            AscendC::CrossCoreSetFlag<MuonSyncMode::SYNC_MODE4, PIPE_FIX>(ReadyId(channel));
        }
    }

    __aicore__ inline void WaitReady(uint32_t channel) const
    {
        if ASCEND_IS_AIV {
            AscendC::CrossCoreWaitFlag<MuonSyncMode::SYNC_MODE4, PIPE_V>(ReadyId(channel));
        }
    }

    __aicore__ inline void SetConsumed(uint32_t channel) const
    {
        if ASCEND_IS_AIV {
            AscendC::CrossCoreSetFlag<MuonSyncMode::SYNC_MODE4, PIPE_V>(ConsumedId(channel));
        }
    }

    __aicore__ inline void WaitConsumed(uint32_t channel) const
    {
        if ASCEND_IS_AIC {
            AscendC::CrossCoreWaitFlag<MuonSyncMode::SYNC_MODE4, PIPE_FIX>(ConsumedId(channel));
        }
    }

    __aicore__ inline void WaitConsumedBeforeFixpipe(uint64_t localTaskIndex) const
    {
        if ASCEND_IS_AIC {
            if (localTaskIndex != 0) {
                WaitConsumed(0);
                WaitConsumed(1);
            }
        }
    }

    __aicore__ inline void DrainLastConsumed(uint64_t localTaskCount) const
    {
        if ASCEND_IS_AIC {
            if (localTaskCount != 0) {
                WaitConsumed(0);
                WaitConsumed(1);
            }
        }
    }

    __aicore__ inline uint32_t CurrentAivChannel() const { return GetSubBlockIdx() == 0 ? 0U : 1U; }

private:
    __aicore__ inline uint32_t ReadyId(uint32_t channel) const { return channel == 0 ? READY_AIV0 : READY_AIV1; }

    __aicore__ inline uint32_t ConsumedId(uint32_t channel) const
    {
        return channel == 0 ? CONSUMED_AIV0 : CONSUMED_AIV1;
    }
};

} // namespace MuonBmmScaleAdd::Arch35

#endif // MUON_BMM_SCALE_ADD_SYNC_H_
