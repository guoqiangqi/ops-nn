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
    // In MIX 1AIC:2AIV mode, the AIC addresses AIV0/AIV1 with base/base+16,
    // while each AIV addresses its own local flag bank with the base ID.
    static constexpr uint32_t AIV1_FLAG_OFFSET = 16;
    static constexpr uint32_t READY_BASE_ID = 3;
    static constexpr uint32_t CONSUMED_BASE_ID = 2;

    __aicore__ inline void SetReady(uint32_t channel) const
    {
        if ASCEND_IS_AIC {
            AscendC::CrossCoreSetFlag<MuonSyncMode::SYNC_MODE4, PIPE_FIX>(AicPeerReadyId(channel));
        }
    }

    __aicore__ inline void WaitReady(uint32_t channel) const
    {
        if ASCEND_IS_AIV {
            (void)channel;
            AscendC::CrossCoreWaitFlag<MuonSyncMode::SYNC_MODE4, PIPE_V>(AivLocalReadyId());
        }
    }

    __aicore__ inline void SetConsumed(uint32_t channel) const
    {
        if ASCEND_IS_AIV {
            (void)channel;
            AscendC::CrossCoreSetFlag<MuonSyncMode::SYNC_MODE4, PIPE_V>(AivLocalConsumedId());
        }
    }

    __aicore__ inline void WaitConsumed(uint32_t channel) const
    {
        if ASCEND_IS_AIC {
            AscendC::CrossCoreWaitFlag<MuonSyncMode::SYNC_MODE4, PIPE_FIX>(AicPeerConsumedId(channel));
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
    __aicore__ inline uint32_t AicPeerReadyId(uint32_t channel) const
    {
        return READY_BASE_ID + (channel == 0 ? 0 : AIV1_FLAG_OFFSET);
    }

    __aicore__ inline uint32_t AivLocalReadyId() const { return READY_BASE_ID; }

    __aicore__ inline uint32_t AicPeerConsumedId(uint32_t channel) const
    {
        return CONSUMED_BASE_ID + (channel == 0 ? 0 : AIV1_FLAG_OFFSET);
    }

    __aicore__ inline uint32_t AivLocalConsumedId() const { return CONSUMED_BASE_ID; }
};

} // namespace MuonBmmScaleAdd::Arch35

#endif // MUON_BMM_SCALE_ADD_SYNC_H_
