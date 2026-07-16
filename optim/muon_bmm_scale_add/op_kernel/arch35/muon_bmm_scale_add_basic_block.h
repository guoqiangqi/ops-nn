/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef MUON_BMM_SCALE_ADD_BASIC_BLOCK_H_
#define MUON_BMM_SCALE_ADD_BASIC_BLOCK_H_

#include "kernel_operator.h"
#include "muon_bmm_scale_add_block.h"
#include "muon_bmm_scale_add_cube_compute.h"
#include "muon_bmm_scale_add_sync.h"
#include "muon_bmm_scale_add_vec_compute.h"

namespace MuonBmmScaleAdd::Arch35 {

template <bool HAS_BETA>
class MuonBmmScaleAddBasicBlock {
public:
    __aicore__ inline void Init(__gm__ bfloat16_t* x1, __gm__ bfloat16_t* x2, __gm__ bfloat16_t* bias,
                                __gm__ bfloat16_t* y, const MuonBmmScaleAddTilingData* tiling)
    {
        if ASCEND_IS_AIC {
            cube_.Init(x1, x2, tiling);
        } else {
            vec_.Init(bias, y, tiling);
        }
    }

    __aicore__ inline void Compute(const MuonBmmScaleAddTask& task, uint64_t localTaskIndex)
    {
        if ASCEND_IS_AIC {
            // L0C is single-buffered.  Do not let the next Fixpipe overwrite
            // either AIV accChunk before both AIVs consumed the prior task.
            sync_.WaitConsumedBeforeFixpipe(localTaskIndex);
            cube_.Compute(task);
            // AIV0/AIV1 must both consume a flag for every valid task,
            // including an empty second M slice at a tail block.
            sync_.SetReady(0);
            sync_.SetReady(1);
        } else {
            const uint32_t channel = sync_.CurrentAivChannel();
            sync_.WaitReady(channel);
            vec_.Compute(task, channel);
            sync_.SetConsumed(channel);
            vec_.Store(task, channel);
        }
    }

    __aicore__ inline void End(uint64_t localTaskCount)
    {
        if ASCEND_IS_AIC {
            sync_.DrainLastConsumed(localTaskCount);
            cube_.End();
        } else {
            vec_.End();
        }
    }

private:
    MuonBmmScaleAddSync sync_;
    MuonBmmScaleAddCubeCompute cube_;
    MuonBmmScaleAddVecCompute<HAS_BETA> vec_;
};

} // namespace MuonBmmScaleAdd::Arch35

#endif // MUON_BMM_SCALE_ADD_BASIC_BLOCK_H_
