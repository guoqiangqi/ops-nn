/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef MUON_BMM_SCALE_ADD_BASIC_BLOCK_CONTROLLER_H_
#define MUON_BMM_SCALE_ADD_BASIC_BLOCK_CONTROLLER_H_

#include "kernel_operator.h"
#include "muon_bmm_scale_add_basic_block.h"
#include "muon_bmm_scale_add_block.h"

namespace MuonBmmScaleAdd::Arch35 {

template <bool HAS_BETA>
class MuonBmmScaleAddBasicBlockController {
public:
    __aicore__ inline void Init(__gm__ bfloat16_t* x1, __gm__ bfloat16_t* x2, __gm__ bfloat16_t* bias,
                                __gm__ bfloat16_t* y, const MuonBmmScaleAddTilingData* tiling)
    {
        tiling_ = tiling;
        block_.Init(tiling);
        basicBlock_.Init(x1, x2, bias, y, tiling);
    }

    __aicore__ inline void Process()
    {
        uint64_t localTaskIndex = 0;
        for (uint32_t round = 0; round < tiling_->roundNum; ++round) {
            if (block_.UpdateTask(round)) {
                basicBlock_.Compute(block_.Task(), localTaskIndex++);
            }
        }
        basicBlock_.End(localTaskIndex);
    }

private:
    const MuonBmmScaleAddTilingData* tiling_{nullptr};
    MuonBmmScaleAddBlock block_;
    MuonBmmScaleAddBasicBlock<HAS_BETA> basicBlock_;
};

} // namespace MuonBmmScaleAdd::Arch35

#endif // MUON_BMM_SCALE_ADD_BASIC_BLOCK_CONTROLLER_H_
