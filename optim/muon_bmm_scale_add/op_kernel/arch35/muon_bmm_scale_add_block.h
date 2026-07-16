/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef MUON_BMM_SCALE_ADD_BLOCK_H_
#define MUON_BMM_SCALE_ADD_BLOCK_H_

#include <cstdint>

#include "kernel_operator.h"
#include "muon_bmm_scale_add_tiling_data.h"

using AscendC::GetBlockIdx;
using AscendC::GetTaskRation;

namespace MuonBmmScaleAdd::Arch35 {

struct MuonBmmScaleAddTask {
    uint64_t taskIndex{0};
    uint64_t batchIndex{0};
    uint32_t mBlockIndex{0};
    uint32_t nBlockIndex{0};
    uint64_t mOffset{0};
    uint64_t nOffset{0};
    uint32_t mSize{0};
    uint32_t nSize{0};
    uint64_t x1Base{0};
    uint64_t x2Base{0};
    uint64_t biasBase{0};
    uint64_t yBase{0};
};

class MuonBmmScaleAddBlock {
public:
    __aicore__ inline void Init(const MuonBmmScaleAddTilingData* tiling)
    {
        tiling_ = tiling;
        logicalCoreId_ = GetBlockIdx();
        if ASCEND_IS_AIV {
            logicalCoreId_ /= GetTaskRation();
        }
    }

    __aicore__ inline bool UpdateTask(uint32_t round)
    {
        task_.taskIndex = static_cast<uint64_t>(logicalCoreId_) + static_cast<uint64_t>(round) * tiling_->activeCoreNum;
        if (task_.taskIndex >= tiling_->taskNum) {
            return false;
        }

        const uint64_t matrixTaskCount = static_cast<uint64_t>(tiling_->mBlockNum) * tiling_->nBlockNum;
        task_.batchIndex = task_.taskIndex / matrixTaskCount;
        const uint64_t matrixIndex = task_.taskIndex % matrixTaskCount;
        DecodeAsw(matrixIndex, task_.mBlockIndex, task_.nBlockIndex);

        task_.mOffset = static_cast<uint64_t>(task_.mBlockIndex) * tiling_->mTile;
        task_.nOffset = static_cast<uint64_t>(task_.nBlockIndex) * tiling_->nTile;
        task_.mSize = static_cast<uint32_t>(Min(tiling_->mTile, tiling_->m - task_.mOffset));
        task_.nSize = static_cast<uint32_t>(Min(tiling_->nTile, tiling_->n - task_.nOffset));

        task_.x1Base = (task_.batchIndex * tiling_->m + task_.mOffset) * tiling_->k;
        task_.x2Base = (task_.batchIndex * tiling_->k) * tiling_->n + task_.nOffset;
        task_.biasBase = (task_.batchIndex * tiling_->m + task_.mOffset) * tiling_->n + task_.nOffset;
        task_.yBase = task_.biasBase;
        return true;
    }

    __aicore__ inline const MuonBmmScaleAddTask& Task() const { return task_; }

private:
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const { return lhs < rhs ? lhs : rhs; }

    __aicore__ inline void DecodeAsw(uint64_t index, uint32_t& mIndex, uint32_t& nIndex) const
    {
        const uint64_t window = tiling_->aswWindowLen < tiling_->mBlockNum ? tiling_->aswWindowLen : tiling_->mBlockNum;
        const uint64_t mainRows = tiling_->mBlockNum / window - 1;
        const uint64_t tailWindow = tiling_->mBlockNum - mainRows * window;
        const uint64_t mainTasks = mainRows * tiling_->nBlockNum * window;
        uint64_t row = 0;
        if (index < mainTasks) {
            row = index / (tiling_->nBlockNum * window);
            mIndex = static_cast<uint32_t>(row * window + index % window);
            nIndex = static_cast<uint32_t>((index / window) % tiling_->nBlockNum);
        } else {
            const uint64_t tailIndex = index - mainTasks;
            row = mainRows;
            mIndex = static_cast<uint32_t>(mainRows * window + tailIndex % tailWindow);
            nIndex = static_cast<uint32_t>((tailIndex / tailWindow) % tiling_->nBlockNum);
        }
        if ((row & 1U) != 0U) {
            nIndex = tiling_->nBlockNum - 1U - nIndex;
        }
    }

    const MuonBmmScaleAddTilingData* tiling_{nullptr};
    MuonBmmScaleAddTask task_{};
    uint32_t logicalCoreId_{0};
};

} // namespace MuonBmmScaleAdd::Arch35

#endif // MUON_BMM_SCALE_ADD_BLOCK_H_
