/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "../../mat_mul_v3/arch35/mat_mul_tiling_data.h"

namespace Cmct {
namespace Gemm {
namespace Block {

template <
    class ProblemShape_,
    class L1TileShape_,
    class L0TileShape_
>
class BlockSchedulerIterBatchBroadcastBuiltIn {
public:
    int64_t m_{0};
    int64_t n_{0};
    int64_t b_{0};
    int64_t k_{0};
    int64_t iterBatchL1_{1};
    int64_t iterBatchL0_{1};
    int64_t baseM_{16};
    int64_t baseN_{16};
    int64_t baseK_{16};
    int64_t isHf32_{0};
    int64_t innerBatch_{0};
    int64_t batchX3_{1};
    bool needNdDma_{false};
    L2CacheMode l2CacheDisable_{L2CacheMode::L2_CACHE_DEFAULT};
    int64_t broadcastAxisA_{4};
    int64_t broadcastAxisB_{4};
    int64_t aBatchDim0_{1};
    int64_t aBatchDim1_{1};
    int64_t aBatchDim2_{1};
    int64_t aBatchDim3_{1};
    int64_t bBatchDim0_{1};
    int64_t bBatchDim1_{1};
    int64_t bBatchDim2_{1};
    int64_t bBatchDim3_{1};
    int64_t cBatchDim0_{1};
    int64_t cBatchDim1_{1};
    int64_t cBatchDim2_{1};
    int64_t cBatchDim3_{1};

    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = Coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = ProblemShape_;

    struct Params {
        const BatchMatMulV3IterBatchBroadcastBasicTilingData* tilingData;
    };

public:
    __aicore__ inline BlockSchedulerIterBatchBroadcastBuiltIn(const ProblemShape& shape, int64_t blockIdx, int64_t blockNum,
                                                               const Params& params)
    {
        m_ = shape.m;
        n_ = shape.n;
        k_ = shape.k;
        b_ = shape.b;
        iterBatchL1_ = params.tilingData->iterBatchL1;
        iterBatchL0_ = params.tilingData->iterBatchL0;
        baseM_ = params.tilingData->baseM;
        baseN_ = params.tilingData->baseN;
        baseK_ = params.tilingData->baseK;
        isHf32_ = params.tilingData->isHf32;
        innerBatch_ = params.tilingData->innerBatch;
        l2CacheDisable_ = params.tilingData->l2CacheDisable;
        needNdDma_ = static_cast<bool>(params.tilingData->needNdDma);
        batchX3_ = params.tilingData->batchX3;
        broadcastAxisA_ = params.tilingData->broadcastAxisA;
        broadcastAxisB_ = params.tilingData->broadcastAxisB;
        aBatchDim0_ = params.tilingData->aBatchDim0;
        aBatchDim1_ = params.tilingData->aBatchDim1;
        aBatchDim2_ = params.tilingData->aBatchDim2;
        aBatchDim3_ = params.tilingData->aBatchDim3;
        bBatchDim0_ = params.tilingData->bBatchDim0;
        bBatchDim1_ = params.tilingData->bBatchDim1;
        bBatchDim2_ = params.tilingData->bBatchDim2;
        bBatchDim3_ = params.tilingData->bBatchDim3;
        cBatchDim0_ = params.tilingData->cBatchDim0;
        cBatchDim1_ = params.tilingData->cBatchDim1;
        cBatchDim2_ = params.tilingData->cBatchDim2;
        cBatchDim3_ = params.tilingData->cBatchDim3;
    }

    __aicore__ inline int64_t GetTileNum()
    {
        return MMV3DivCeil(b_, iterBatchL1_);
    }

    __aicore__ inline int64_t GetInnerBatch()
    {
        return innerBatch_;
    }

    __aicore__ inline Shape<int64_t, int64_t, int64_t, int64_t> GetIterBatchTuple()
    {
        return {iterBatchL1_, iterBatchL0_, broadcastAxisA_, broadcastAxisB_};
    }

    __aicore__ inline Shape<int64_t, int64_t, int64_t, int64_t> GetTileL0Tuple()
    {
        return {baseM_, baseN_, baseK_, 0};
    }

    __aicore__ inline int64_t GetHf32Flag()
    {
        return isHf32_;
    }

    __aicore__ inline int64_t GetBroadcastAxisA()
    {
        return broadcastAxisA_;
    }

    __aicore__ inline int64_t GetBroadcastAxisB()
    {
        return broadcastAxisB_;
    }

    __aicore__ inline int64_t GetABatchDim(int64_t axis)
    {
        if (axis == 0) return aBatchDim0_;
        if (axis == 1) return aBatchDim1_;
        if (axis == 2) return aBatchDim2_;
        return aBatchDim3_;
    }

    __aicore__ inline int64_t GetBBatchDim(int64_t axis)
    {
        if (axis == 0) return bBatchDim0_;
        if (axis == 1) return bBatchDim1_;
        if (axis == 2) return bBatchDim2_;
        return bBatchDim3_;
    }

    __aicore__ inline int64_t GetCBatchDim(int64_t axis)
    {
        if (axis == 0) return cBatchDim0_;
        if (axis == 1) return cBatchDim1_;
        if (axis == 2) return cBatchDim2_;
        return cBatchDim3_;
    }

    __aicore__ inline int64_t GetBlockNum(ProblemShape shape, int64_t blockNum)
    {
        int64_t tilingBlockNum = 0;
        if (b_ < blockNum) {
            tilingBlockNum = b_;
        } else {
            tilingBlockNum = blockNum;
        }
        return tilingBlockNum;
    }

    __aicore__ inline BlockShape GetBlockShape(int64_t tileIdx)
    {
        return {m_, n_, k_, b_};
    }

    __aicore__ inline BlockCoord GetBlockCoord(int64_t tileIdx)
    {
        return {0, 0, 0, tileIdx * iterBatchL1_};
    }

    __aicore__ inline bool GetAL2CacheDisable()
    {
        return (l2CacheDisable_ == L2CacheMode::ALL_L2_CACHE_DISABLE ||
                l2CacheDisable_ == L2CacheMode::A_L2_CACHE_DISABLE);
    }

    __aicore__ inline bool GetBL2CacheDisable()
    {
        return (l2CacheDisable_ == L2CacheMode::ALL_L2_CACHE_DISABLE ||
                l2CacheDisable_ == L2CacheMode::B_L2_CACHE_DISABLE);
    }

    __aicore__ inline bool GetNeedNdDma()
    {
        return needNdDma_;
    }

    __aicore__ inline int64_t GetBatchX3()
    {
        return batchX3_;
    }
};

template <
    class ProblemShape_,
    class L1TileShape_,
    class L0TileShape_,
    bool TransA_,
    bool TransB_>
struct BlockSchedulerSelector<
    ProblemShape_,
    L1TileShape_,
    L0TileShape_,
    Cmct::Gemm::BuiltInIterBatchBroadcastScheduler,
    TransA_,
    TransB_
> {
  using SchedulerOp = BlockSchedulerIterBatchBroadcastBuiltIn<ProblemShape_, L1TileShape_, L0TileShape_>;
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
