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
 * \file kernel_matmul_fma_mul.h
 * \brief fp32高精度模式vector FMA矩阵乘kernel
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "lib/matmul_intf.h"

#include "../utils/common_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../utils/coord_utils.h"
#include "../utils/tensor_utils.h"
#include "../utils/status_utils.h"
#include "../block/block_mmad_fma_mul.h"
#include "../block/block_mmad_builder.h"
#include "../block/block_scheduler_utils.h"
#include "../block/block_scheduler_policy.h"
#include "../epilogue/block_epilogue_empty.h"

namespace Cmct {
namespace Gemm {
namespace Kernel {

template <class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_,
          typename Enable_ = void>
class KernelMatmulFmaMul {
    static_assert(AscendC::Std::always_false_v<BlockEpilogue_>,
                  "KernelMatmulFmaMul is not implemented for this BlockEpilogue");
};

template <class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_>
class KernelMatmulFmaMul<ProblemShape_, BlockMmadBuilder_, BlockEpilogue_, BlockScheduler_,
                         std::enable_if_t<std::is_same_v<BlockEpilogue_, Block::BlockEpilogueEmpty>>> {
public:
    __aicore__ inline KernelMatmulFmaMul() {}
    __aicore__ inline ~KernelMatmulFmaMul() {}

    using BlockMmadBuilder = BlockMmadBuilder_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;

    static constexpr bool transA = BlockMmadBuilder::transA;
    static constexpr bool transB = BlockMmadBuilder::transB;

    // schedulerOp
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename BlockMmadBuilder::L1TileShape, typename BlockMmadBuilder::L0TileShape, BlockScheduler,
        transA, transB>::SchedulerOp;
    // mmadOp
    using BlockMmadOp = typename BlockMmadBuilder::BlockMmadOp;
    using BlockMmadArguments = typename BlockMmadBuilder::Arguments;
    using BlockEpilogueArguments = typename BlockEpilogue::Arguments;
    using BlockMmadParams = typename BlockMmadBuilder::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;

    // come from cann
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    using AType = typename BlockMmadBuilder::AType;
    using BType = typename BlockMmadBuilder::BType;
    using CType = typename BlockMmadBuilder::CType;
    using BiasType = typename BlockMmadBuilder::BiasType;
    using TupleShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using ParamsShape = Shape<uint64_t, uint64_t, uint64_t>;

    // ND layout
    using NDLayout = AscendC::Layout<AscendC::Shape<int64_t, int64_t>, AscendC::Stride<int64_t, int64_t>>;

    // GM Tensor(类型随bin的DTYPE_X1/X2/Y/BIAS实例化: fp32高精度/int32直接乘共用本模板)
    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;

    // Shape
    TupleShape problemShape_{};
    uint64_t m_{0};
    uint64_t n_{0};
    uint64_t k_{0};
    uint64_t b_{0};
    bool hasBias_ = false;

    struct Arguments {
        ProblemShape problemShape;
        BlockMmadArguments mmadArgs;
        BlockEpilogueArguments epilogueArgs;
        Arguments() = default;
    };

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockEpilogueParams epilogueParams;
        BlockSchedulerParams schParams;
        Params() = default;
    };

    __aicore__ inline static TupleShape ToShapeTuple(const ProblemShape& shape)
    {
        return {shape.m, shape.n, shape.k, shape.b};
    }

    __aicore__ inline void Init(const Params& params)
    {
        problemShape_ = ToShapeTuple(params.problemShape);
        BlockMmadParams blockMmadParams_ = params.mmadParams;
        m_ = Get<MNK_M>(problemShape_);
        n_ = Get<MNK_N>(problemShape_);
        k_ = Get<MNK_K>(problemShape_);
        b_ = Get<MNK_B>(problemShape_);

        // Init GlobalTensor
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(blockMmadParams_.aGmAddr));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(blockMmadParams_.bGmAddr));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(blockMmadParams_.cGmAddr));
        if (blockMmadParams_.biasGmAddr != nullptr) {
            hasBias_ = true;
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasType*>(blockMmadParams_.biasGmAddr));
        }
    }

    __aicore__ inline void Run(const Params& params)
    {
        if ASCEND_IS_AIC {
            return;
        }
        // Instantiate mmadOp
        BlockMmadOp blockMmadOp;
        // Get blockIdx 这里是硬件获得的blockidx
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        // Get BlockNum 这里是rts获得的核数
        int64_t blockNum = AscendC::GetBlockNum();
        // Init
        Init(params);

        BlockSchedulerOp bs(params.problemShape, params.schParams);
        int64_t realBlockNum = bs.GetRealBlockNum();
        TupleShape blockInfo = bs.GetBlockInfo();
        TupleShape tailInfo = bs.GetTailInfo();
        uint64_t baseN = Get<MNK_N>(blockInfo);
        // 获取m分块数
        uint64_t mTileNum = Get<2>(blockInfo);
        // 获取n分块数
        uint64_t nTileNum = Get<3>(blockInfo);
        uint64_t tailN = Get<MNK_N>(tailInfo);
        // 获取k方向尾块大小
        uint64_t tailK = Get<MNK_K>(tailInfo);
        // 获取k方向切分轮次
        uint64_t loopK = Get<3>(tailInfo);
        if (curBlockIdx >= realBlockNum) {
            return;
        }
        blockMmadOp.Init(problemShape_, blockInfo, tailK, params.schParams.tilingData->baseK, loopK, hasBias_,
                         params.schParams.tilingData->mr, params.schParams.tilingData->ns,
                         params.schParams.tilingData->singleCoreK);
        int64_t tileNum = bs.GetTileNum();
        const int64_t batchNum = bs.GetBatchNum();
        const int64_t tilesPerBatch = mTileNum * nTileNum;
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum) {
            // batch-major展开: 每批内与2D完全一致(m-major/n-minor), 偏移仅叠加批基址
            const int64_t batchIdx = tileIdx / tilesPerBatch;
            const int64_t tileIdxInBatch = tileIdx % tilesPerBatch;
            int64_t tileIdxN = tileIdxInBatch % nTileNum;
            int64_t tileIdxM = tileIdxInBatch / nTileNum;
            // 尾波均摊: tile行数/行偏移按调度器查表(满波tile=baseM, 尾波tile=baseMTail, 末tile=余量)
            blockMmadOp.SetTailM(bs.TileRows(tileIdxM));
            if (tileIdxN == nTileNum - 1) {
                blockMmadOp.SetTailN(tailN);
            } else {
                blockMmadOp.SetTailN(baseN);
            }
            const int64_t rowOff = bs.TileRowOffset(tileIdxM);
            // batch基址: 每批矩阵GM内连续(transA存[k,m]取向批跨距k_*m_, transB存[n,k]取向批跨距n_*k_)
            const int64_t batchAOff = transA ? batchIdx * k_ * m_ : batchIdx * m_ * k_;
            const int64_t batchBOff = transB ? batchIdx * n_ * k_ : batchIdx * k_ * n_;
            const int64_t batchCOff = batchIdx * m_ * n_;
            int64_t offsetA;
            int64_t offsetB;
            if constexpr (transA) {
                // A为[k, m]行优先, m分块为列偏移(k分块行偏移由BlockMmad内CopyInA计算)
                offsetA = batchAOff + rowOff;
            } else {
                offsetA = batchAOff + rowOff * k_;
            }
            if constexpr (transB) {
                // B为[n, k]行优先, n分块为行偏移(k分块行内偏移由BlockMmad内CopyInB计算)
                offsetB = batchBOff + tileIdxN * baseN * k_;
            } else {
                // B为(k, n)行优先, n分块仅为行内偏移
                offsetB = batchBOff + tileIdxN * baseN;
            }
            int64_t offsetC = batchCOff + rowOff * n_ + tileIdxN * baseN;
            blockMmadOp(cGlobal_[offsetC], aGlobal_[offsetA], bGlobal_[offsetB],
                        hasBias_ ? biasGlobal_[tileIdxN * baseN] : biasGlobal_);
        }
    }

    __aicore__ inline void operator()(const Params& params) { Run(params); }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
