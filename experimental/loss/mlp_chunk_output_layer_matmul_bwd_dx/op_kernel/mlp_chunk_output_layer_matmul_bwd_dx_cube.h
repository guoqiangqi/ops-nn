/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CHUNK_OUTPUT_LAYER_MM_BWD_DX_H_
#define _MLP_CHUNK_OUTPUT_LAYER_MM_BWD_DX_H_

#include "kernel_tiling/kernel_tiling.h"
#define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"
#include "../inc/mlp_chunk_output_layer_utils.h"

using namespace mlp_utils;

template <typename MMType, typename AType, typename BType, typename CType, bool TransA = false, bool TransB = false>
class ChunkMatmulBwdDXCompute {
public:
    __aicore__ inline ChunkMatmulBwdDXCompute(MMType& mm)
        : mm_(mm){

          };
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace,
                                MlpChunkOutputLayerMatmulBwdDXTilingData& tiling, AscendC::TPipe* pipe)
    {
        this->pipe_ = pipe;
        this->tiling_ = tiling;
        this->aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(a));
        this->bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(b));
        this->cGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(c));

        this->blockDimM_ = ceil_div(tiling_.M, tiling_.singleM);
        this->blockDimN_ = ceil_div(tiling_.N, tiling_.singleN);
        this->subOffset_ = tiling_.M * tiling_.N;
        this->subBlockDims_ = blockDimM_ * blockDimN_;
        this->totalBlockDims_ = subBlockDims_;
    }

    __aicore__ inline void Process()
    {
        if (tiling_.useDiag) {
            this->diagonalOptProcess();
        } else {
            this->blockSwizzleProcess();
        }
    }

private:
    __aicore__ inline void blockSwizzleProcess()
    {
        auto coreIdx = AscendC::GetBlockIdx();
        auto clusterNum = tiling_.windowSize;
        auto dimM = blockDimM_;
        auto dimN = ceil_div(blockDimN_, clusterNum);

        uint32_t numBlocksPerCluster = dimM * dimN;
        uint32_t lastClusterNumBlocks = subBlockDims_ - numBlocksPerCluster * (clusterNum - 1);
        uint32_t lastClusterDimN = lastClusterNumBlocks / dimM;

        BlockIdx blk_idx{0, 0};

        for (int tile_idx = coreIdx; tile_idx < totalBlockDims_; tile_idx += tiling_.usedCoreNum) {
            uint32_t cluster_id = tile_idx / numBlocksPerCluster;
            uint32_t cluster_dim_id = tile_idx % numBlocksPerCluster;
            uint32_t rasterDimN = dimN;
            if (cluster_id == (clusterNum - 1)) {
                cluster_dim_id = tile_idx % lastClusterNumBlocks;
                rasterDimN = lastClusterDimN;
            }
            // Raster along N dimension
            blk_idx.m = cluster_dim_id / rasterDimN;
            blk_idx.n = cluster_dim_id % rasterDimN + cluster_id * dimN;
            Compute(blk_idx);
        }
    }

    __aicore__ inline void diagonalOptProcess()
    {
        auto coreIdx = AscendC::GetBlockIdx();
        auto windowSize = tiling_.windowSize;
        uint32_t thresholdM_dimN = windowSize * blockDimN_;
        BlockIdx blk_idx{0, 0};

        for (int tile_idx = coreIdx; tile_idx < totalBlockDims_; tile_idx += tiling_.usedCoreNum) {
            uint32_t curThresholdM = tile_idx >= AlignDown(subBlockDims_, thresholdM_dimN) ? blockDimM_ % windowSize :
                                                                                             windowSize;
            uint32_t curThresholdM_thresholdN = curThresholdM * windowSize;
            uint32_t curThresholdN = tile_idx % thresholdM_dimN >=
                                             AlignDown(curThresholdM * blockDimN_, curThresholdM_thresholdN) ?
                                         blockDimN_ % windowSize :
                                         windowSize;
            uint32_t localRelativeBlock = tile_idx % thresholdM_dimN % curThresholdM_thresholdN;
            blk_idx.m = localRelativeBlock % curThresholdM + tile_idx / thresholdM_dimN * windowSize;
            blk_idx.n = (localRelativeBlock + localRelativeBlock / LeastCommonMultiple(curThresholdM, curThresholdN)) %
                            curThresholdN +
                        tile_idx % thresholdM_dimN / curThresholdM_thresholdN * windowSize;
            Compute(blk_idx);
        }
    }

    __aicore__ inline void Compute(const BlockIdx& blockIdx)
    {
        auto curSingleN = tiling_.singleN;
        auto curN = blockIdx.n * curSingleN;
        // Predicate for last N
        if (blockIdx.n == (blockDimN_ - 1)) {
            curSingleN = tiling_.N - curN;
        }

        auto curSingleM = tiling_.singleM;
        auto curM = blockIdx.m * curSingleM;
        // Predicate for last M
        if (blockIdx.m == (blockDimM_ - 1)) {
            curSingleM = tiling_.M - curM;
        }

        auto aGmOffset = tiling_.transA ? curM : curM * tiling_.K;
        auto bGmOffset = tiling_.transB ? curN * tiling_.K : curN;
        auto cGmOffset = blockIdx.m * tiling_.singleM * tiling_.N + blockIdx.n * tiling_.singleN;
        // cGmOffset += loop_batch * subOffset_;

        mm_.SetOrgShape(tiling_.M, tiling_.N, tiling_.K);
        mm_.SetSingleShape(curSingleM, curSingleN, tiling_.K);

        for (int loop_idx = 0; loop_idx < tiling_.B; ++loop_idx) {
            uint32_t aGmLoopOffset = loop_idx * (tiling_.M * tiling_.K);
            uint32_t bGmLoopOffset = loop_idx * (tiling_.N * tiling_.K);
            mm_.SetTensorA(aGm_[aGmOffset + aGmLoopOffset], tiling_.transA);
            mm_.SetTensorB(bGm_[bGmOffset + bGmLoopOffset], tiling_.transB);
            if (loop_idx == 0) {
                mm_.template IterateAll<true>(cGm_[cGmOffset], /*enAtomic=*/0);
            } else {
                mm_.template IterateAll<true>(cGm_[cGmOffset], /*enAtomic=*/1);
            }
        }

        mm_.End();
    }

    AscendC::TPipe* pipe_;
    // MatmulType
    MMType& mm_;
    MlpChunkOutputLayerMatmulBwdDXTilingData tiling_;

    AscendC::GlobalTensor<AType> aGm_;
    AscendC::GlobalTensor<BType> bGm_;
    AscendC::GlobalTensor<CType> cGm_;

    uint32_t blockDimM_, blockDimN_, subOffset_, subBlockDims_, totalBlockDims_;
};

#endif // _MLP_CHUNK_OUTPUT_LAYER_MM_BWD_DX_H_
