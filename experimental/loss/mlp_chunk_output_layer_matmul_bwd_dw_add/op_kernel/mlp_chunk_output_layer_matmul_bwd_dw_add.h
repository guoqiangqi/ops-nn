/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// #include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
// #define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"
#include "../inc/mlp_chunk_output_layer_utils.h"

using namespace mlp_utils;

template <typename MMType, typename AType, typename BType, typename CType, bool TransA = false, bool TransB = false>
class ChunkMatmulBwdDWAddCompute {
public:
    __aicore__ inline ChunkMatmulBwdDWAddCompute(MMType& mm)
        : mm_(mm){

          };
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR workspace,
                                MlpChunkOutputLayerMatmulBwdDWAddTilingData& tiling, AscendC::TPipe* pipe)
    {
        this->pipe_ = pipe;
        this->tiling_ = tiling;
        this->aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(a));
        this->bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(b));
        this->cGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(c)); // bias
        // this->dGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(d));//y

        // 为矩阵乘法结果分配全局内存工作区
        this->mmResGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));

        // 初始化UB缓冲区
        pipe_->InitBuffer(this->mmTBuf_, NUMS_PER_ADD * sizeof(float));
        pipe_->InitBuffer(this->dTBuf_, NUMS_PER_ADD * sizeof(CType));

        // BF16计算需要额外的FP32缓冲区
        if constexpr (sizeof(CType) != 4) {
            // pipe_->InitBuffer(this->mmCastTBuf_, NUMS_PER_ADD * sizeof(float));
            pipe_->InitBuffer(this->dCastTBuf_, NUMS_PER_ADD * sizeof(float));
        }

        this->blockDimM_ = ceil_div(tiling_.M, tiling_.singleM);
        this->blockDimN_ = ceil_div(tiling_.N, tiling_.singleN);
        this->subOffset_ = tiling_.M * tiling_.N;
        this->subBlockDims_ = blockDimM_ * blockDimN_;
        this->totalBlockDims_ = subBlockDims_ * tiling_.B;
    }

    __aicore__ inline void Process()
    {
        if (AscendC::GetBlockIdx() >= tiling_.usedCoreNum) {
            return;
        }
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
            uint32_t sub_tile_idx = tile_idx % subBlockDims_;
            uint32_t loop_batch = tile_idx / subBlockDims_;
            uint32_t cluster_id = sub_tile_idx / numBlocksPerCluster;
            uint32_t cluster_dim_id = sub_tile_idx % numBlocksPerCluster;
            uint32_t rasterDimN = dimN;
            if (cluster_id == (clusterNum - 1)) {
                cluster_dim_id = sub_tile_idx % lastClusterNumBlocks;
                rasterDimN = lastClusterDimN;
            }
            // Raster along N dimension
            blk_idx.m = cluster_dim_id / rasterDimN;
            blk_idx.n = cluster_dim_id % rasterDimN + cluster_id * dimN;
            Compute(blk_idx, loop_batch);
        }
    }

    __aicore__ inline void diagonalOptProcess()
    {
        auto coreIdx = AscendC::GetBlockIdx();
        auto windowSize = tiling_.windowSize;
        uint32_t thresholdM_dimN = windowSize * blockDimN_;
        BlockIdx blk_idx{0, 0};

        for (int tile_idx = coreIdx; tile_idx < totalBlockDims_; tile_idx += tiling_.usedCoreNum) {
            uint32_t sub_tile_idx = tile_idx % subBlockDims_;
            uint32_t loop_batch = tile_idx / subBlockDims_;
            uint32_t curThresholdM = sub_tile_idx >= AlignDown(subBlockDims_, thresholdM_dimN) ?
                                         blockDimM_ % windowSize :
                                         windowSize;
            uint32_t curThresholdM_thresholdN = curThresholdM * windowSize;
            uint32_t curThresholdN = sub_tile_idx % thresholdM_dimN >=
                                             AlignDown(curThresholdM * blockDimN_, curThresholdM_thresholdN) ?
                                         blockDimN_ % windowSize :
                                         windowSize;
            uint32_t localRelativeBlock = sub_tile_idx % thresholdM_dimN % curThresholdM_thresholdN;
            blk_idx.m = localRelativeBlock % curThresholdM + sub_tile_idx / thresholdM_dimN * windowSize;
            blk_idx.n = (localRelativeBlock + localRelativeBlock / LeastCommonMultiple(curThresholdM, curThresholdN)) %
                            curThresholdN +
                        sub_tile_idx % thresholdM_dimN / curThresholdM_thresholdN * windowSize;
            Compute(blk_idx, loop_batch);
        }
    }

    // GM到UB
    template <typename T>
    __aicore__ inline void EpilogueCopyIn(const AscendC::LocalTensor<T>& dst, const AscendC::GlobalTensor<T>& src,
                                          uint32_t blockCount, uint32_t blockLen, uint32_t srcStride, uint32_t rPadding)
    {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = static_cast<uint16_t>(blockCount);
        copyParams.blockLen = blockLen;
        copyParams.srcStride = srcStride;
        copyParams.dstStride = 0;

        AscendC::DataCopyPadExtParams<T> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.paddingValue = 0;
        padParams.rightPadding = rPadding;

        AscendC::DataCopyPad(dst, src, copyParams, padParams);
    }

    // UB到GM
    template <typename T>
    __aicore__ inline void EpilogueCopyOut(const AscendC::GlobalTensor<T>& dst, const AscendC::LocalTensor<T>& src,
                                           uint32_t blockCount, uint32_t blockLen, uint32_t dstStride)
    {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = static_cast<uint16_t>(blockCount);
        copyParams.blockLen = blockLen;
        copyParams.srcStride = 0;
        copyParams.dstStride = dstStride;

        AscendC::DataCopyPad(dst, src, copyParams);
    }

    // 加法后处理逻辑
    __aicore__ inline void EpilogueAdd(const BlockIdx& blockIdx, uint32_t cGmOffset, uint32_t dGmOffset,
                                       uint32_t workspaceOffset, uint32_t curSingleM, uint32_t curSingleN)
    {
        auto curSingleNAligned = (curSingleN + NUMS_FLOAT_PER_BLK - 1) / NUMS_FLOAT_PER_BLK * NUMS_FLOAT_PER_BLK;
        auto rowsPerLoop = NUMS_PER_ADD / curSingleNAligned;
        auto loopCount = (curSingleM + rowsPerLoop - 1) / rowsPerLoop;
        auto rowsTailPerLoop = curSingleM - (loopCount - 1) * rowsPerLoop;
        for (int i = 0; i < loopCount; ++i) {
            if (i > 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventMTE3_MTE2);
            }

            uint32_t offsetM = i * rowsPerLoop;
            uint32_t curRows = (i == loopCount - 1) ? rowsTailPerLoop : rowsPerLoop;
            uint32_t elemNum = curRows * curSingleNAligned;

            AscendC::LocalTensor<float> mmUbTensor = mmTBuf_.Get<float>(elemNum);
            // 从workspace复制矩阵乘法结果到UB
            this->EpilogueCopyIn(/*dst=*/mmUbTensor,
                                 /*src=*/mmResGm_[workspaceOffset + offsetM * tiling_.singleN],
                                 /*blockCount=*/curRows,
                                 /*blockLen=*/curSingleN * sizeof(float),
                                 /*srcStride=*/(tiling_.singleN - curSingleN) * sizeof(float),
                                 /*rPadding=*/curSingleNAligned - curSingleN);
            // if(AscendC::GetBlockIdx() == 10){
            //     AscendC::PRINTF("\nmmUBT (%d:%d), %d, %d, %f, %f, %f\n", blockIdx.m, blockIdx.n, elemNum, curRows,
            //     mmUbTensor.GetValue(0), mmUbTensor.GetValue(1), mmUbTensor.GetValue(2));
            // }
            // AscendC::PRINTF("cGm_: (%d:%d), %f, %f, %f\n", blockIdx.m, blockIdx.n, cGm_.GetValue(0),
            // cGm_.GetValue(1), cGm_.GetValue(2)); 从GM复制D矩阵到UB if(AscendC::GetBlockIdx() == 0){
            //     AscendC::PRINTF("dGm_: (%d:%d), %d, %d, %f, %f, %f\n", blockIdx.m, blockIdx.n, elemNum, curRows,
            //     dGm_.GetValue(0), dGm_.GetValue(1), dGm_.GetValue(2));
            // }
            AscendC::LocalTensor<CType> dUbTensor = dTBuf_.Get<CType>(elemNum);
            this->EpilogueCopyIn(/*dst=*/dUbTensor,
                                 /*src=*/cGm_[dGmOffset + offsetM * tiling_.N],
                                 /*blockCount=*/curRows,
                                 /*blockLen=*/curSingleN * sizeof(CType),
                                 /*srcStride=*/(tiling_.N - curSingleN) * sizeof(CType),
                                 /*rPadding=*/curSingleNAligned - curSingleN);
            // if(AscendC::GetBlockIdx() == 0){
            //     AscendC::PRINTF("dubT(bias) (%d:%d), %d, %d, %f, %f, %f\n", blockIdx.m, blockIdx.n, elemNum, curRows,
            //     dUbTensor.GetValue(0), dUbTensor.GetValue(1), dUbTensor.GetValue(2));
            // }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventMTE2_V);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventMTE2_V);

            // 处理BF16或FP32计算
            AscendC::LocalTensor<float> dTensor;
            // AscendC::LocalTensor<CType> resultTensor = dTBuf_.Get<CType>(elemNum);

            if constexpr (sizeof(CType) == 2) { // BF16情况
                // mmResTensor = mmCastTBuf_.Get<float>(elemNum);
                // AscendC::PipeBarrier<PIPE_V>();
                // AscendC::Cast(mmResTensor, mmUbTensor, AscendC::RoundMode::CAST_NONE, elemNum);

                dTensor = dCastTBuf_.Get<float>(elemNum);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(dTensor, dUbTensor, AscendC::RoundMode::CAST_NONE, elemNum);
                // if(AscendC::GetBlockIdx() == 10){
                //     AscendC::PRINTF("dT(bias) (%d:%d), %d, %d, %f, %f, %f\n", blockIdx.m, blockIdx.n, elemNum,
                //     curRows, dTensor.GetValue(0), dTensor.GetValue(1), dTensor.GetValue(2));
                // }
                // 执行加法
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(dTensor, mmUbTensor, dTensor, elemNum);
                // if(AscendC::GetBlockIdx() == 10){
                //     AscendC::PRINTF("dT(aft add) (%d:%d), %d, %d, %f, %f, %f\n", blockIdx.m, blockIdx.n, elemNum,
                //     curRows, dTensor.GetValue(0), dTensor.GetValue(1), dTensor.GetValue(2));
                // }
                // 转回BF16
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(dUbTensor, dTensor, AscendC::RoundMode::CAST_RINT, elemNum);
                // if(AscendC::GetBlockIdx() == 10){
                //     AscendC::PRINTF("resuT (%d:%d), %d, %d, %f, %f, %f\n", blockIdx.m, blockIdx.n, elemNum, curRows,
                //     resultTensor.GetValue(0), resultTensor.GetValue(1), resultTensor.GetValue(2));
                // }
            } else { // FP32情况
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(dUbTensor, mmUbTensor, dUbTensor, elemNum);
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventV_MTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventV_MTE3);

            // 结果写回GM
            this->EpilogueCopyOut(/*dst=*/cGm_[dGmOffset + offsetM * tiling_.N],
                                  /*src=*/dUbTensor,
                                  /*blockCount=*/curRows,
                                  /*blockLen=*/curSingleN * sizeof(CType),
                                  /*dstStride=*/(tiling_.N - curSingleN) * sizeof(CType));

            if (i < loopCount - 1) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventMTE3_MTE2);
            }
            // if(AscendC::GetBlockIdx() == 10){
            //         AscendC::PRINTF("dGm(y) (%d:%d), %d, %d, %f, %f, %f\n\n", blockIdx.m, blockIdx.n, elemNum,
            //         curRows, dGm_.GetValue(0), dGm_.GetValue(1), dGm_.GetValue(2));
            // }
        }
    }

    __aicore__ inline void Compute(const BlockIdx& blockIdx, int32_t loop_batch)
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
        aGmOffset += loop_batch * (tiling_.M * tiling_.K);
        auto bGmOffset = tiling_.transB ? curN * tiling_.K : curN;
        uint32_t dGmOffset = blockIdx.m * tiling_.singleM * tiling_.N + blockIdx.n * tiling_.singleN;
        dGmOffset += loop_batch * subOffset_;

        // 计算workspace的偏移
        uint32_t workspaceOffset = AscendC::GetBlockIdx() * tiling_.singleM * tiling_.singleN;
        uint32_t cGmOffset = workspaceOffset;
        mm_.SetOrgShape(tiling_.M, tiling_.N, tiling_.K, tiling_.K, tiling_.singleN);
        mm_.SetSingleShape(curSingleM, curSingleN, tiling_.K);
        mm_.SetTensorA(aGm_[aGmOffset], tiling_.transA);
        mm_.SetTensorB(bGm_[bGmOffset], tiling_.transB);

        mm_.template IterateAll<true>(mmResGm_[workspaceOffset], 0);
        EpilogueAdd(blockIdx, cGmOffset, dGmOffset, workspaceOffset, curSingleM, curSingleN);
        mm_.End();
    }

    AscendC::TPipe* pipe_;
    // MatmulType
    MMType& mm_;
    MlpChunkOutputLayerMatmulBwdDWAddTilingData tiling_;

    AscendC::GlobalTensor<AType> aGm_;
    AscendC::GlobalTensor<BType> bGm_;
    AscendC::GlobalTensor<CType> cGm_;
    // AscendC::GlobalTensor<CType> dGm_;
    AscendC::GlobalTensor<float> mmResGm_; // 矩阵乘法结果的工作区

    // UB缓冲区
    AscendC::TBuf<AscendC::TPosition::VECCALC> mmTBuf_, dTBuf_, cTBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dCastTBuf_; // BF16情况下需要

    // 同步事件
    event_t eventMTE3_MTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<AscendC::HardEvent::MTE3_MTE2>());
    event_t eventMTE2_V = static_cast<event_t>(GetTPipePtr()->FetchEventID<AscendC::HardEvent::MTE2_V>());
    event_t eventV_MTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<AscendC::HardEvent::V_MTE3>());

    uint32_t blockDimM_, blockDimN_, subOffset_, subBlockDims_, totalBlockDims_;

    // 常量定义
    static constexpr uint32_t NUMS_PER_ADD = (sizeof(CType) == 2) ? 128 * 144 : 128 * 176;
    static constexpr uint32_t NUMS_FLOAT_PER_BLK = AscendC::ONE_BLK_SIZE / sizeof(float);
};
