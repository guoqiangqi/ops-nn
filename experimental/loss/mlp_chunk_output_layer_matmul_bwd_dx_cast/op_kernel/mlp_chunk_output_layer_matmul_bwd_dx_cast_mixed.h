/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CHUNK_OUTPUT_LAYER_MM_BWD_DX_CAST_MIXED_CONVERT_H_
#define _MLP_CHUNK_OUTPUT_LAYER_MM_BWD_DX_CAST_MIXED_CONVERT_H_

#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "../inc/mlp_chunk_output_layer_utils.h"

using namespace mlp_utils;

template <typename MMType, typename AType, typename BType, typename CType, bool TransA = false, bool TransB = false>
class ChunkMatmulBwdDXMixedConvertCompute {
public:
    __aicore__ inline ChunkMatmulBwdDXMixedConvertCompute(MMType& mm) : mm_(mm) {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace,
                                MlpChunkOutputLayerMatmulBwdDXCastTilingData& tiling, AscendC::TPipe* pipe)
    {
        this->pipe_ = pipe;
        this->tiling_ = tiling;
        this->aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(a));
        this->bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(b));
        this->cGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(c));

        // Workspace：[mmResGm] [tmpCGm] [convertedBGm]
        size_t mmResSize = tiling_.usedCoreNum * tiling_.singleM * tiling_.singleN;
        size_t tmpCSize = tiling_.usedCoreNum * tiling_.singleM * tiling_.singleN;

        this->mmResGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        this->tmpCGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace) + mmResSize);

        // cast convert
        auto bConvertedSize = tiling_.usedCoreNum * tiling_.K * tiling_.singleN;
        this->bConvertedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace) + mmResSize + tmpCSize);

        // Init Ub buffer, float alloc 128 kB, bfloat16 alloc 160 kB
        pipe_->InitBuffer(this->mmTBuf_, NUMS_PER_ADD * sizeof(float));
        pipe_->InitBuffer(this->cTBuf_, NUMS_PER_ADD * sizeof(float));
        if constexpr (sizeof(CType) != 4) {
            pipe_->InitBuffer(this->castTBuf_, NUMS_PER_ADD * sizeof(CType));
        }

        // UB
        // auto maxBBlockSize = tiling_.K * tiling_.singleN;
        auto maxBBlockSize = MAX_CONVERT_ELEMENTS;
        pipe_->InitBuffer(this->bBf16Buf_, maxBBlockSize * sizeof(BType));
        pipe_->InitBuffer(this->bFp32Buf_, maxBBlockSize * sizeof(float));
        // 总计：175KB < 180KB

        this->blockDimM_ = ceil_div(tiling_.M, tiling_.singleM);
        this->blockDimN_ = ceil_div(tiling_.N, tiling_.singleN);
        this->subOffset_ = tiling_.M * tiling_.N;
        this->subBlockDims_ = blockDimM_ * blockDimN_;
        this->totalBlockDims_ = subBlockDims_;
    }

    __aicore__ inline void Process()
    {
        if (tiling_.useDiag) {
            this->DiagonalOptProcess();
        } else {
            this->BlockSwizzleProcess();
        }
    }

private:
    __aicore__ inline void BlockSwizzleProcess()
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
            Compute(blk_idx, coreIdx);
        }
    }

    __aicore__ inline void DiagonalOptProcess()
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
            Compute(blk_idx, coreIdx);
        }
    }

    template <typename T>
    __aicore__ inline void PrologueCopyIn(const AscendC::LocalTensor<T>& dst, const AscendC::GlobalTensor<T>& src,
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
        padParams.paddingValue = static_cast<T>(0);
        padParams.rightPadding = rPadding;

        AscendC::DataCopyPad(dst, src, copyParams, padParams);
    }

    template <typename T>
    __aicore__ inline void PrologueCopyOut(const AscendC::GlobalTensor<T>& dst, const AscendC::LocalTensor<T>& src,
                                           uint32_t blockCount, uint32_t blockLen, uint32_t dstStride)
    {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = static_cast<uint16_t>(blockCount);
        copyParams.blockLen = blockLen;
        copyParams.srcStride = 0;
        // copyParams.srcStride = srcStride;
        copyParams.dstStride = dstStride;

        AscendC::DataCopyPad(dst, src, copyParams);
    }

    __aicore__ inline void PrologueCastB(uint32_t bGmOffset, uint32_t bConvertedOffset, uint32_t K, uint32_t curN)
    {
        auto actualRows = K;
        auto actualCols = curN;

        auto srcStride = tiling_.N;
        auto dstStride = tiling_.singleN; //
        // auto dstStride = curN;

        // 按行分批处理
        auto curColsAligned = (actualCols + NUMS_BF16_PER_BLK - 1) / NUMS_BF16_PER_BLK * NUMS_BF16_PER_BLK;
        auto rowsPerLoop = MAX_CONVERT_ELEMENTS / curColsAligned;
        auto loopCount = (actualRows + rowsPerLoop - 1) / rowsPerLoop;
        for (int i = 0; i < loopCount; ++i) {
            // wait
            if (i > 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventMTE3_MTE2_Convert);
            }
            auto offsetRows = i * rowsPerLoop;
            uint32_t curRows;
            if (offsetRows + rowsPerLoop <= actualRows) {
                curRows = rowsPerLoop;
            } else {
                curRows = actualRows - offsetRows;
            }
            // auto curRows = std::min(rowsPerLoop, actualRows - offsetRows);
            auto elemNum = curRows * curColsAligned;
            // AscendC::PRINTF("curRows: %u, elemNum: %u\n", curRows, elemNum);
            // bf16 GM → UB
            AscendC::LocalTensor<BType> bUbBf16 = bBf16Buf_.Get<BType>(elemNum);
            AscendC::GlobalTensor<BType> bGmTensor = bGm_[bGmOffset + offsetRows * srcStride];

            this->PrologueCopyIn(bUbBf16, bGmTensor, curRows, actualCols * sizeof(BType),
                                 (srcStride - actualCols) * sizeof(BType), curColsAligned - actualCols);

            //
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventMTE2_V_Convert);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventMTE2_V_Convert);

            // bf16 → fp32
            AscendC::LocalTensor<float> bUbFp32 = bFp32Buf_.Get<float>(elemNum);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(bUbFp32, bUbBf16, AscendC::RoundMode::CAST_NONE, elemNum);

            //
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventV_MTE3_Convert);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventV_MTE3_Convert);

            // fp32 UB → GM
            AscendC::GlobalTensor<float> bConvertedTensor = bConvertedGm_[bConvertedOffset + offsetRows * dstStride];
            AscendC::PipeBarrier<PIPE_V>();

            // this->PrologueCopyOut(bConvertedTensor, bUbFp32, curRows,
            //         /*blocklen*/actualCols * sizeof(float),
            //         /*dstStride*/(dstStride - actualCols) * sizeof(float));

            this->PrologueCopyOut(bConvertedTensor, bUbFp32, curRows,
                                  /*blocklen*/ curColsAligned * sizeof(float),
                                  /*dstStride*/ (dstStride - curColsAligned) * sizeof(float));

            // for next loop
            if (i < loopCount - 1) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventMTE3_MTE2_Convert);
            }
        }
    }

    //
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

    __aicore__ inline void EpilogueAcc(uint32_t idx, const AscendC::GlobalTensor<float>& mmRes,
                                       const AscendC::GlobalTensor<float>& tmpC, uint32_t curSingleM,
                                       uint32_t curSingleN, uint32_t cGmOffset)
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
            // Copy matmul result from gm to ub
            AscendC::LocalTensor<float> mmUbTensor = mmTBuf_.Get<float>(elemNum);
            AscendC::GlobalTensor<float> mmGmTensor = mmRes[offsetM * tiling_.singleN];
            this->EpilogueCopyIn(/*dst=*/mmUbTensor, /*src=*/mmGmTensor, /*blockCount=*/curRows,
                                 /*blockLen=*/curSingleN * sizeof(float),
                                 /*srcStride=*/(tiling_.singleN - curSingleN) * sizeof(float),
                                 /*rPadding=*/curSingleNAligned - curSingleN);

            AscendC::LocalTensor<float> cTmpTensor = cTBuf_.Get<float>(elemNum);
            AscendC::GlobalTensor<float> cTmpGmTenor = tmpC[offsetM * tiling_.singleN];

            if (idx > 0) {
                // Copy from temporay workspace to ub
                this->EpilogueCopyIn(/*dst=*/cTmpTensor, /*src=*/cTmpGmTenor, /*blockCount=*/curRows,
                                     /*blockLen=*/curSingleN * sizeof(float),
                                     /*srcStride=*/(tiling_.singleN - curSingleN) * sizeof(float),
                                     /*rPadding=*/curSingleNAligned - curSingleN);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventMTE2_V);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventMTE2_V);

            if (idx == 0) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Duplicate(cTmpTensor, static_cast<float>(0), elemNum);
            }

            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(cTmpTensor, cTmpTensor, mmUbTensor, elemNum);

            if constexpr (sizeof(CType) == 2) {
                biasUbTensor_ = castTBuf_.Get<CType>(elemNum);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(biasUbTensor_, cTmpTensor, AscendC::RoundMode::CAST_RINT, elemNum);
            } else {
                biasUbTensor_ = cTmpTensor;
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventV_MTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventV_MTE3);

            if (idx < (tiling_.B - 1)) {
                // Copy final result to temporary workspace
                this->EpilogueCopyOut(/*dst=*/cTmpGmTenor, /*src=*/cTmpTensor,
                                      /*blockCount=*/curRows,
                                      /*blockLen=*/curSingleN * sizeof(float),
                                      /*dstStride=*/(tiling_.singleN - curSingleN) * sizeof(float));
            } else {
                // Copy final result to C
                this->EpilogueCopyOut(/*dst=*/cGm_[cGmOffset + offsetM * tiling_.N], /*src=*/biasUbTensor_,
                                      /*blockCount=*/curRows,
                                      /*blockLen=*/curSingleN * sizeof(CType),
                                      /*dstStride=*/(tiling_.N - curSingleN) * sizeof(CType));
            }

            if (i < loopCount - 1) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventMTE3_MTE2);
            }
        }
    }

    __aicore__ inline void Compute(const BlockIdx& blockIdx, uint32_t tile_idx)
    {
        auto curSingleN = tiling_.singleN;
        auto curN = blockIdx.n * curSingleN;
        if (blockIdx.n == (blockDimN_ - 1)) {
            curSingleN = tiling_.N - curN;
        }

        auto curSingleM = tiling_.singleM;
        auto curM = blockIdx.m * curSingleM;
        if (blockIdx.m == (blockDimM_ - 1)) {
            curSingleM = tiling_.M - curM;
        }

        auto aGmOffset = tiling_.transA ? curM : curM * tiling_.K;
        auto bGmOffset = tiling_.transB ? curN * tiling_.K : curN;
        auto cGmOffset = blockIdx.m * tiling_.singleM * tiling_.N + blockIdx.n * tiling_.singleN;

        // mm_.SetOrgShape(tiling_.M, tiling_.N, tiling_.K, tiling_.K, tiling_.singleN);
        mm_.SetOrgShape(tiling_.singleM, tiling_.singleN, tiling_.K); //
        mm_.SetSingleShape(curSingleM, curSingleN, tiling_.K);

        const auto workspaceOffset = tile_idx * tiling_.singleM * tiling_.singleN;
        AscendC::GlobalTensor<float> tmpMMTensor = mmResGm_[workspaceOffset];
        AscendC::GlobalTensor<float> tmpCTensor = tmpCGm_[workspaceOffset];

        // b workspaceoffset
        const auto bConvertedOffset = tile_idx * tiling_.K * tiling_.singleN;

        for (int loop_idx = 0; loop_idx < tiling_.B; ++loop_idx) {
            uint32_t aGmLoopOffset = loop_idx * (tiling_.M * tiling_.K);
            uint32_t bGmLoopOffset = loop_idx * (tiling_.N * tiling_.K);

            mm_.SetTensorA(aGm_[aGmOffset + aGmLoopOffset], tiling_.transA);

            // bf16->fp32
            PrologueCastB(bGmOffset + bGmLoopOffset, bConvertedOffset, tiling_.K, curSingleN);
            mm_.SetTensorB(bConvertedGm_[bConvertedOffset], tiling_.transB);

            // mm
            mm_.template IterateAll<true>(tmpMMTensor, /*enAtomic=*/0);

            EpilogueAcc(loop_idx, tmpMMTensor, tmpCTensor, curSingleM, curSingleN, cGmOffset);
        }

        mm_.End();
    }

    //
    AscendC::TPipe* pipe_;
    // MatmulType
    MMType& mm_;
    MlpChunkOutputLayerMatmulBwdDXCastTilingData tiling_;

    AscendC::GlobalTensor<AType> aGm_;
    AscendC::GlobalTensor<BType> bGm_;
    AscendC::GlobalTensor<CType> cGm_;
    AscendC::GlobalTensor<float> mmResGm_, tmpCGm_;
    AscendC::LocalTensor<CType> biasUbTensor_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> cTBuf_, castTBuf_, mmTBuf_;
    // Set event
    event_t eventMTE3_MTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<AscendC::HardEvent::MTE3_MTE2>());
    event_t eventMTE2_V = static_cast<event_t>(GetTPipePtr()->FetchEventID<AscendC::HardEvent::MTE3_V>());
    event_t eventV_MTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<AscendC::HardEvent::V_MTE3>());

    event_t eventMTE3_MTE2_Convert = static_cast<event_t>(GetTPipePtr()->FetchEventID<AscendC::HardEvent::MTE3_MTE2>());
    event_t eventMTE2_V_Convert = static_cast<event_t>(GetTPipePtr()->FetchEventID<AscendC::HardEvent::MTE2_V>());
    event_t eventV_MTE3_Convert = static_cast<event_t>(GetTPipePtr()->FetchEventID<AscendC::HardEvent::V_MTE3>());

    uint32_t blockDimM_, blockDimN_, subOffset_, subBlockDims_, totalBlockDims_;

    static constexpr uint32_t NUMS_PER_ADD = (sizeof(CType) == 2) ? 128 * 128 : 128 * 100;
    // static constexpr uint32_t NUMS_PER_ADD = (sizeof(CType) == 2) ? 128 * 128 : 2048;
    static constexpr uint32_t NUMS_FLOAT_PER_BLK = AscendC::ONE_BLK_SIZE / sizeof(float);

    //
    AscendC::GlobalTensor<float> bConvertedGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bBf16Buf_, bFp32Buf_;

    static constexpr uint32_t NUMS_BF16_PER_BLK = AscendC::ONE_BLK_SIZE / sizeof(BType);
    static constexpr uint32_t MAX_CONVERT_ELEMENTS = 128 * 100; // 根据UB大小调整
};

#endif
