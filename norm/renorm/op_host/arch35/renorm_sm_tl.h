/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

// Template B: Slice-Major Two-Level (SM-TL)
// Condition: blockSize == 1 (ARA HighPrecision case)
// CCE reference: 111100900 (ARA HighPrecision BigDim Workspace)
//
// GM layout (blockSize=1): [numBlocks, sliceCount]
//
// Three-Pass architecture:
//   Pre-Pass1 (core 0): zero the aggregation workspace region
//   Pass1: multi-core atomic add/max |x|^p -> workspace (aggregated norms)
//   Pass2 (block_idx==0): read aggregated norm -> scale -> scaleGM
//   Pass3: all cores load scaleGM, apply scale to owned blocks
//
// Workspace layout (after 16MB system workspace):
//   [wsStride]  : aggregated norms (Pass1 atomic add/max output, Pass2 input)
//   [wsStride]  : scale factors (Pass2 output, Pass3 input)

#ifndef _RENORM_SM_TL_H_
#define _RENORM_SM_TL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "renorm_tiling_data.h"
#include "renorm_tiling_key.h"
#include "common/renorm_common.h"

namespace NsRenormSmTl {

using namespace AscendC;

constexpr int32_t NORM_MODE_P_POSITIVE = 0;
constexpr int32_t NORM_MODE_P_ZERO = 1;
constexpr int32_t NORM_MODE_P_INF = 2;
constexpr int32_t NORM_MODE_MAXNORM_ZERO = 3;

// Compare/Select alignment: 32 bytes = 8 FP32 (same as Template E / renorm_bm_vd.h)
// DataCopyPad rightPadding for FP32 max is 7 (32B/4B - 1), CMP_ALIGN=8 keeps padLen <= 7
constexpr int64_t CMP_ALIGN = 8;

// Cross-core synchronization constants (reference: foreach_norm, conv3d_backprop)
// SYNC_MODE0: set flag on ALL other cores (barrier pattern)
constexpr uint8_t SYNC_MODE0 = 0;
// Flag IDs for the two sync points (must be unique, range 0-15)
constexpr uint16_t FLAG_PASS1_DONE = 7;  // After Pass1: partial norms written to workspace
constexpr uint16_t FLAG_PASS2_DONE = 8;  // After Pass2: scale factors written to scaleGM

template <typename D_T_X>
class RenormSmTl {
public:
    __aicore__ inline RenormSmTl() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const RenormTilingData* tilingData);
    __aicore__ inline void Process();

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> dataBuf0;     // input data load (double buffer 0)
    TBuf<QuePosition::VECCALC> dataBuf1;     // input data load (double buffer 1)
    TBuf<QuePosition::VECCALC> workBuf;      // FP32 workspace
    TBuf<QuePosition::VECCALC> normBuf;      // norm accumulator (vector)
    TBuf<QuePosition::VECCALC> scaleBuf;     // scale factor (vector)
    TBuf<QuePosition::VECCALC> maskBuf;      // Compare mask
    TBuf<QuePosition::VECCALC> zerosBuf;     // zeros constant
    TBuf<QuePosition::VECCALC> onesBuf;      // ones constant
    TBuf<QuePosition::VECCALC> maxNormBuf;   // maxNorm broadcast
    TBuf<QuePosition::VECCALC> tmpBuf;       // Reciprocal temp

    GlobalTensor<D_T_X> inputGM;
    GlobalTensor<D_T_X> outputGM;
    GlobalTensor<float> workspaceGM;  // user workspace: partial norms + scale factors

    // Tiling params
    int64_t totalElements_ = 0;
    int64_t sliceCount_ = 0;
    int64_t numBlocks_ = 0;
    int64_t sliceTileLength_ = 0;
    int64_t blocksPerCore_ = 0;
    float p_ = 0.0f;
    float maxNorm_ = 0.0f;
    float eps_ = 0.0f;
    int32_t normMode_ = 0;
    int64_t coreNum_ = 0;       // GetBlockNum() (= SetBlockDim, used for scaleGmOffset_)
    int64_t usedCoreNum_ = 0;   // cores with data (for Pass2 aggregation)
    int64_t blockIdx_ = 0;
    int64_t blockStart_ = 0;
    int64_t blockEnd_ = 0;
    int64_t scaleGmOffset_ = 0;  // scaleGM offset in workspace (element count)
    int64_t wsStride_ = 0;       // workspace per-core stride (element count, 32B aligned)
};

template <typename D_T_X>
__aicore__ inline void RenormSmTl<D_T_X>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
    const RenormTilingData* tilingData)
{
    totalElements_ = tilingData->totalElements;
    sliceCount_ = tilingData->sliceCount;
    numBlocks_ = tilingData->numBlocks;
    sliceTileLength_ = tilingData->sliceTileLength;
    blocksPerCore_ = tilingData->reduceSplitsPerCore;
    p_ = tilingData->p;
    maxNorm_ = tilingData->maxNorm;
    eps_ = tilingData->eps;
    normMode_ = tilingData->normMode;

    if (totalElements_ == 0 || sliceCount_ == 0 || numBlocks_ == 0 || sliceTileLength_ == 0) {
        return;
    }

    // Set up system workspace (first 16MB) for SyncAll() and other system intrinsics
    // Then get user workspace pointer (past the 16MB system region)
    // Pattern: nll_loss_grad (SetSysWorkspace + GetUserWorkspace)
    SetSysWorkspace(workspace);
    GM_ADDR userWs = GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }

    inputGM.SetGlobalBuffer((__gm__ D_T_X*)x, totalElements_);
    outputGM.SetGlobalBuffer((__gm__ D_T_X*)y, totalElements_);
    // workspaceSize in tilingData is the USER workspace size (excluding 16MB system workspace)
    workspaceGM.SetGlobalBuffer((__gm__ float*)userWs, tilingData->workspaceSize / sizeof(float));

    blockIdx_ = GetBlockIdx();
    coreNum_ = GetBlockNum();
    blockStart_ = blockIdx_ * blocksPerCore_;
    blockEnd_ = blockStart_ + blocksPerCore_;
    if (blockEnd_ > numBlocks_) {
        blockEnd_ = numBlocks_;
    }
    // usedCoreNum: cores with data = CeilDiv(numBlocks, blocksPerCore)
    usedCoreNum_ = (numBlocks_ + blocksPerCore_ - 1) / blocksPerCore_;
    // workspace per-core stride (aligned to 32B = 8 FP32), ensures 32B-aligned start per core
    wsStride_ = (sliceCount_ + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN;

    // Workspace layout: [usedCoreNum * wsStride] (per-core partial norms, Pass1 output)
    //                   + [wsStride] (scale factors, Pass2 output, Pass3 input)
    // Pattern: per-core independent slot (avoid SetAtomicAdd non-determinism at high core count)
    //          + DCacheFlush for cross-core visibility
    scaleGmOffset_ = usedCoreNum_ * wsStride_;

    // UB Buffer planning (sliceTileLength aligned to 8)
    int64_t typeSize = sizeof(D_T_X);
    int64_t alignedTile = (sliceTileLength_ + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN;

    pipe.InitBuffer(dataBuf0, alignedTile * typeSize);
    pipe.InitBuffer(dataBuf1, alignedTile * typeSize);
    pipe.InitBuffer(workBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(normBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(scaleBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(maskBuf, alignedTile);  // uint8_t, 1 byte per element
    pipe.InitBuffer(zerosBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(onesBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(maxNormBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(tmpBuf, alignedTile * sizeof(float));
}

// Load input data and Cast to FP32 workBuf
template <typename D_T_X>
__aicore__ inline void LoadAndCast(
    LocalTensor<float>& workLocal,
    LocalTensor<D_T_X>& dataLocal,
    GlobalTensor<D_T_X>& inputGM,
    int64_t gmOffset, int64_t currentTile, int64_t alignedLen)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentTile * sizeof(D_T_X));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    int64_t padLen = alignedLen - currentTile;
    DataCopyPadExtParams<D_T_X> padParams = {true, 0, static_cast<uint8_t>(padLen), 0};
    DataCopyPad(dataLocal, inputGM[gmOffset], copyParams, padParams);

    TEventID eventID0 = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
    SetFlag<HardEvent::MTE2_V>(eventID0);
    WaitFlag<HardEvent::MTE2_V>(eventID0);

    if constexpr (sizeof(D_T_X) == sizeof(float)) {
        DataCopy(workLocal, dataLocal, static_cast<int32_t>(alignedLen));
    } else {
        Cast(workLocal, dataLocal, RoundMode::CAST_NONE, static_cast<int32_t>(alignedLen));
    }
    PipeBarrier<PIPE_V>();
}

// Cast FP32 workBuf to D_T_X dataLocal and store to GM
template <typename D_T_X>
__aicore__ inline void CastBackAndStore(
    LocalTensor<float>& workLocal,
    LocalTensor<D_T_X>& dataLocal,
    GlobalTensor<D_T_X>& outputGM,
    int64_t gmOffset, int64_t currentTile, int64_t alignedLen)
{
    if constexpr (sizeof(D_T_X) == sizeof(float)) {
        DataCopy(dataLocal, workLocal, static_cast<int32_t>(alignedLen));
    } else {
        Cast(dataLocal, workLocal, RoundMode::CAST_RINT, static_cast<int32_t>(alignedLen));
    }

    TEventID eventID1 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
    SetFlag<HardEvent::V_MTE3>(eventID1);
    WaitFlag<HardEvent::V_MTE3>(eventID1);

    DataCopyExtParams storeParams;
    storeParams.blockCount = 1;
    storeParams.blockLen = static_cast<uint32_t>(currentTile * sizeof(D_T_X));
    storeParams.srcStride = 0;
    storeParams.dstStride = 0;
    DataCopyPad(outputGM[gmOffset], dataLocal, storeParams);

    TEventID eventID2 = GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2);
    SetFlag<HardEvent::MTE3_MTE2>(eventID2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventID2);
}

template <typename D_T_X>
__aicore__ inline void RenormSmTl<D_T_X>::Process()
{
    if (totalElements_ == 0 || sliceCount_ == 0 || numBlocks_ == 0 || sliceTileLength_ == 0) {
        return;
    }

    LocalTensor<D_T_X> dataLocal0 = dataBuf0.Get<D_T_X>();
    LocalTensor<D_T_X> dataLocal1 = dataBuf1.Get<D_T_X>();
    LocalTensor<float> workLocal = workBuf.Get<float>();
    LocalTensor<float> normLocal = normBuf.Get<float>();
    LocalTensor<float> scaleLocal = scaleBuf.Get<float>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<float> zerosLocal = zerosBuf.Get<float>();
    LocalTensor<float> onesLocal = onesBuf.Get<float>();
    LocalTensor<float> maxNormLocal = maxNormBuf.Get<float>();
    LocalTensor<float> tmpLocal = tmpBuf.Get<float>();

    int64_t alignedTile = (sliceTileLength_ + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN;

    // Pre-init constant buffers
    Duplicate(zerosLocal, 0.0f, static_cast<int32_t>(alignedTile));
    Duplicate(onesLocal, 1.0f, static_cast<int32_t>(alignedTile));
    Duplicate(maxNormLocal, maxNorm_, static_cast<int32_t>(alignedTile));
    PipeBarrier<PIPE_V>();

    // MAXNORM_ZERO: skip Pass1/Pass2, output all zeros directly
    if (normMode_ == NORM_MODE_MAXNORM_ZERO) {
        for (int64_t b = blockStart_; b < blockEnd_; ++b) {
            for (int64_t sliceTile = 0; sliceTile < sliceCount_; sliceTile += sliceTileLength_) {
                int64_t currentTile = (sliceTileLength_ < (sliceCount_ - sliceTile)) ?
                    sliceTileLength_ : (sliceCount_ - sliceTile);
                int64_t alignedLen = (currentTile + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN;

                Duplicate(dataLocal0, static_cast<D_T_X>(0), static_cast<int32_t>(alignedLen));
                TEventID eventID1 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
                SetFlag<HardEvent::V_MTE3>(eventID1);
                WaitFlag<HardEvent::V_MTE3>(eventID1);

                DataCopyExtParams storeParams;
                storeParams.blockCount = 1;
                storeParams.blockLen = static_cast<uint32_t>(currentTile * sizeof(D_T_X));
                storeParams.srcStride = 0;
                storeParams.dstStride = 0;
                DataCopyPad(outputGM[b * sliceCount_ + sliceTile], dataLocal0, storeParams);

                TEventID eventID2 = GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2);
                SetFlag<HardEvent::MTE3_MTE2>(eventID2);
                WaitFlag<HardEvent::MTE3_MTE2>(eventID2);
            }
        }
        return;
    }

    // === Pass1: per-core partial norm |x|^p -> workspace[blockIdx * wsStride] ===
    // Each core writes to its own slot (no SetAtomicAdd, no cross-core write contention)
    // Pass2 aggregates by reading all slots from core 0
    for (int64_t sliceTile = 0; sliceTile < sliceCount_; sliceTile += sliceTileLength_) {
        int64_t currentTile = (sliceTileLength_ < (sliceCount_ - sliceTile)) ?
            sliceTileLength_ : (sliceCount_ - sliceTile);
        int64_t alignedLen = (currentTile + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN;

        // Init normLocal = 0 for this tile
        Duplicate(normLocal, 0.0f, static_cast<int32_t>(alignedLen));
        PipeBarrier<PIPE_V>();

        // Accumulate |x|^p across all blocks assigned to this core
        for (int64_t b = blockStart_; b < blockEnd_; ++b) {
            int64_t gmOffset = b * sliceCount_ + sliceTile;

            LoadAndCast<D_T_X>(workLocal, dataLocal0, inputGM, gmOffset, currentTile, alignedLen);

            if (normMode_ == NORM_MODE_P_INF) {
                // p=inf: norm = max(|x|)
                Abs(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Max(normLocal, normLocal, workLocal, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
            } else if (normMode_ == NORM_MODE_P_ZERO) {
                // p=0: norm = count of non-zero elements
                Abs(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Compare(maskLocal, workLocal, zerosLocal, CMPMODE::GT,
                    static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Select(workLocal, maskLocal, onesLocal, zerosLocal,
                    SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Add(normLocal, normLocal, workLocal, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
            } else {
                // p > 0: norm = sum(|x|^p)
                Abs(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                if (p_ == 1.0f) {
                    // |x|^1 = |x|, no-op
                } else if (p_ == 2.0f) {
                    Mul(workLocal, workLocal, workLocal, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                } else {
                    // |x|^p = exp(p * log(max(|x|, eps)))
                    Maxs(workLocal, workLocal, eps_, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                    Log(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                    Muls(workLocal, workLocal, p_, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                    Exp(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                }
                Add(normLocal, normLocal, workLocal, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
            }
        }

        // Write partial norm to this core's own slot (no atomic, no contention)
        TEventID eventIDVMte3 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(eventIDVMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIDVMte3);

        DataCopy(workspaceGM[blockIdx_ * wsStride_ + sliceTile], normLocal,
            static_cast<int32_t>(alignedLen));

        TEventID eventIDMte3V = GetTPipePtr()->FetchEventID(HardEvent::MTE3_V);
        SetFlag<HardEvent::MTE3_V>(eventIDMte3V);
        WaitFlag<HardEvent::MTE3_V>(eventIDMte3V);
    }

    // Cross-core sync + DCache flush: each core flushes its own slot for Pass2 visibility
    // Pattern: lp_norm_v3 (SyncAll + PipeBarrier<PIPE_V> + DCacheFlush + PipeBarrier<PIPE_V> + SyncAll)
    SyncAll();
    PipeBarrier<PIPE_V>();
    DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
        workspaceGM[blockIdx_ * wsStride_]);
    PipeBarrier<PIPE_V>();
    SyncAll();

    // === Pass2 (block_idx==0): aggregate per-core partial norms -> scale -> scaleGM ===
    // Core 0 reads each core's slot and aggregates (sum for p>0/p=0, max for p=inf)
    if (blockIdx_ == 0) {
        for (int64_t sliceTile = 0; sliceTile < sliceCount_; sliceTile += sliceTileLength_) {
            int64_t currentTile = (sliceTileLength_ < (sliceCount_ - sliceTile)) ?
                sliceTileLength_ : (sliceCount_ - sliceTile);
            int64_t alignedLen = (currentTile + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN;

            // Aggregate partial norms from all cores
            // p=inf: max across cores; p>0/p=0: sum across cores
            if (normMode_ == NORM_MODE_P_INF) {
                // Initialize normLocal to -inf (smallest float) for max aggregation
                Duplicate(normLocal, -3.4e38f, static_cast<int32_t>(alignedLen));
            } else {
                Duplicate(normLocal, 0.0f, static_cast<int32_t>(alignedLen));
            }
            PipeBarrier<PIPE_V>();

            for (int64_t coreIdx = 0; coreIdx < usedCoreNum_; ++coreIdx) {
                DataCopy(workLocal, workspaceGM[coreIdx * wsStride_ + sliceTile],
                    static_cast<int32_t>(alignedLen));

                TEventID eventID0 = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
                SetFlag<HardEvent::MTE2_V>(eventID0);
                WaitFlag<HardEvent::MTE2_V>(eventID0);

                if (normMode_ == NORM_MODE_P_INF) {
                    Max(normLocal, normLocal, workLocal, static_cast<int32_t>(alignedLen));
                } else {
                    Add(normLocal, normLocal, workLocal, static_cast<int32_t>(alignedLen));
                }
                PipeBarrier<PIPE_V>();
            }

            // Compute scale based on normMode
            if (normMode_ == NORM_MODE_P_INF || normMode_ == NORM_MODE_P_ZERO) {
                // p=inf/0: norm is already the final norm (max or count)
                // scale = (norm > maxNorm) ? maxNorm / max(norm, eps) : 1.0
                Maxs(tmpLocal, normLocal, eps_, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Reciprocal(tmpLocal, tmpLocal, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Muls(scaleLocal, tmpLocal, maxNorm_, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();

                Compare(maskLocal, normLocal, maxNormLocal, CMPMODE::GT,
                    static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Select(scaleLocal, maskLocal, scaleLocal, onesLocal,
                    SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
            } else {
                // p > 0: norm_root = norm^(1/p), scale = maxNorm / norm_root if norm_root > maxNorm
                if (p_ == 2.0f) {
                    Sqrt(normLocal, normLocal, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                } else if (p_ != 1.0f) {
                    // norm_root = exp((1/p) * log(max(norm, eps)))
                    Maxs(normLocal, normLocal, eps_, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                    Log(normLocal, normLocal, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                    Muls(normLocal, normLocal, 1.0f / p_, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                    Exp(normLocal, normLocal, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                }

                // scale = maxNorm / max(norm_root, eps)
                Maxs(tmpLocal, normLocal, eps_, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Reciprocal(tmpLocal, tmpLocal, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Muls(scaleLocal, tmpLocal, maxNorm_, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();

                // Compare norm_root > maxNorm → mask
                Compare(maskLocal, normLocal, maxNormLocal, CMPMODE::GT,
                    static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                Select(scaleLocal, maskLocal, scaleLocal, onesLocal,
                    SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
            }

            // Write scale to scaleGM (offset = scaleGmOffset_ + sliceTile)
            // Use DataCopy (not DataCopyPad) with 32B-aligned alignedLen for MTE3 cross-core visibility
            // (batch_norm_v3 pattern: DataCopy with aligned length)
            TEventID eventIDVMte3 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
            SetFlag<HardEvent::V_MTE3>(eventIDVMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIDVMte3);

            DataCopy(workspaceGM[scaleGmOffset_ + sliceTile], scaleLocal,
                static_cast<int32_t>(alignedLen));

            TEventID eventIDMte3V = GetTPipePtr()->FetchEventID(HardEvent::MTE3_V);
            SetFlag<HardEvent::MTE3_V>(eventIDMte3V);
            WaitFlag<HardEvent::MTE3_V>(eventIDMte3V);
        }
    }

    // Cross-core sync + DCache flush: ensures core 0 finishes Pass2 (scale written to scaleGM)
    // Pattern: lp_norm_v3 (SyncAll + PipeBarrier<PIPE_V> + DCacheFlush + PipeBarrier<PIPE_V> + SyncAll)
    SyncAll();
    PipeBarrier<PIPE_V>();
    if (blockIdx_ == 0) {
        DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
            workspaceGM[scaleGmOffset_]);
    }
    PipeBarrier<PIPE_V>();
    SyncAll();

    // === Pass3: apply scale to owned blocks ===
    for (int64_t sliceTile = 0; sliceTile < sliceCount_; sliceTile += sliceTileLength_) {
        int64_t currentTile = (sliceTileLength_ < (sliceCount_ - sliceTile)) ?
            sliceTileLength_ : (sliceCount_ - sliceTile);
        int64_t alignedLen = (currentTile + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN;

        // Load scale (using DataCopy with 32B-aligned alignedLen)
        DataCopy(scaleLocal, workspaceGM[scaleGmOffset_ + sliceTile],
            static_cast<int32_t>(alignedLen));

        TEventID eventID0 = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
        SetFlag<HardEvent::MTE2_V>(eventID0);
        WaitFlag<HardEvent::MTE2_V>(eventID0);

        for (int64_t b = blockStart_; b < blockEnd_; ++b) {
            int64_t gmOffset = b * sliceCount_ + sliceTile;

            // Load input and Cast to FP32
            LoadAndCast<D_T_X>(workLocal, dataLocal0, inputGM, gmOffset, currentTile, alignedLen);

            // Apply scale
            Mul(workLocal, workLocal, scaleLocal, static_cast<int32_t>(alignedLen));
            PipeBarrier<PIPE_V>();

            // Cast back to original dtype and store to output
            CastBackAndStore<D_T_X>(workLocal, dataLocal0, outputGM, gmOffset, currentTile, alignedLen);
        }
    }
}

} // namespace NsRenormSmTl

#endif // _RENORM_SM_TL_H_
