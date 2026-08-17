/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_gather_trans.h
 * \brief adaptive_avg_pool3d gather-transpose kernel (large NC / small ksize, NCDHW)
 *
 * Flow per tile: one batched CopyIn of ncBatch groups (each group = ncFactor channels) ->
 * per group: gather transpose (move NC axis to tail) -> multiple MicroAPI compute (avg pool over
 * D*H*W windows across channels) -> transpose back into the tile-wide yTransBuf -> one CopyOut.
 */

#ifndef ADAPTIVE_AVG_POOL3D_GATHER_TRANS_H_
#define ADAPTIVE_AVG_POOL3D_GATHER_TRANS_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_pool3d_tiling_struct.h"

namespace AdaptivePool3d {
using namespace AscendC;
using namespace ops;

constexpr AscendC::MicroAPI::CastTrait castTraitGatherI32Fp32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// unroll factor of the GatherTranspose main loop (P1-8), see GatherTranspose()
constexpr uint32_t GT_UNROLL = 4;

template <typename T, typename ID_T>
class AdaptiveAvgPool3dGatherTrans {
public:
    __aicore__ inline AdaptiveAvgPool3dGatherTrans(
        const AdaptivePool3DTiling::AdaptivePool3dGatherTransTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void GenIndices(int64_t spatialBlock, int64_t outBlock);
    __aicore__ inline void CopyIn(int64_t ncTotal, int64_t ncStart, int64_t dLo, int64_t spatialBlock, bool isSplit);
    __aicore__ inline void GatherTranspose(const LocalTensor<T>& xLocal, int64_t groupIdx, int64_t ncNum,
                                           int64_t spatialBlock);
    __aicore__ inline void Compute(int64_t groupIdx, int64_t ncNum, int64_t odStart, int64_t odNum, int64_t dLo,
                                   int64_t spatialBlock, int64_t outBlock);
    __aicore__ inline void CopyOut(int64_t ncTotal, int64_t ncStart, int64_t odStart, int64_t outBlock, bool isSplit);
    __aicore__ inline void Process();

protected:
    // gather (NC axis -> tail) uses element-size-matched index type, following transpose_with_gather.h
    using RangeType_ = typename std::conditional<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>::type;
    using IdxType_ = typename std::conditional<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>::type;

    TPipe pipe_;
    // holds the gather-transposed group during compute; after the last group of a tile it is dead and
    // gets reused as the cast destination for the batched CopyOut (unused when T == float).
    TBuf<TPosition::VECCALC> transBuf_;
    // one allocation shared by the CopyIn staging area ([ncTotal, spatialIn] of T) and the packed
    // output ([ncTotal, outDHW] of float): the staged input is fully consumed by GatherTranspose
    // before the first scatter writes the output, so the two views never coexist.
    TBuf<TPosition::VECCALC> shareBuf_;
    TBuf<TPosition::VECCALC> idxChBuf_;      // idx[c] = c * spatialIn, for GatherTranspose
    TBuf<TPosition::VECCALC> idxScatterBuf_; // idx[c] = c * outDHW,    for Compute scatter
    GlobalTensor<T> xGm_, yGm_;

    int64_t spatialIn_ = 1; // dIn * hIn * wIn
    int64_t inHW_ = 1;      // hIn * wIn
    int64_t outDHW_ = 1;    // dOut * hOut * wOut
    int64_t outHW_ = 1;     // hOut * wOut
    int64_t ncFactor_ = 1;  // channels per group (== vfLen)
    int64_t ncBatch_ = 1;   // groups per tile
    int64_t doFactor_ = 1;  // output-D points per dOut block
    int64_t doOuter_ = 1;   // number of dOut blocks
    int64_t doTail_ = 1;    // last dOut block size
    int64_t tileNum_ = 1;   // nc tiles (ceil(ncOuter / ncBatch))
    int64_t startTaskIdx_ = 0;
    int64_t endTaskIdx_ = 0;

    uint32_t vfLen_ = 0;     // VREG size / sizeof(T)   -> channels per row
    uint32_t vfLenFp32_ = 0; // VREG size / sizeof(float)
    uint32_t idxVLSize_ = 0; // VREG size / sizeof(RangeType_)
    uint32_t ubAlignFp32_ = 0;
    const AdaptivePool3DTiling::AdaptivePool3dGatherTransTilingData tilingData_;
};

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }
    spatialIn_ = tilingData_.dIn * tilingData_.hIn * tilingData_.wIn;
    inHW_ = tilingData_.hIn * tilingData_.wIn;
    outDHW_ = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;
    outHW_ = tilingData_.hOut * tilingData_.wOut;

    vfLen_ = platform::GetVRegSize() / sizeof(T);
    vfLenFp32_ = platform::GetVRegSize() / sizeof(float);
    idxVLSize_ = platform::GetVRegSize() / sizeof(RangeType_);
    ubAlignFp32_ = platform::GetUbBlockSize() / sizeof(float);

    ncFactor_ = tilingData_.ncFactor; // == vfLen_
    ncBatch_ = tilingData_.ncBatch;
    doFactor_ = tilingData_.doFactor;
    doOuter_ = tilingData_.doOuter;
    doTail_ = tilingData_.doTail;

    tileNum_ = ops::CeilDiv(tilingData_.ncOuter, ncBatch_);
    // (dOut block) x (nc tile) flattened into one task list, distributed across cores
    int64_t totalTasks = doOuter_ * tileNum_;
    int64_t curTaskNum = tilingData_.blockFactor;
    if (GetBlockIdx() == tilingData_.useCoreNum - 1) {
        curTaskNum = tilingData_.blockTail;
    }
    startTaskIdx_ = GetBlockIdx() * tilingData_.blockFactor;
    endTaskIdx_ = startTaskIdx_ + curTaskNum;
    if (endTaskIdx_ > totalTasks) {
        endTaskIdx_ = totalTasks;
    }

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    // widest tile: ncBatch_ full groups of ncFactor_ channels
    int64_t maxNcTotal = ncBatch_ * ncFactor_;
    // block-level compact bounds (widest nc tile x widest dOut block), from tiling. The split-dOut
    // CopyIn/CopyOut use PaddingMode::Compact, so UB rows stay contiguous (no per-channel 32B gap) and
    // the whole kernel keeps the compact layout -- these compact lengths size the buffers exactly.
    int64_t maxSpatialBlock = tilingData_.maxDInBlock * inHW_;
    int64_t maxOutBlock = tilingData_.maxDoBlock * outHW_;
    // transBuf: [ncBatch, spatialBlock, vfLen] of T (channels along the tail, row stride vfLen).
    // The whole tile is gather-transposed in one pass right after CopyIn, so every group keeps its
    // own slice instead of sharing one. It is dead once the tile's last group has been computed, so
    // for non-fp32 dtypes the same memory doubles as the [maxNcTotal, outBlock] cast destination
    // consumed by CopyOut.
    int64_t transBufSize = ncBatch_ * maxSpatialBlock * vfLen_ * sizeof(T);
    if constexpr (!IsSameType<T, float>::value) {
        int64_t castBufSize = maxNcTotal * maxOutBlock * sizeof(T);
        transBufSize = transBufSize > castBufSize ? transBufSize : castBufSize;
    }
    pipe_.InitBuffer(transBuf_, transBufSize);
    // shareBuf, two non-overlapping uses within a tile:
    //   CopyIn stage:  [maxNcTotal, spatialBlock] of T     -- one strided MTE2 transaction
    //   output stage:  [maxNcTotal, outBlock]     of float -- channel-major, scatter-written, packed.
    // The output view is always fp32: vscatter has no f16 overload on this arch, so the scatter is
    // done in fp32 and non-fp32 dtypes are cast down once per tile in CopyOut.
    int64_t stageInSize = maxNcTotal * maxSpatialBlock * sizeof(T);
    int64_t stageOutSize = maxNcTotal * maxOutBlock * sizeof(float);
    pipe_.InitBuffer(shareBuf_, stageInSize > stageOutSize ? stageInSize : stageOutSize);
    // index buffers, each generated once in Process()
    uint32_t ubBlock = platform::GetUbBlockSize();
    pipe_.InitBuffer(idxChBuf_, ops::CeilAlign(static_cast<uint32_t>(vfLen_ * sizeof(int32_t)), ubBlock));
    pipe_.InitBuffer(idxScatterBuf_, ops::CeilAlign(static_cast<uint32_t>(vfLen_ * sizeof(int32_t)), ubBlock));
}

// Both index vectors depend on the current dOut block's compact UB layout: idxCh[c] = c * spatialBlock
// feeds the forward gather, idxScatter[c] = c * outBlock the scatter. The split-dOut CopyIn/CopyOut
// use PaddingMode::Compact, so channels stay contiguous and these compact strides are exact.
template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::GenIndices(int64_t spatialBlock, int64_t outBlock)
{
    LocalTensor<RangeType_> idxChLocal = idxChBuf_.Get<RangeType_>();
    LocalTensor<int32_t> idxScatterLocal = idxScatterBuf_.Get<int32_t>();
    __local_mem__ RangeType_* idxChAddr = (__local_mem__ RangeType_*)idxChLocal.GetPhyAddr();
    __local_mem__ int32_t* idxScatterAddr = (__local_mem__ int32_t*)idxScatterLocal.GetPhyAddr();

    RangeType_ chStride = static_cast<RangeType_>(spatialBlock);
    int32_t scatterStride = static_cast<int32_t>(outBlock);
    uint16_t chLoop = static_cast<uint16_t>(ops::CeilDiv(vfLen_, idxVLSize_));
    uint16_t scatterLoop = static_cast<uint16_t>(ops::CeilDiv(vfLen_, vfLenFp32_));

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<RangeType_> srcReg;
        AscendC::MicroAPI::RegTensor<RangeType_> dstReg;
        AscendC::MicroAPI::MaskReg genMask = AscendC::MicroAPI::CreateMask<RangeType_>();
        AscendC::Reg::Arange(srcReg, 0);
        for (uint16_t i = 0; i < chLoop; ++i) {
            AscendC::Reg::Muls(dstReg, srcReg, chStride, genMask);
            AscendC::Reg::DataCopy(idxChAddr + i * idxVLSize_, dstReg, genMask);
            AscendC::Reg::Adds(srcReg, srcReg, static_cast<RangeType_>(idxVLSize_), genMask);
        }
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> srcScatter;
        AscendC::MicroAPI::RegTensor<int32_t> dstScatter;
        AscendC::MicroAPI::MaskReg scatterMask = AscendC::MicroAPI::CreateMask<int32_t>();
        AscendC::Reg::Arange(srcScatter, 0);
        for (uint16_t i = 0; i < scatterLoop; ++i) {
            AscendC::Reg::Muls(dstScatter, srcScatter, scatterStride, scatterMask);
            AscendC::Reg::DataCopy(idxScatterAddr + static_cast<uint32_t>(i) * vfLenFp32_, dstScatter, scatterMask);
            AscendC::Reg::Adds(srcScatter, srcScatter, static_cast<int32_t>(vfLenFp32_), scatterMask);
        }
    }
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::CopyIn(int64_t ncTotal, int64_t ncStart, int64_t dLo,
                                                                     int64_t spatialBlock, bool isSplit)
{
    LocalTensor<T> xLocal = shareBuf_.Get<T>();
    DataCopyExtParams params;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    if (!isSplit) {
        // dOut is not split: spatialBlock == spatialIn, and NCDHW is contiguous over the whole tile,
        // so one blockCount=1 transaction copies ncTotal*spatialIn elements (the original fast path).
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(ncTotal * spatialBlock * sizeof(T));
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        DataCopyPad(xLocal, xGm_[ncStart * spatialIn_], params, padParams);
    } else {
        // Split path: each channel contributes only its dOut block's input span (spatialBlock elements
        // from dLo*inHW). Those spans are not contiguous across channels, so one strided transaction
        // copies ncTotal rows, one per channel. PaddingMode::Compact keeps the UB rows contiguous (no
        // per-channel 32B gap, only the whole block is padded at its tail), so the kernel keeps the
        // compact layout throughout. srcStride (GM side) is in bytes.
        params.blockCount = static_cast<uint16_t>(ncTotal);
        params.blockLen = static_cast<uint32_t>(spatialBlock * sizeof(T));
        params.srcStride = static_cast<uint32_t>((spatialIn_ - spatialBlock) * sizeof(T));
        params.dstStride = 0;
        params.rsv = 0;
        DataCopyPad<T, PaddingMode::Compact>(xLocal, xGm_[ncStart * spatialIn_ + dLo * inHW_], params, padParams);
    }
    // shareBuf_ is a plain TBuf, so the MTE2 -> V handover that TQue used to provide is manual:
    // GatherTranspose must not read the staging area before this copy lands.
    event_t eventMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventMte2ToV);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::GatherTranspose(const LocalTensor<T>& xLocal,
                                                                              int64_t groupIdx, int64_t ncNum,
                                                                              int64_t spatialBlock)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<RangeType_> idxLocal = idxChBuf_.Get<RangeType_>();

    // CopyIn laid out all groups back to back with contiguous per-channel rows of spatialBlock (the
    // split path uses PaddingMode::Compact, so there is no per-channel gap); pick this group's slice
    // on both sides. The gather index stays within one group's vfLen channels, keeping the b16 uint16
    // index in range.
    __local_mem__ T* xInAddr = (__local_mem__ T*)xLocal.GetPhyAddr() + groupIdx * ncFactor_ * spatialBlock;
    __local_mem__ T* transAddr = (__local_mem__ T*)transLocal.GetPhyAddr() +
                                 groupIdx * spatialBlock * static_cast<int64_t>(vfLen_);
    __local_mem__ RangeType_* idxAddr = (__local_mem__ RangeType_*)idxLocal.GetPhyAddr();

    uint32_t ncMask = static_cast<uint32_t>(ncNum);
    uint32_t spatial = static_cast<uint32_t>(spatialBlock);
    // P1-8: the loop body is a tight Gather -> Store dependency, so a plain per-s loop stalls on
    // every gather. Issuing GT_UNROLL independent gathers into distinct registers before their
    // stores lets each gather's latency be covered by the next one.
    uint16_t mainLoop = static_cast<uint16_t>(spatial / GT_UNROLL);
    uint16_t tailLoop = static_cast<uint16_t>(spatial % GT_UNROLL);
    uint32_t tailStart = static_cast<uint32_t>(mainLoop) * GT_UNROLL;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> xReg0;
        AscendC::MicroAPI::RegTensor<T> xReg1;
        AscendC::MicroAPI::RegTensor<T> xReg2;
        AscendC::MicroAPI::RegTensor<T> xReg3;
        AscendC::MicroAPI::RegTensor<RangeType_> idxReg;
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<T>(ncMask);
        AscendC::Reg::DataCopy(idxReg, idxAddr);
        for (uint16_t i = 0; i < mainLoop; ++i) {
            uint32_t s = static_cast<uint32_t>(i) * GT_UNROLL;
            AscendC::Reg::DataCopyGather((AscendC::Reg::RegTensor<T>&)xReg0, xInAddr + s,
                                         (AscendC::Reg::RegTensor<IdxType_>&)idxReg, mask);
            AscendC::Reg::DataCopyGather((AscendC::Reg::RegTensor<T>&)xReg1, xInAddr + s + 1,
                                         (AscendC::Reg::RegTensor<IdxType_>&)idxReg, mask);
            AscendC::Reg::DataCopyGather((AscendC::Reg::RegTensor<T>&)xReg2, xInAddr + s + 2,
                                         (AscendC::Reg::RegTensor<IdxType_>&)idxReg, mask);
            AscendC::Reg::DataCopyGather((AscendC::Reg::RegTensor<T>&)xReg3, xInAddr + s + 3,
                                         (AscendC::Reg::RegTensor<IdxType_>&)idxReg, mask);
            AscendC::Reg::DataCopy(transAddr + s * vfLen_, xReg0, mask);
            AscendC::Reg::DataCopy(transAddr + (s + 1) * vfLen_, xReg1, mask);
            AscendC::Reg::DataCopy(transAddr + (s + 2) * vfLen_, xReg2, mask);
            AscendC::Reg::DataCopy(transAddr + (s + 3) * vfLen_, xReg3, mask);
        }
        for (uint16_t t = 0; t < tailLoop; ++t) {
            uint32_t s = tailStart + t;
            AscendC::Reg::DataCopyGather((AscendC::Reg::RegTensor<T>&)xReg0, xInAddr + s,
                                         (AscendC::Reg::RegTensor<IdxType_>&)idxReg, mask);
            AscendC::Reg::DataCopy(transAddr + s * vfLen_, xReg0, mask);
        }
    }
}

// P0-1: Compute scatters the pooled fp32 results straight into shareBuf_ in channel-major layout,
// which removes the whole TransposeBack pass. The scatter is always fp32 (vscatter has no f16
// overload here); CopyOut casts down to T once per tile for non-fp32 dtypes.
template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::Compute(int64_t groupIdx, int64_t ncNum, int64_t odStart,
                                                                      int64_t odNum, int64_t dLo, int64_t spatialBlock,
                                                                      int64_t outBlock)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    // the staged input in shareBuf_ is dead by now (the whole tile was transposed into transBuf_),
    // so the same memory is re-viewed as the packed fp32 output
    LocalTensor<float> yTransLocal = shareBuf_.Get<float>();
    LocalTensor<int32_t> idxScatterLocal = idxScatterBuf_.Get<int32_t>();

    // transBuf holds all groups of the tile; index into this group's slice (compact rows of
    // spatialBlock). The output is packed per group with row length outBlock (only this dOut block's
    // points), matching idxScatter[c] = c*outBlock, so the group base and the upper-half scatter
    // offset both use outBlock.
    __ubuf__ T* transAddr = (__ubuf__ T*)transLocal.GetPhyAddr() + groupIdx * spatialBlock * static_cast<int64_t>(vfLen_);
    __ubuf__ float* yTransAddr = (__ubuf__ float*)yTransLocal.GetPhyAddr() + groupIdx * ncFactor_ * outBlock;
    __local_mem__ int32_t* idxScatterAddr = (__local_mem__ int32_t*)idxScatterLocal.GetPhyAddr();

    int64_t dIn = tilingData_.dIn;
    int64_t hIn = tilingData_.hIn;
    int64_t wIn = tilingData_.wIn;
    int64_t dOut = tilingData_.dOut;
    int64_t hOut = tilingData_.hOut;
    int64_t wOut = tilingData_.wOut;
    // b16 packs 2 * vfLenFp32 channels per gather-transposed row, so one output point needs two
    // fp32 accumulators. P1-3: both halves share a single window loop -- the scalar address chain
    // s = (d*hIn+h)*wIn+w is computed once instead of twice, and the two accumulation chains are
    // independent, so they interleave in the vector pipe instead of running back to back.
    // (P1-4, an int64 -> uint32 offset-increment rewrite of this same chain, was measured on A5
    // and regressed, so the original scalar chain is kept -- see performance_optimization.md.)
    constexpr bool twoHalf = !IsSameType<T, float>::value;
    uint32_t half2Off = vfLenFp32_;

    // only this dOut block's output points; window bounds use global dIn/dOut, addresses subtract dLo
    for (int64_t od = odStart; od < odStart + odNum; ++od) {
        int64_t d0 = od * dIn / dOut;
        int64_t d1 = ((od + 1) * dIn + dOut - 1) / dOut;
        for (int64_t oh = 0; oh < hOut; ++oh) {
            int64_t h0 = oh * hIn / hOut;
            int64_t h1 = ((oh + 1) * hIn + hOut - 1) / hOut;
            for (int64_t ow = 0; ow < wOut; ++ow) {
                int64_t w0 = ow * wIn / wOut;
                int64_t w1 = ((ow + 1) * wIn + wOut - 1) / wOut;
                int32_t cnt = static_cast<int32_t>((d1 - d0) * (h1 - h0) * (w1 - w0));
                // output offset within this block's packed row
                int64_t outIdx = ((od - odStart) * hOut + oh) * wOut + ow;
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<float> sumLo;
                    AscendC::MicroAPI::RegTensor<float> sumHi;
                    AscendC::MicroAPI::RegTensor<float> inLo;
                    AscendC::MicroAPI::RegTensor<float> inHi;
                    AscendC::MicroAPI::RegTensor<float> avgReg;
                    AscendC::MicroAPI::RegTensor<float> cntReg;
                    AscendC::MicroAPI::RegTensor<int32_t> cntRegInt;
                    AscendC::MicroAPI::RegTensor<int32_t> idxScatterReg;
                    AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::CreateMask<int32_t>();
                    // the scatter index vector must live in a register, not be read from UB
                    AscendC::Reg::DataCopy(idxScatterReg, idxScatterAddr);
                    AscendC::MicroAPI::Duplicate(cntRegInt, cnt);
                    AscendC::MicroAPI::Cast<float, int32_t, castTraitGatherI32Fp32>(cntReg, cntRegInt, mask);

                    AscendC::MicroAPI::Duplicate(sumLo, static_cast<float>(0));
                    if constexpr (twoHalf) {
                        AscendC::MicroAPI::Duplicate(sumHi, static_cast<float>(0));
                    }
                    for (uint16_t dd = 0; dd < static_cast<uint16_t>(d1 - d0); ++dd) {
                        int64_t d = d0 + dd - dLo; // local d within the staged block
                        for (uint16_t hh = 0; hh < static_cast<uint16_t>(h1 - h0); ++hh) {
                            int64_t h = h0 + hh;
                            for (uint16_t ww = 0; ww < static_cast<uint16_t>(w1 - w0); ++ww) {
                                int64_t w = w0 + ww;
                                uint32_t s = static_cast<uint32_t>((d * hIn + h) * wIn + w);
                                if constexpr (twoHalf) {
                                    // one scalar address chain feeds both halves
                                    ops::LoadTwoTensorForDtypeT<T>(transAddr, transAddr, inLo, inHi, mask, mask,
                                                                   s * vfLen_, s * vfLen_ + half2Off);
                                    AscendC::MicroAPI::Add(sumLo, inLo, sumLo, mask);
                                    AscendC::MicroAPI::Add(sumHi, inHi, sumHi, mask);
                                } else {
                                    ops::LoadOneTensorForDtypeT<T>(transAddr, inLo, mask, s * vfLen_);
                                    AscendC::MicroAPI::Add(sumLo, inLo, sumLo, mask);
                                }
                            }
                        }
                    }
                    AscendC::MicroAPI::Div(avgReg, sumLo, cntReg, mask);
                    // scatter avgReg into yTrans[c, outIdx] for the first vfLenFp32 channels
                    AscendC::Reg::DataCopyScatter(yTransAddr + outIdx, avgReg,
                                                  (AscendC::Reg::RegTensor<uint32_t>&)idxScatterReg, mask);
                    if constexpr (twoHalf) {
                        AscendC::MicroAPI::Div(avgReg, sumHi, cntReg, mask);
                        // channels vfLenFp32..2*vfLenFp32-1 start half2Off rows further into the packed block
                        AscendC::Reg::DataCopyScatter(yTransAddr + outIdx + half2Off * outBlock, avgReg,
                                                      (AscendC::Reg::RegTensor<uint32_t>&)idxScatterReg, mask);
                    }
                }
            }
        }
    }
}

// The output view of shareBuf_ is packed per group with row length outBlock (this dOut block's points
// only), contiguous across channels. Non-split: outBlock == outDHW and the whole tile is contiguous
// in GM, so one blockCount=1 transaction writes it. Split: each channel's block lands at
// yGm[c*outDHW + odStart*outHW], so a strided PaddingMode::Compact DataCopyPad (blockCount = ncTotal
// rows, dstStride = the rest of each channel's outDHW) writes the whole tile from the contiguous UB.
// It holds fp32; non-fp32 dtypes are cast down into transBuf_ (dead by now) first.
template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::CopyOut(int64_t ncTotal, int64_t ncStart,
                                                                      int64_t odStart, int64_t outBlock, bool isSplit)
{
    LocalTensor<float> yTransLocal = shareBuf_.Get<float>();
    int64_t total = ncTotal * outBlock;

    DataCopyExtParams params;
    if (!isSplit) {
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(total * sizeof(T));
        params.srcStride = 0;
        params.dstStride = 0;
    } else {
        params.blockCount = static_cast<uint16_t>(ncTotal);
        params.blockLen = static_cast<uint32_t>(outBlock * sizeof(T));
        params.srcStride = 0;
        params.dstStride = static_cast<uint32_t>((outDHW_ - outBlock) * sizeof(T));
    }
    params.rsv = 0;

    int64_t yOffset = ncStart * outDHW_ + odStart * outHW_;
    event_t eventVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    event_t eventMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

    if constexpr (IsSameType<T, float>::value) {
        SetFlag<HardEvent::V_MTE3>(eventVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventVToMte3);
        if (isSplit) {
            DataCopyPad<T, PaddingMode::Compact>(yGm_[yOffset], yTransLocal, params);
        } else {
            DataCopyPad(yGm_[yOffset], yTransLocal, params);
        }
    } else {
        // transBuf_ is dead once the tile's last group has been computed, so it doubles as the
        // fp32 -> T cast destination; it was sized for this in Init().
        LocalTensor<T> castLocal = transBuf_.Get<T>();
        __local_mem__ float* srcAddr = (__local_mem__ float*)yTransLocal.GetPhyAddr();
        __local_mem__ T* dstAddr = (__local_mem__ T*)castLocal.GetPhyAddr();
        uint16_t castLoop = static_cast<uint16_t>(ops::CeilDiv(total, static_cast<int64_t>(vfLenFp32_)));
        uint32_t remain = static_cast<uint32_t>(total);
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> srcReg;
            AscendC::MicroAPI::MaskReg castMask;
            for (uint16_t i = 0; i < castLoop; ++i) {
                // UpdateMask takes remain by reference and decrements it, so it must be an lvalue
                castMask = AscendC::MicroAPI::UpdateMask<float>(remain);
                AscendC::Reg::DataCopy(srcReg, srcAddr + static_cast<uint32_t>(i) * vfLenFp32_);
                ops::StoreOneTensorForDtypeT<T>(dstAddr, srcReg, castMask, static_cast<uint32_t>(i) * vfLenFp32_);
            }
        }
        SetFlag<HardEvent::V_MTE3>(eventVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventVToMte3);
        if (isSplit) {
            DataCopyPad<T, PaddingMode::Compact>(yGm_[yOffset], castLocal, params);
        } else {
            DataCopyPad(yGm_[yOffset], castLocal, params);
        }
    }
    // WAR against the next tile. shareBuf_ is now the first thing the next tile touches (CopyIn's
    // MTE2 write), so the barrier that used to be MTE3_V must become MTE3_MTE2.
    SetFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
    if constexpr (!IsSameType<T, float>::value) {
        // this path copied out of transBuf_, which the next tile's GatherTranspose rewrites from V.
        // (the cast's read of shareBuf_ is covered transitively: V cast -> V_MTE3 -> MTE3_MTE2.)
        event_t eventMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventMte3ToV);
    }
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::Process()
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }
    if (startTaskIdx_ >= endTaskIdx_) {
        return;
    }

    int64_t ncOuter = tilingData_.ncOuter;
    int64_t dIn = tilingData_.dIn;
    int64_t dOut = tilingData_.dOut;
    // each task = one (dOut block, nc tile) pair; flattened index decomposes as
    // doBlockIdx = task / tileNum, ncTileIdx = task % tileNum.
    for (int64_t task = startTaskIdx_; task < endTaskIdx_; ++task) {
        int64_t doBlockIdx = task / tileNum_;
        int64_t ncTileIdx = task % tileNum_;

        // dOut block -> output-D range [odStart, odStart+odNum) and staged input-D range [dLo, dHi)
        int64_t odStart = doBlockIdx * doFactor_;
        int64_t odNum = (doBlockIdx == doOuter_ - 1) ? doTail_ : doFactor_;
        int64_t dLo = odStart * dIn / dOut;
        int64_t dHi = ((odStart + odNum) * dIn + dOut - 1) / dOut;
        int64_t dInBlock = dHi - dLo;
        int64_t spatialBlock = dInBlock * inHW_;
        int64_t outBlock = odNum * outHW_;
        // dOut is split only when there is more than one block; the single-block case keeps the
        // original contiguous blockCount=1 CopyIn/CopyOut fast path.
        bool isSplit = (doOuter_ > 1);

        // index vectors depend on this block's spatialBlock/outBlock, so regenerate per task
        GenIndices(spatialBlock, outBlock);
        AscendC::PipeBarrier<PIPE_V>();

        int64_t groupStart = ncTileIdx * ncBatch_;
        int64_t groupNum = ncOuter - groupStart;
        if (groupNum > ncBatch_) {
            groupNum = ncBatch_;
        }
        // only the very last nc group of the whole tensor may be short
        bool hasTail = (groupStart + groupNum == ncOuter);
        int64_t ncTotal = (groupNum - 1) * ncFactor_ + (hasTail ? tilingData_.ncTail : ncFactor_);
        int64_t ncStart = groupStart * ncFactor_;

        CopyIn(ncTotal, ncStart, dLo, spatialBlock, isSplit);
        LocalTensor<T> xLocal = shareBuf_.Get<T>();
        // transpose the whole tile first: all groups are gathered back to back into their own
        // transBuf slices, so the per-group Gather -> Store stream is one long uninterrupted run
        // instead of being cut into groupNum pieces by Compute and its PipeBarrier.
        for (int64_t g = 0; g < groupNum; ++g) {
            int64_t ncNum = (hasTail && g == groupNum - 1) ? tilingData_.ncTail : ncFactor_;
            GatherTranspose(xLocal, g, ncNum, spatialBlock);
        }
        // the staged input is fully consumed here; Compute below re-views shareBuf_ as fp32 output.
        // Both are V-pipe accesses, so this same-pipe barrier is the whole WAR protection needed.
        AscendC::PipeBarrier<PIPE_V>();
        for (int64_t g = 0; g < groupNum; ++g) {
            int64_t ncNum = (hasTail && g == groupNum - 1) ? tilingData_.ncTail : ncFactor_;
            Compute(g, ncNum, odStart, odNum, dLo, spatialBlock, outBlock);
        }
        AscendC::PipeBarrier<PIPE_V>();
        CopyOut(ncTotal, ncStart, odStart, outBlock, isSplit);
    }
}
} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_GATHER_TRANS_H_
