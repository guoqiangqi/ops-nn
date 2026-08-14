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

constexpr uint32_t GT_UNROLL = 4;

template <typename T, typename ID_T>
class AdaptiveAvgPool3dGatherTrans {
public:
    __aicore__ inline AdaptiveAvgPool3dGatherTrans(
        const AdaptivePool3DTiling::AdaptivePool3dGatherTransTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void GenIndices();
    __aicore__ inline void CopyIn(int64_t ncTotal, int64_t ncStart);
    __aicore__ inline void GatherTranspose(const LocalTensor<T>& xLocal, int64_t groupIdx, int64_t ncNum);
    __aicore__ inline void Compute(int64_t groupIdx, int64_t ncNum);
    __aicore__ inline void CopyOut(int64_t ncTotal, int64_t ncStart);
    __aicore__ inline void Process();

protected:
    using RangeType_ = typename std::conditional<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>::type;
    using IdxType_ = typename std::conditional<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>::type;

    TPipe pipe_;
    TBuf<TPosition::VECCALC> transBuf_;
    TBuf<TPosition::VECCALC> shareBuf_;
    TBuf<TPosition::VECCALC> idxChBuf_;      // idx[c] = c * spatialIn, for GatherTranspose
    TBuf<TPosition::VECCALC> idxScatterBuf_; // idx[c] = c * outDHW,    for Compute scatter
    GlobalTensor<T> xGm_, yGm_;

    int64_t spatialIn_ = 1; // dIn * hIn * wIn
    int64_t inHW_ = 1;      // hIn * wIn
    int64_t outDHW_ = 1;    // dOut * hOut * wOut
    int64_t outHW_ = 1;     // hOut * wOut
    int64_t ncFactor_ = 1;
    int64_t ncBatch_ = 1;
    int64_t startTileIdx_ = 0;
    int64_t endTileIdx_ = 0;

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

    int64_t tileNum = ops::CeilDiv(tilingData_.ncOuter, ncBatch_);
    int64_t curTileNum = tilingData_.blockFactor;
    if (GetBlockIdx() == tilingData_.useCoreNum - 1) {
        curTileNum = tilingData_.blockTail;
    }
    startTileIdx_ = GetBlockIdx() * tilingData_.blockFactor;
    endTileIdx_ = startTileIdx_ + curTileNum;
    if (endTileIdx_ > tileNum) {
        endTileIdx_ = tileNum;
    }

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    int64_t maxNcTotal = ncBatch_ * ncFactor_;
    int64_t transBufSize = ncBatch_ * spatialIn_ * vfLen_ * sizeof(T);
    if constexpr (!IsSameType<T, float>::value) {
        int64_t castBufSize = maxNcTotal * outDHW_ * sizeof(T);
        transBufSize = transBufSize > castBufSize ? transBufSize : castBufSize;
    }
    pipe_.InitBuffer(transBuf_, transBufSize);
    int64_t stageInSize = maxNcTotal * spatialIn_ * sizeof(T);
    int64_t stageOutSize = maxNcTotal * outDHW_ * sizeof(float);
    pipe_.InitBuffer(shareBuf_, stageInSize > stageOutSize ? stageInSize : stageOutSize);
    uint32_t ubBlock = platform::GetUbBlockSize();
    pipe_.InitBuffer(idxChBuf_, ops::CeilAlign(static_cast<uint32_t>(vfLen_ * sizeof(int32_t)), ubBlock));
    pipe_.InitBuffer(idxScatterBuf_, ops::CeilAlign(static_cast<uint32_t>(vfLen_ * sizeof(int32_t)), ubBlock));
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::GenIndices()
{
    LocalTensor<RangeType_> idxChLocal = idxChBuf_.Get<RangeType_>();
    LocalTensor<int32_t> idxScatterLocal = idxScatterBuf_.Get<int32_t>();
    __local_mem__ RangeType_* idxChAddr = (__local_mem__ RangeType_*)idxChLocal.GetPhyAddr();
    __local_mem__ int32_t* idxScatterAddr = (__local_mem__ int32_t*)idxScatterLocal.GetPhyAddr();

    RangeType_ chStride = static_cast<RangeType_>(spatialIn_);
    int32_t scatterStride = static_cast<int32_t>(outDHW_);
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
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::CopyIn(int64_t ncTotal, int64_t ncStart)
{
    LocalTensor<T> xLocal = shareBuf_.Get<T>();
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(ncTotal * spatialIn_ * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[ncStart * spatialIn_], params, padParams);
    event_t eventMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventMte2ToV);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::GatherTranspose(const LocalTensor<T>& xLocal,
                                                                              int64_t groupIdx, int64_t ncNum)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<RangeType_> idxLocal = idxChBuf_.Get<RangeType_>();

    __local_mem__ T* xInAddr = (__local_mem__ T*)xLocal.GetPhyAddr() + groupIdx * ncFactor_ * spatialIn_;
    __local_mem__ T* transAddr = (__local_mem__ T*)transLocal.GetPhyAddr() +
                                 groupIdx * spatialIn_ * static_cast<int64_t>(vfLen_);
    __local_mem__ RangeType_* idxAddr = (__local_mem__ RangeType_*)idxLocal.GetPhyAddr();

    uint32_t ncMask = static_cast<uint32_t>(ncNum);
    uint32_t spatial = static_cast<uint32_t>(spatialIn_);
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

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::Compute(int64_t groupIdx, int64_t ncNum)
{
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<float> yTransLocal = shareBuf_.Get<float>();
    LocalTensor<int32_t> idxScatterLocal = idxScatterBuf_.Get<int32_t>();

    // transBuf holds all groups of the tile; index into this group's slice
    __ubuf__ T* transAddr = (__ubuf__ T*)transLocal.GetPhyAddr() + groupIdx * spatialIn_ * static_cast<int64_t>(vfLen_);
    __ubuf__ float* yTransAddr = (__ubuf__ float*)yTransLocal.GetPhyAddr() + groupIdx * ncFactor_ * outDHW_;
    __local_mem__ int32_t* idxScatterAddr = (__local_mem__ int32_t*)idxScatterLocal.GetPhyAddr();

    int64_t dIn = tilingData_.dIn;
    int64_t hIn = tilingData_.hIn;
    int64_t wIn = tilingData_.wIn;
    int64_t dOut = tilingData_.dOut;
    int64_t hOut = tilingData_.hOut;
    int64_t wOut = tilingData_.wOut;
    constexpr bool twoHalf = !IsSameType<T, float>::value;
    uint32_t half2Off = vfLenFp32_;

    for (int64_t od = 0; od < dOut; ++od) {
        int64_t d0 = od * dIn / dOut;
        int64_t d1 = ((od + 1) * dIn + dOut - 1) / dOut;
        for (int64_t oh = 0; oh < hOut; ++oh) {
            int64_t h0 = oh * hIn / hOut;
            int64_t h1 = ((oh + 1) * hIn + hOut - 1) / hOut;
            for (int64_t ow = 0; ow < wOut; ++ow) {
                int64_t w0 = ow * wIn / wOut;
                int64_t w1 = ((ow + 1) * wIn + wOut - 1) / wOut;
                int32_t cnt = static_cast<int32_t>((d1 - d0) * (h1 - h0) * (w1 - w0));
                int64_t outIdx = (od * hOut + oh) * wOut + ow;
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
                    AscendC::Reg::DataCopy(idxScatterReg, idxScatterAddr);
                    AscendC::MicroAPI::Duplicate(cntRegInt, cnt);
                    AscendC::MicroAPI::Cast<float, int32_t, castTraitGatherI32Fp32>(cntReg, cntRegInt, mask);

                    AscendC::MicroAPI::Duplicate(sumLo, static_cast<float>(0));
                    if constexpr (twoHalf) {
                        AscendC::MicroAPI::Duplicate(sumHi, static_cast<float>(0));
                    }
                    for (uint16_t dd = 0; dd < static_cast<uint16_t>(d1 - d0); ++dd) {
                        int64_t d = d0 + dd;
                        for (uint16_t hh = 0; hh < static_cast<uint16_t>(h1 - h0); ++hh) {
                            int64_t h = h0 + hh;
                            for (uint16_t ww = 0; ww < static_cast<uint16_t>(w1 - w0); ++ww) {
                                int64_t w = w0 + ww;
                                uint32_t s = static_cast<uint32_t>((d * hIn + h) * wIn + w);
                                if constexpr (twoHalf) {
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
                    AscendC::Reg::DataCopyScatter(yTransAddr + outIdx, avgReg,
                                                  (AscendC::Reg::RegTensor<uint32_t>&)idxScatterReg, mask);
                    if constexpr (twoHalf) {
                        AscendC::MicroAPI::Div(avgReg, sumHi, cntReg, mask);
                        AscendC::Reg::DataCopyScatter(yTransAddr + outIdx + half2Off * outDHW_, avgReg,
                                                      (AscendC::Reg::RegTensor<uint32_t>&)idxScatterReg, mask);
                    }
                }
            }
        }
    }
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::CopyOut(int64_t ncTotal, int64_t ncStart)
{
    LocalTensor<float> yTransLocal = shareBuf_.Get<float>();
    int64_t total = ncTotal * outDHW_;

    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(total * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;

    event_t eventVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    event_t eventMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

    if constexpr (IsSameType<T, float>::value) {
        SetFlag<HardEvent::V_MTE3>(eventVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventVToMte3);
        DataCopyPad(yGm_[ncStart * outDHW_], yTransLocal, params);
    } else {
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
                castMask = AscendC::MicroAPI::UpdateMask<float>(remain);
                AscendC::Reg::DataCopy(srcReg, srcAddr + static_cast<uint32_t>(i) * vfLenFp32_);
                ops::StoreOneTensorForDtypeT<T>(dstAddr, srcReg, castMask, static_cast<uint32_t>(i) * vfLenFp32_);
            }
        }
        SetFlag<HardEvent::V_MTE3>(eventVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventVToMte3);
        DataCopyPad(yGm_[ncStart * outDHW_], castLocal, params);
    }
    SetFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
    if constexpr (!IsSameType<T, float>::value) {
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
    if (startTileIdx_ >= endTileIdx_) {
        return;
    }
    GenIndices();
    AscendC::PipeBarrier<PIPE_V>();

    int64_t ncOuter = tilingData_.ncOuter;
    for (int64_t tile = startTileIdx_; tile < endTileIdx_; ++tile) {
        int64_t groupStart = tile * ncBatch_;
        int64_t groupNum = ncOuter - groupStart;
        if (groupNum > ncBatch_) {
            groupNum = ncBatch_;
        }
        bool hasTail = (groupStart + groupNum == ncOuter);
        int64_t ncTotal = (groupNum - 1) * ncFactor_ + (hasTail ? tilingData_.ncTail : ncFactor_);
        int64_t ncStart = groupStart * ncFactor_;

        CopyIn(ncTotal, ncStart);
        LocalTensor<T> xLocal = shareBuf_.Get<T>();
        for (int64_t g = 0; g < groupNum; ++g) {
            int64_t ncNum = (hasTail && g == groupNum - 1) ? tilingData_.ncTail : ncFactor_;
            GatherTranspose(xLocal, g, ncNum);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (int64_t g = 0; g < groupNum; ++g) {
            int64_t ncNum = (hasTail && g == groupNum - 1) ? tilingData_.ncTail : ncFactor_;
            Compute(g, ncNum);
        }
        AscendC::PipeBarrier<PIPE_V>();
        CopyOut(ncTotal, ncStart);
    }
}
} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_GATHER_TRANS_H_
