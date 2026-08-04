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
 * Flow per NC-tile: one CopyIn -> one gather transpose (move NC axis to tail) ->
 * multiple MicroAPI compute (avg pool over D*H*W windows across channels) -> one CopyOut.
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

template <typename T, typename ID_T>
class AdaptiveAvgPool3dGatherTrans {
public:
    __aicore__ inline AdaptiveAvgPool3dGatherTrans(
        const AdaptivePool3DTiling::AdaptivePool3dGatherTransTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void CopyIn(int64_t ncNum, int64_t ncStart);
    __aicore__ inline void GatherTranspose(int64_t ncNum);
    __aicore__ inline void Compute(int64_t ncNum);
    __aicore__ inline void CopyOut(int64_t ncNum, int64_t ncStart);
    __aicore__ inline void Process();

protected:
    // gather (NC axis -> tail) uses element-size-matched index type, following transpose_with_gather.h
    using RangeType_ = typename std::conditional<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>::type;
    using IdxType_ = typename std::conditional<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>::type;

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    TBuf<TPosition::VECCALC> transBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> yTransBuf_;
    TBuf<TPosition::VECCALC> idxBuf_;
    GlobalTensor<T> xGm_, yGm_;

    int64_t spatialIn_ = 1; // dIn * hIn * wIn
    int64_t inHW_ = 1;      // hIn * wIn
    int64_t outDHW_ = 1;    // dOut * hOut * wOut
    int64_t outHW_ = 1;     // hOut * wOut
    int64_t outDHWAlign_ = 1;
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
    // outDHWAlign_ is the row stride of both yTransBuf_ (float) and outQue_ (T). It must keep
    // every row 32B-aligned for *both* dtypes, otherwise DataCopyPad cannot express the gap:
    // its srcStride is counted in 32B dataBlocks and each block is padded up to a whole
    // dataBlock on the UB side. For bf16/fp16 a stride of CeilAlign(outDHW_, 8) elements is
    // only 16B-aligned, which would make DataCopyPad skip every other channel.
    uint32_t ubAlignT = platform::GetUbBlockSize() / sizeof(T);
    uint32_t alignUnit = ubAlignFp32_ > ubAlignT ? ubAlignFp32_ : ubAlignT;
    outDHWAlign_ = ops::CeilAlign(outDHW_, static_cast<int64_t>(alignUnit));

    int64_t curTileNum = tilingData_.blockFactor;
    if (GetBlockIdx() == tilingData_.useCoreNum - 1) {
        curTileNum = tilingData_.blockTail;
    }
    startTileIdx_ = GetBlockIdx() * tilingData_.blockFactor;
    endTileIdx_ = startTileIdx_ + curTileNum;

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    int64_t ncFactor = tilingData_.ncFactor; // == vfLen_
    // inQue: [ncFactor, spatialIn] of T
    pipe_.InitBuffer(inQue_, 1, ncFactor * spatialIn_ * sizeof(T));
    // transBuf: [spatialIn, vfLen] of T (channels along the tail, row stride vfLen)
    pipe_.InitBuffer(transBuf_, spatialIn_ * vfLen_ * sizeof(T));
    // outBuf: [outDHW, vfLen] of float
    pipe_.InitBuffer(outBuf_, outDHW_ * vfLen_ * sizeof(float));
    // yTransBuf: [vfLen, outDHWAlign] of float (channel-major, transposed back)
    pipe_.InitBuffer(yTransBuf_, vfLen_ * outDHWAlign_ * sizeof(float));
    // outQue: [vfLen, outDHWAlign] of T (cast result)
    pipe_.InitBuffer(outQue_, 1, vfLen_ * outDHWAlign_ * sizeof(T));
    // index buffer: enough for max(vfLen, outDHW) int32 entries
    uint64_t idxCnt = static_cast<uint64_t>(vfLen_) > static_cast<uint64_t>(outDHW_) ? static_cast<uint64_t>(vfLen_) :
                                                                                       static_cast<uint64_t>(outDHW_);
    pipe_.InitBuffer(idxBuf_,
                     ops::CeilAlign(idxCnt * sizeof(int32_t), static_cast<uint64_t>(platform::GetUbBlockSize())));
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::CopyIn(int64_t ncNum, int64_t ncStart)
{
    LocalTensor<T> xLocal = inQue_.AllocTensor<T>();
    // NCDHW is contiguous: copy ncNum * spatialIn elements starting at channel ncStart.
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(ncNum * spatialIn_ * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[ncStart * spatialIn_], params, padParams);
    inQue_.EnQue(xLocal);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::GatherTranspose(int64_t ncNum)
{
    LocalTensor<T> xLocal = inQue_.DeQue<T>();
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<RangeType_> idxLocal = idxBuf_.Get<RangeType_>();

    __local_mem__ T* xInAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ T* transAddr = (__local_mem__ T*)transLocal.GetPhyAddr();
    __local_mem__ RangeType_* idxAddr = (__local_mem__ RangeType_*)idxLocal.GetPhyAddr();

    RangeType_ chStride = static_cast<RangeType_>(spatialIn_); // idx[c] = c * spatialIn
    uint16_t genLoop = static_cast<uint16_t>(ops::CeilDiv(vfLen_, idxVLSize_));
    uint32_t ncMask = static_cast<uint32_t>(ncNum);
    uint32_t spatial = static_cast<uint32_t>(spatialIn_);

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<RangeType_> srcReg;
        AscendC::MicroAPI::RegTensor<RangeType_> dstReg;
        AscendC::MicroAPI::MaskReg genMask = AscendC::MicroAPI::CreateMask<RangeType_>();
        AscendC::Reg::Arange(srcReg, 0);
        for (uint16_t i = 0; i < genLoop; ++i) {
            AscendC::Reg::Muls(dstReg, srcReg, chStride, genMask);
            AscendC::Reg::DataCopy(idxAddr + i * idxVLSize_, dstReg, genMask);
            AscendC::Reg::Adds(srcReg, srcReg, static_cast<RangeType_>(idxVLSize_), genMask);
        }
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> xReg;
        AscendC::MicroAPI::RegTensor<RangeType_> idxReg;
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<T>(ncMask);
        AscendC::Reg::DataCopy(idxReg, idxAddr);
        for (uint16_t s = 0; s < static_cast<uint16_t>(spatial); ++s) {
            AscendC::Reg::DataCopyGather((AscendC::Reg::RegTensor<T>&)xReg, xInAddr + s,
                                         (AscendC::Reg::RegTensor<IdxType_>&)idxReg, mask);
            AscendC::Reg::DataCopy(transAddr + static_cast<uint32_t>(s) * vfLen_, xReg, mask);
        }
    }
    inQue_.FreeTensor(xLocal);
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::Compute(int64_t ncNum)
{
    (void)ncNum;
    LocalTensor<T> transLocal = transBuf_.Get<T>();
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    __ubuf__ T* transAddr = (__ubuf__ T*)transLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    int64_t dIn = tilingData_.dIn;
    int64_t hIn = tilingData_.hIn;
    int64_t wIn = tilingData_.wIn;
    int64_t dOut = tilingData_.dOut;
    int64_t hOut = tilingData_.hOut;
    int64_t wOut = tilingData_.wOut;
    bool twoHalf = !IsSameType<T, float>::value;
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
                    AscendC::MicroAPI::RegTensor<float> sumReg;
                    AscendC::MicroAPI::RegTensor<float> inReg;
                    AscendC::MicroAPI::RegTensor<float> avgReg;
                    AscendC::MicroAPI::RegTensor<float> cntReg;
                    AscendC::MicroAPI::RegTensor<int32_t> cntRegInt;
                    AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::CreateMask<int32_t>();
                    AscendC::MicroAPI::Duplicate(cntRegInt, cnt);
                    AscendC::MicroAPI::Cast<float, int32_t, castTraitGatherI32Fp32>(cntReg, cntRegInt, mask);

                    AscendC::MicroAPI::Duplicate(sumReg, static_cast<float>(0));
                    for (uint16_t dd = 0; dd < static_cast<uint16_t>(d1 - d0); ++dd) {
                        int64_t d = d0 + dd;
                        for (uint16_t hh = 0; hh < static_cast<uint16_t>(h1 - h0); ++hh) {
                            int64_t h = h0 + hh;
                            for (uint16_t ww = 0; ww < static_cast<uint16_t>(w1 - w0); ++ww) {
                                int64_t w = w0 + ww;
                                uint32_t s = static_cast<uint32_t>((d * hIn + h) * wIn + w);
                                ops::LoadOneTensorForDtypeT<T>(transAddr, inReg, mask, s * vfLen_);
                                AscendC::MicroAPI::Add(sumReg, inReg, sumReg, mask);
                            }
                        }
                    }
                    AscendC::MicroAPI::Div(avgReg, sumReg, cntReg, mask);
                    AscendC::MicroAPI::DataCopy(outAddr + outIdx * vfLen_, avgReg, mask);

                    if (twoHalf) {
                        AscendC::MicroAPI::Duplicate(sumReg, static_cast<float>(0));
                        for (uint16_t dd = 0; dd < static_cast<uint16_t>(d1 - d0); ++dd) {
                            int64_t d = d0 + dd;
                            for (uint16_t hh = 0; hh < static_cast<uint16_t>(h1 - h0); ++hh) {
                                int64_t h = h0 + hh;
                                for (uint16_t ww = 0; ww < static_cast<uint16_t>(w1 - w0); ++ww) {
                                    int64_t w = w0 + ww;
                                    uint32_t s = static_cast<uint32_t>((d * hIn + h) * wIn + w);
                                    ops::LoadOneTensorForDtypeT<T>(transAddr, inReg, mask, s * vfLen_ + half2Off);
                                    AscendC::MicroAPI::Add(sumReg, inReg, sumReg, mask);
                                }
                            }
                        }
                        AscendC::MicroAPI::Div(avgReg, sumReg, cntReg, mask);
                        AscendC::MicroAPI::DataCopy(outAddr + outIdx * vfLen_ + half2Off, avgReg, mask);
                    }
                }
            }
        }
    }
}

template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dGatherTrans<T, ID_T>::CopyOut(int64_t ncNum, int64_t ncStart)
{
    LocalTensor<float> outLocal = outBuf_.Get<float>();
    LocalTensor<float> yTransLocal = yTransBuf_.Get<float>();
    LocalTensor<int32_t> idxLocal = idxBuf_.Get<int32_t>();

    __local_mem__ float* outAddr = (__local_mem__ float*)outLocal.GetPhyAddr();
    __local_mem__ float* yTransAddr = (__local_mem__ float*)yTransLocal.GetPhyAddr();
    __local_mem__ int32_t* idxAddr = (__local_mem__ int32_t*)idxLocal.GetPhyAddr();

    int32_t rowStride = static_cast<int32_t>(vfLen_); // idx[o] = o * vfLen
    uint32_t outLen = static_cast<uint32_t>(outDHW_);
    uint32_t genLoop = static_cast<uint32_t>(ops::CeilDiv(outLen, vfLenFp32_));

    // generate idx[o] = o * vfLen for o in [0, outDHW)
    __VEC_SCOPE__
    {
        uint32_t genBudget = outLen;
        AscendC::MicroAPI::RegTensor<int32_t> srcReg;
        AscendC::MicroAPI::RegTensor<int32_t> dstReg;
        AscendC::MicroAPI::MaskReg genMask;
        AscendC::Reg::Arange(srcReg, 0);
        for (uint16_t i = 0; i < static_cast<uint16_t>(genLoop); ++i) {
            genMask = AscendC::MicroAPI::UpdateMask<int32_t>(genBudget);
            AscendC::Reg::Muls(dstReg, srcReg, rowStride, genMask);
            AscendC::Reg::DataCopy(idxAddr + static_cast<uint32_t>(i) * vfLenFp32_, dstReg, genMask);
            AscendC::Reg::Adds(srcReg, srcReg, static_cast<int32_t>(vfLenFp32_), genMask);
        }
    }

    // transpose back: yTrans[c, o] = out[o, c]
    __VEC_SCOPE__
    {
        uint32_t transBudget = outLen;
        AscendC::MicroAPI::RegTensor<float> fReg;
        AscendC::MicroAPI::RegTensor<int32_t> idxReg;
        AscendC::MicroAPI::MaskReg mask;
        for (uint16_t i = 0; i < static_cast<uint16_t>(genLoop); ++i) {
            uint32_t chunk = static_cast<uint32_t>(i) * vfLenFp32_;
            mask = AscendC::MicroAPI::UpdateMask<float>(transBudget);
            AscendC::Reg::DataCopy(idxReg, idxAddr + chunk);
            for (uint16_t c = 0; c < static_cast<uint16_t>(ncNum); ++c) {
                AscendC::Reg::DataCopyGather((AscendC::Reg::RegTensor<float>&)fReg, outAddr + c,
                                             (AscendC::Reg::RegTensor<uint32_t>&)idxReg, mask);
                AscendC::Reg::DataCopy(yTransAddr + static_cast<uint32_t>(c) * outDHWAlign_ + chunk, fReg, mask);
            }
        }
    }

    // cast float -> T and copy out (channel-major, contiguous in GM)
    DataCopyExtParams params;
    params.blockCount = static_cast<uint16_t>(ncNum);
    params.blockLen = static_cast<uint32_t>(outDHW_ * sizeof(T));
    // src is in UB (VECOUT), so srcStride is in 32-byte dataBlock units, not bytes.
    // A non-32B-aligned blockLen is padded up to a whole dataBlock on the UB side, so the
    // gap is measured from the padded end of one row to the start of the next.
    int64_t ubBlock = static_cast<int64_t>(platform::GetUbBlockSize());
    int64_t rowBytes = outDHWAlign_ * static_cast<int64_t>(sizeof(T));
    int64_t usedBytes = ops::CeilAlign(outDHW_ * static_cast<int64_t>(sizeof(T)), ubBlock);
    params.srcStride = static_cast<uint32_t>((rowBytes - usedBytes) / ubBlock);
    params.dstStride = 0;
    params.rsv = 0;

    if constexpr (IsSameType<T, float>::value) {
        event_t eventVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventVToMte3);
        DataCopyPad(yGm_[ncStart * outDHW_], yTransLocal, params);
        // WAR: next tile's transpose writes yTransBuf_ again, wait for this copy to drain.
        event_t eventMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventMte3ToV);

    } else {
        LocalTensor<T> yOutLocal = outQue_.AllocTensor<T>();
        if constexpr (IsSameType<T, half>::value) {
            Cast(yOutLocal, yTransLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(ncNum * outDHWAlign_));
        } else {
            Cast(yOutLocal, yTransLocal, RoundMode::CAST_RINT, static_cast<uint32_t>(ncNum * outDHWAlign_));
        }
        outQue_.EnQue(yOutLocal);
        yOutLocal = outQue_.DeQue<T>();
        DataCopyPad(yGm_[ncStart * outDHW_], yOutLocal, params);
        outQue_.FreeTensor(yOutLocal);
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
    int64_t ncFactor = tilingData_.ncFactor;
    for (int64_t tile = startTileIdx_; tile < endTileIdx_; ++tile) {
        int64_t ncNum = (tile == tilingData_.ncOuter - 1) ? tilingData_.ncTail : ncFactor;
        int64_t ncStart = tile * ncFactor;

        CopyIn(ncNum, ncStart);
        GatherTranspose(ncNum);
        AscendC::PipeBarrier<PIPE_V>();
        Compute(ncNum);
        AscendC::PipeBarrier<PIPE_V>();
        CopyOut(ncNum, ncStart);
    }
}
} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_GATHER_TRANS_H_
