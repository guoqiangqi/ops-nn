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
 * \file adaptive_avg_pool3d_split_w.h
 * \brief Regbase implementation of adaptive_avg_pool3d split_w template (NDHWC format)
 */

#ifndef ADAPTIVE_AVG_POOL3D_SPLIT_W_REGBASE_H_
#define ADAPTIVE_AVG_POOL3D_SPLIT_W_REGBASE_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_pool3d_tiling_struct.h"

namespace AdaptivePool3dSplitW {
using namespace AscendC;
using namespace ops;

struct SplitWPoolShape {
    int64_t d;
    int64_t h;
    int64_t w;
    int64_t nstride;
    int64_t dstride;
    int64_t hstride;

    __aicore__ inline SplitWPoolShape() {}
    __aicore__ inline SplitWPoolShape(int64_t d, int64_t h, int64_t w)
        : d(d), h(h), w(w), nstride(d * h * w), dstride(h * w), hstride(w) {}
};

struct SplitWIndex {
    int64_t dstart;
    int64_t dend;
    int64_t hstart;
    int64_t hend;
    int64_t wstart;
    int64_t wend;

    __aicore__ inline SplitWIndex() {}
};

__aicore__ inline int64_t SplitWStartIndex(int64_t idx, int64_t osize, int64_t isize)
{
    return (idx / osize) * isize + ((idx % osize) * isize) / osize;
}

__aicore__ inline int64_t SplitWEndIndex(int64_t idx, int64_t osize, int64_t isize)
{
    return 1 + ((idx + 1) * isize - 1) / osize;
}

__aicore__ inline void SplitWOutputOffsetToInputIndex(
    int64_t offset, const SplitWPoolShape& outputShape, const SplitWPoolShape& inputShape, SplitWIndex& index)
{
    int64_t od = offset % outputShape.nstride / outputShape.dstride;
    int64_t oh = offset % outputShape.dstride / outputShape.hstride;
    int64_t ow = offset % outputShape.hstride;

    index.dstart = SplitWStartIndex(od, outputShape.d, inputShape.d);
    index.dend = SplitWEndIndex(od, outputShape.d, inputShape.d);
    index.hstart = SplitWStartIndex(oh, outputShape.h, inputShape.h);
    index.hend = SplitWEndIndex(oh, outputShape.h, inputShape.h);
    index.wstart = SplitWStartIndex(ow, outputShape.w, inputShape.w);
    index.wend = SplitWEndIndex(ow, outputShape.w, inputShape.w);
}

constexpr MicroAPI::CastTrait splitWCastFp32ToFp16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

constexpr MicroAPI::CastTrait splitWCastFp16ToFp32 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

template <typename T>
class AdaptiveAvgPool3dSplitW {
public:
    __aicore__ inline AdaptiveAvgPool3dSplitW(
        const AdaptivePool3DTiling::AdaptivePool3dSplitWTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe) {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitTiling();
    __aicore__ inline void CopyIn(int64_t offset, uint16_t blockCount, uint32_t blockLen);
    __aicore__ inline void CopyOut(int64_t outputPointIdx, int64_t len);
    __aicore__ inline void ReduceMeanWindow(int64_t outputPointIdx, int64_t bufIdx);
    __aicore__ inline void ReduceSumWindow(const SplitWIndex& index, int64_t nOffset);
    __aicore__ inline void ComputeIndexes(int64_t outputPointIdx, int64_t len);

    TPipe& pipe_;
    TQue<QuePosition::VECIN, 1> inputQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<TPosition::VECCALC> sumBuf_;
    TBuf<TPosition::VECCALC> castBuf_;

    GlobalTensor<T> inputGlobal_;
    GlobalTensor<T> outputGlobal_;

    int64_t cLength_;
    int64_t cLengthAligned_;
    int64_t outputPointNum_;
    int64_t outputPointOffset_;
    int64_t inputPointTileNum_;

    SplitWPoolShape inputShape_;
    SplitWPoolShape outputShape_;

    uint32_t numPerBlock_;

    const AdaptivePool3DTiling::AdaptivePool3dSplitWTilingData tilingData_;

    static constexpr int64_t MAX_INDEX_BUF_LEN = 64;
    int64_t startDIdx_[MAX_INDEX_BUF_LEN];
    int64_t endDIdx_[MAX_INDEX_BUF_LEN];
    int64_t startHIdx_[MAX_INDEX_BUF_LEN];
    int64_t endHIdx_[MAX_INDEX_BUF_LEN];
    int64_t startWIdx_[MAX_INDEX_BUF_LEN];
    int64_t endWIdx_[MAX_INDEX_BUF_LEN];
    int64_t indexBufLen_;
};

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::InitTiling()
{
    inputShape_ = SplitWPoolShape(tilingData_.inD, tilingData_.inH, tilingData_.inW);
    outputShape_ = SplitWPoolShape(tilingData_.outD, tilingData_.outH, tilingData_.outW);

    numPerBlock_ = platform::GetUbBlockSize() / sizeof(T);
    cLength_ = tilingData_.dimC;
    cLengthAligned_ = ops::CeilAlign(cLength_, static_cast<int64_t>(numPerBlock_));
    inputPointTileNum_ = tilingData_.inputTileNum;

    outputPointNum_ = GetBlockIdx() < tilingData_.formerNum ?
        tilingData_.formerLength :
        tilingData_.tailLength;
    outputPointOffset_ = GetBlockIdx() < tilingData_.formerNum ?
        GetBlockIdx() * tilingData_.formerLength :
        tilingData_.formerNum * tilingData_.formerLength +
            tilingData_.tailLength * (GetBlockIdx() - tilingData_.formerNum);

    indexBufLen_ = MAX_INDEX_BUF_LEN;
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::ComputeIndexes(int64_t outputPointIdx, int64_t len)
{
    SplitWIndex index;
    for (int64_t i = outputPointIdx, j = 0; i < outputPointIdx + len; ++i, ++j) {
        SplitWOutputOffsetToInputIndex(i, outputShape_, inputShape_, index);
        startDIdx_[j] = index.dstart;
        endDIdx_[j] = index.dend;
        startHIdx_[j] = index.hstart;
        endHIdx_[j] = index.hend;
        startWIdx_[j] = index.wstart;
        endWIdx_[j] = index.wend;
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::CopyIn(
    int64_t offset, uint16_t blockCount, uint32_t blockLen)
{
    LocalTensor<T> inputLocal = inputQueue_.template AllocTensor<T>();
    DataCopyExtParams copyParams{blockCount, static_cast<uint32_t>(blockLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(cLengthAligned_ - cLength_), 0};
    DataCopyPad(inputLocal, inputGlobal_[offset], copyParams, padParams);
    inputQueue_.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::CopyOut(int64_t outputPointIdx, int64_t len)
{
    LocalTensor<T> outputLocal = outputQueue_.template DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGlobal_[outputPointIdx * len], outputLocal, copyParams);
    outputQueue_.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::ReduceSumWindow(
    const SplitWIndex& index, int64_t nOffset)
{
    int64_t dstart = index.dstart;
    int64_t dend = index.dend;
    int64_t hstart = index.hstart;
    int64_t hend = index.hend;
    int64_t wstart = index.wstart;
    int64_t wend = index.wend;

    int64_t kW = wend - wstart;
    int64_t wLoop = (kW + inputPointTileNum_ - 1) / inputPointTileNum_;
    uint32_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);
    uint16_t cLoops = ops::CeilDiv(static_cast<uint32_t>(cLengthAligned_), vfLenFp32);

    LocalTensor<float> sumBufLocal = sumBuf_.Get<float>();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumBufLocal.GetPhyAddr();

    for (int64_t id = dstart; id < dend; ++id) {
        int64_t dOffset = id * inputShape_.dstride * cLength_;
        for (int64_t ih = hstart; ih < hend; ++ih) {
            int64_t hOffset = ih * inputShape_.hstride * cLength_;
            int64_t iw = wstart;
            for (int64_t wl = 0; wl < wLoop; ++wl) {
                int64_t tileNum = wl < wLoop - 1 ? inputPointTileNum_ : kW - (wLoop - 1) * inputPointTileNum_;

                CopyIn(
                    nOffset + dOffset + hOffset + iw * cLength_,
                    static_cast<uint16_t>(tileNum),
                    static_cast<uint32_t>(cLength_));
                LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
                __ubuf__ T* inputAddr = (__ubuf__ T*)inputLocal.GetPhyAddr();

                for (int64_t tw = 0; tw < tileNum; ++tw) {
                    __ubuf__ T* tileSrc = inputAddr + tw * cLengthAligned_;

                    __VEC_SCOPE__
                    {
                        for (uint16_t c = 0; c < cLoops; ++c) {
                            uint32_t remaining = cLengthAligned_ - c * vfLenFp32;
                            MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);

                            MicroAPI::RegTensor<float> sumReg;
                            MicroAPI::RegTensor<float> inputReg;

                            MicroAPI::DataCopy(sumReg, sumAddr + c * vfLenFp32);

                            if constexpr (IsSameType<T, float>::value) {
                                MicroAPI::DataCopy(inputReg, (__ubuf__ float*)(tileSrc + c * vfLenFp32));
                            } else {
                                MicroAPI::RegTensor<T> inputRegT;
                                MicroAPI::DataCopy(inputRegT, tileSrc + c * vfLenFp32);
                                MicroAPI::Cast<float, T, splitWCastFp16ToFp32>(inputReg, inputRegT, calMask);
                            }

                            MicroAPI::Add(sumReg, sumReg, inputReg, calMask);
                            MicroAPI::DataCopy(sumAddr + c * vfLenFp32, sumReg, calMask);
                        }
                    }
                }

                iw += tileNum;
                inputQueue_.FreeTensor(inputLocal);
            }
        }
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::ReduceMeanWindow(
    int64_t outputPointIdx, int64_t bufIdx)
{
    SplitWIndex index;
    index.dstart = startDIdx_[bufIdx];
    index.dend = endDIdx_[bufIdx];
    index.hstart = startHIdx_[bufIdx];
    index.hend = endHIdx_[bufIdx];
    index.wstart = startWIdx_[bufIdx];
    index.wend = endWIdx_[bufIdx];

    int64_t nOffset = outputPointIdx / outputShape_.nstride * inputShape_.nstride * cLength_;
    uint32_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);
    uint16_t cLoops = ops::CeilDiv(static_cast<uint32_t>(cLengthAligned_), vfLenFp32);

    // Zero the sum buffer
    LocalTensor<float> sumBufLocal = sumBuf_.Get<float>();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumBufLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> zeroReg;
        MicroAPI::Duplicate(zeroReg, 0.0f);
        for (uint16_t i = 0; i < cLoops; ++i) {
            uint32_t remaining = cLengthAligned_ - i * vfLenFp32;
            MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);
            MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<float>(i, vfLenFp32);
            MicroAPI::DataCopy(sumAddr, zeroReg, offsetReg, calMask);
        }
    }

    ReduceSumWindow(index, nOffset);

    // Multiply by factor
    float factor = 1.0f / (static_cast<float>(index.dend - index.dstart) *
                           (index.hend - index.hstart) * (index.wend - index.wstart));

    __VEC_SCOPE__
    {
        for (uint16_t c = 0; c < cLoops; ++c) {
            uint32_t remaining = cLengthAligned_ - c * vfLenFp32;
            MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);
            MicroAPI::RegTensor<float> valReg;
            MicroAPI::RegTensor<float> factorReg;

            MicroAPI::DataCopy(valReg, sumAddr + c * vfLenFp32);
            MicroAPI::Duplicate(factorReg, factor);
            MicroAPI::Mul(valReg, valReg, factorReg, calMask);
            MicroAPI::DataCopy(sumAddr + c * vfLenFp32, valReg, calMask);
        }
    }

    // Cast back to output dtype and copy out
    LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
    __ubuf__ T* outAddr = (__ubuf__ T*)outputLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        for (uint16_t c = 0; c < cLoops; ++c) {
            uint32_t remaining = cLengthAligned_ - c * vfLenFp32;
            MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);
            MicroAPI::RegTensor<float> valReg;
            MicroAPI::DataCopy(valReg, sumAddr + c * vfLenFp32);

            if constexpr (IsSameType<T, float>::value) {
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T>(c, vfLenFp32);
                MicroAPI::DataCopy((__ubuf__ float*)outAddr, valReg, offsetReg, calMask);
            } else {
                MicroAPI::RegTensor<T> outReg;
                MicroAPI::Cast<T, float, splitWCastFp32ToFp16>(outReg, valReg, calMask);
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T>(c, vfLenFp32);
                MicroAPI::DataCopy(outAddr, outReg, offsetReg, calMask);
            }
        }
    }

    outputQueue_.EnQue(outputLocal);
    CopyOut(outputPointIdx, cLength_);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::Init(GM_ADDR x, GM_ADDR y)
{
    InitTiling();

    inputGlobal_.SetGlobalBuffer((__gm__ T*)x);
    outputGlobal_.SetGlobalBuffer((__gm__ T*)y);

    pipe_.InitBuffer(inputQueue_, 1, inputPointTileNum_ * cLengthAligned_ * sizeof(T));
    pipe_.InitBuffer(outputQueue_, 1, cLengthAligned_ * sizeof(T));

    if constexpr (!IsSameType<T, float>::value) {
        pipe_.InitBuffer(castBuf_, cLengthAligned_ * sizeof(float));
    }
    pipe_.InitBuffer(sumBuf_, cLengthAligned_ * sizeof(float));
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitW<T>::Process()
{
    if (outputPointNum_ <= 0) {
        return;
    }

    for (int64_t outputPointIdx = outputPointOffset_, count = 0;
         outputPointIdx < outputPointOffset_ + outputPointNum_;
         ++outputPointIdx, ++count) {
        int64_t bufIdx = count % indexBufLen_;

        if (bufIdx == 0) {
            int64_t remaining = outputPointNum_ - count;
            int64_t len = remaining < indexBufLen_ ? remaining : indexBufLen_;
            ComputeIndexes(outputPointIdx, len);
        }

        ReduceMeanWindow(outputPointIdx, bufIdx);
    }
}

} // namespace AdaptivePool3dSplitW

#endif // ADAPTIVE_AVG_POOL3D_SPLIT_W_REGBASE_H_
