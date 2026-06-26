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
 * \file adaptive_avg_pool3d_split_c.h
 * \brief Regbase implementation of adaptive_avg_pool3d split_c template (NDHWC format)
 */

#ifndef ADAPTIVE_AVG_POOL3D_SPLIT_C_REGBASE_H_
#define ADAPTIVE_AVG_POOL3D_SPLIT_C_REGBASE_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_pool3d_tiling_struct.h"

namespace AdaptivePool3dSplitC {
using namespace AscendC;
using namespace ops;

struct SplitCPoolShape {
    int64_t d;
    int64_t h;
    int64_t w;
    int64_t nstride;
    int64_t dstride;
    int64_t hstride;

    __aicore__ inline SplitCPoolShape() {}
    __aicore__ inline SplitCPoolShape(int64_t d, int64_t h, int64_t w)
        : d(d), h(h), w(w), nstride(d * h * w), dstride(h * w), hstride(w) {}
};

struct SplitCIndex {
    int64_t dstart;
    int64_t dend;
    int64_t hstart;
    int64_t hend;
    int64_t wstart;
    int64_t wend;

    __aicore__ inline SplitCIndex() {}
};

__aicore__ inline int64_t SplitCStartIndex(int64_t idx, int64_t osize, int64_t isize)
{
    return (idx / osize) * isize + ((idx % osize) * isize) / osize;
}

__aicore__ inline int64_t SplitCEndIndex(int64_t idx, int64_t osize, int64_t isize)
{
    return 1 + ((idx + 1) * isize - 1) / osize;
}

__aicore__ inline void SplitCOutputOffsetToInputIndex(
    int64_t offset, const SplitCPoolShape& outputShape, const SplitCPoolShape& inputShape, SplitCIndex& index)
{
    int64_t od = offset % outputShape.nstride / outputShape.dstride;
    int64_t oh = offset % outputShape.dstride / outputShape.hstride;
    int64_t ow = offset % outputShape.hstride;

    index.dstart = SplitCStartIndex(od, outputShape.d, inputShape.d);
    index.dend = SplitCEndIndex(od, outputShape.d, inputShape.d);
    index.hstart = SplitCStartIndex(oh, outputShape.h, inputShape.h);
    index.hend = SplitCEndIndex(oh, outputShape.h, inputShape.h);
    index.wstart = SplitCStartIndex(ow, outputShape.w, inputShape.w);
    index.wend = SplitCEndIndex(ow, outputShape.w, inputShape.w);
}

constexpr MicroAPI::CastTrait splitCCastFp32ToFp16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

constexpr MicroAPI::CastTrait splitCCastFp16ToFp32 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

template <typename T>
class AdaptiveAvgPool3dSplitC {
public:
    __aicore__ inline AdaptiveAvgPool3dSplitC(
        const AdaptivePool3DTiling::AdaptivePool3dSplitCTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe) {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitTiling();
    __aicore__ inline void CopyIn(int64_t offset, int64_t len);
    __aicore__ inline void CopyOut(int64_t offset, int64_t len);
    __aicore__ inline void ReduceMean(int64_t outputPointIdx, int64_t bufIdx);
    __aicore__ inline void ReduceSum(
        const SplitCIndex& index, int64_t cOffset, int64_t len, int64_t nOffset);
    __aicore__ inline void ComputeIndexes(int64_t outputPointIdx, int64_t len);

    TPipe& pipe_;
    TQue<QuePosition::VECIN, 1> inputQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<TPosition::VECCALC> sumBuf_;
    TBuf<TPosition::VECCALC> castBuf_;

    GlobalTensor<T> inputGlobal_;
    GlobalTensor<T> outputGlobal_;

    int64_t cLength_;
    int64_t cTileLength_;
    int64_t outputPointNum_;
    int64_t outputPointOffset_;

    SplitCPoolShape inputShape_;
    SplitCPoolShape outputShape_;

    uint32_t numPerBlock_;

    const AdaptivePool3DTiling::AdaptivePool3dSplitCTilingData tilingData_;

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
__aicore__ inline void AdaptiveAvgPool3dSplitC<T>::InitTiling()
{
    inputShape_ = SplitCPoolShape(tilingData_.inD, tilingData_.inH, tilingData_.inW);
    outputShape_ = SplitCPoolShape(tilingData_.outD, tilingData_.outH, tilingData_.outW);

    numPerBlock_ = platform::GetUbBlockSize() / sizeof(T);
    cLength_ = tilingData_.dimC;
    cTileLength_ = tilingData_.cTileLength;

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
__aicore__ inline void AdaptiveAvgPool3dSplitC<T>::ComputeIndexes(int64_t outputPointIdx, int64_t len)
{
    SplitCIndex index;
    for (int64_t i = outputPointIdx, j = 0; i < outputPointIdx + len; ++i, ++j) {
        SplitCOutputOffsetToInputIndex(i, outputShape_, inputShape_, index);
        startDIdx_[j] = index.dstart;
        endDIdx_[j] = index.dend;
        startHIdx_[j] = index.hstart;
        endHIdx_[j] = index.hend;
        startWIdx_[j] = index.wstart;
        endWIdx_[j] = index.wend;
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitC<T>::CopyIn(int64_t offset, int64_t len)
{
    LocalTensor<T> inputLocal = inputQueue_.template AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(inputLocal, inputGlobal_[offset], copyParams, padParams);
    inputQueue_.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitC<T>::CopyOut(int64_t offset, int64_t len)
{
    LocalTensor<T> outputLocal = outputQueue_.template DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGlobal_[offset], outputLocal, copyParams);
    outputQueue_.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitC<T>::ReduceSum(
    const SplitCIndex& index, int64_t cOffset, int64_t len, int64_t nOffset)
{
    int64_t dstart = index.dstart;
    int64_t dend = index.dend;
    int64_t hstart = index.hstart;
    int64_t hend = index.hend;
    int64_t wstart = index.wstart;
    int64_t wend = index.wend;

    LocalTensor<float> sumBufLocal = sumBuf_.Get<float>();
    __ubuf__ float* sumAddr = (__ubuf__ float*)sumBufLocal.GetPhyAddr();
    uint32_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);
    uint16_t cLoops = ops::CeilDiv(static_cast<uint32_t>(len), vfLenFp32);

    for (int64_t id = dstart; id < dend; ++id) {
        int64_t dOffset = id * inputShape_.dstride;
        for (int64_t ih = hstart; ih < hend; ++ih) {
            int64_t hOffset = ih * inputShape_.hstride;
            for (int64_t iw = wstart; iw < wend; ++iw) {
                int64_t gmOffset = cOffset + (nOffset + dOffset + hOffset + iw) * cLength_;
                CopyIn(gmOffset, len);

                LocalTensor<T> inputLocal = inputQueue_.template DeQue<T>();
                __ubuf__ T* inputAddr = (__ubuf__ T*)inputLocal.GetPhyAddr();

                __VEC_SCOPE__
                {
                    for (uint16_t c = 0; c < cLoops; ++c) {
                        uint32_t remaining = len - c * vfLenFp32;
                        MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);

                        MicroAPI::RegTensor<float> sumReg;
                        MicroAPI::RegTensor<float> inputReg;

                        MicroAPI::DataCopy(sumReg, sumAddr + c * vfLenFp32);

                        if constexpr (IsSameType<T, float>::value) {
                            MicroAPI::DataCopy(inputReg, (__ubuf__ float*)(inputAddr + c * vfLenFp32));
                        } else {
                            MicroAPI::RegTensor<T> inputRegT;
                            MicroAPI::DataCopy(inputRegT, inputAddr + c * vfLenFp32);
                            MicroAPI::Cast<float, T, splitCCastFp16ToFp32>(inputReg, inputRegT, calMask);
                        }

                        MicroAPI::Add(sumReg, sumReg, inputReg, calMask);
                        MicroAPI::DataCopy(sumAddr + c * vfLenFp32, sumReg, calMask);
                    }
                }

                inputQueue_.FreeTensor(inputLocal);
            }
        }
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitC<T>::ReduceMean(int64_t outputPointIdx, int64_t bufIdx)
{
    SplitCIndex index;
    index.dstart = startDIdx_[bufIdx];
    index.dend = endDIdx_[bufIdx];
    index.hstart = startHIdx_[bufIdx];
    index.hend = endHIdx_[bufIdx];
    index.wstart = startWIdx_[bufIdx];
    index.wend = endWIdx_[bufIdx];

    float factor = 1.0f / (static_cast<float>(index.dend - index.dstart) *
                           (index.hend - index.hstart) * (index.wend - index.wstart));

    int64_t cLoop = (cLength_ + cTileLength_ - 1) / cTileLength_;
    int64_t cOffset = 0;
    int64_t nOffset = outputPointIdx / outputShape_.nstride * inputShape_.nstride;
    uint32_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);

    for (int64_t i = 0; i < cLoop; ++i) {
        int64_t count = i < cLoop - 1 ? cTileLength_ : cLength_ - (cLoop - 1) * cTileLength_;

        // Zero the sum buffer
        LocalTensor<float> sumBufLocal = sumBuf_.Get<float>();
        __ubuf__ float* sumAddr = (__ubuf__ float*)sumBufLocal.GetPhyAddr();
        uint16_t zeroLoops = ops::CeilDiv(static_cast<uint32_t>(count), vfLenFp32);

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> zeroReg;
            MicroAPI::Duplicate(zeroReg, 0.0f);
            for (uint16_t z = 0; z < zeroLoops; ++z) {
                uint32_t remaining = count - z * vfLenFp32;
                MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<float>(z, vfLenFp32);
                MicroAPI::DataCopy(sumAddr, zeroReg, offsetReg, calMask);
            }
        }

        ReduceSum(index, cOffset, count, nOffset);

        // Multiply by factor
        uint16_t mulLoops = ops::CeilDiv(static_cast<uint32_t>(count), vfLenFp32);
        __VEC_SCOPE__
        {
            for (uint16_t c = 0; c < mulLoops; ++c) {
                uint32_t remaining = count - c * vfLenFp32;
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
            for (uint16_t c = 0; c < mulLoops; ++c) {
                uint32_t remaining = count - c * vfLenFp32;
                MicroAPI::MaskReg calMask = MicroAPI::UpdateMask<float>(remaining);
                MicroAPI::RegTensor<float> valReg;
                MicroAPI::DataCopy(valReg, sumAddr + c * vfLenFp32);

                if constexpr (IsSameType<T, float>::value) {
                    MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T>(c, vfLenFp32);
                    MicroAPI::DataCopy((__ubuf__ float*)outAddr, valReg, offsetReg, calMask);
                } else {
                    MicroAPI::RegTensor<T> outReg;
                    MicroAPI::Cast<T, float, splitCCastFp32ToFp16>(outReg, valReg, calMask);
                    MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T>(c, vfLenFp32);
                    MicroAPI::DataCopy(outAddr, outReg, offsetReg, calMask);
                }
            }
        }

        outputQueue_.EnQue(outputLocal);
        CopyOut(outputPointIdx * cLength_ + cOffset, count);

        cOffset += count;
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitC<T>::Init(GM_ADDR x, GM_ADDR y)
{
    InitTiling();

    inputGlobal_.SetGlobalBuffer((__gm__ T*)x);
    outputGlobal_.SetGlobalBuffer((__gm__ T*)y);

    pipe_.InitBuffer(inputQueue_, 1, cTileLength_ * sizeof(T));
    pipe_.InitBuffer(outputQueue_, 1, cTileLength_ * sizeof(T));

    if constexpr (!IsSameType<T, float>::value) {
        pipe_.InitBuffer(castBuf_, cTileLength_ * sizeof(float));
    }
    pipe_.InitBuffer(sumBuf_, cTileLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dSplitC<T>::Process()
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

        ReduceMean(outputPointIdx, bufIdx);
    }
}

} // namespace AdaptivePool3dSplitC

#endif // ADAPTIVE_AVG_POOL3D_SPLIT_C_REGBASE_H_
