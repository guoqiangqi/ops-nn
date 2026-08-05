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
 * \file adaptive_avg_pool3d_grad_ncplane.h
 * \brief NcPlane kernel: NCDHW output-centric per-(n,c) plane processing
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCPLANE_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCPLANE_H_

#include "kernel_operator.h"

namespace AdaptiveAvgPool3dGradOp {
using namespace AscendC;

__aicore__ inline uint64_t NcPlaneStartIndex(uint64_t a, uint64_t b, uint64_t c)
{
    return (a / b) * c + ((a % b) * c) / b;
}

__aicore__ inline uint64_t NcPlaneEndIndex(uint64_t a, uint64_t b, uint64_t c)
{
    return 1 + ((a + 1) * c - 1) / b;
}

static constexpr int64_t NCPLANE_BLOCK_BYTES = 32;

template <typename T>
class AdaptiveAvgPool3dGradNcPlane {
public:
    __aicore__ inline AdaptiveAvgPool3dGradNcPlane(
        TPipe* pipe, const AdaptiveAvgPool3dGradNcPlaneTilingDataV35* tilingData)
        : pipe_(pipe), tilingData_(tilingData) {};
    __aicore__ inline void Init(GM_ADDR y_grad, GM_ADDR x_grad);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessOnePlane(int64_t ncIdx);

private:
    TPipe* pipe_;
    const AdaptiveAvgPool3dGradNcPlaneTilingDataV35* tilingData_;

    GlobalTensor<T> gradGm_;
    GlobalTensor<T> xGradGm_;

    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> gradBuf_;
    TBuf<TPosition::VECCALC> outFloatBuf_;
    TBuf<TPosition::VECCALC> gradFloatBuf_;

    int64_t blockIdx_;
    int64_t dIn_, hIn_, wIn_;
    int64_t dOut_, hOut_, wOut_;
    int64_t inPlaneSize_, outPlaneSize_;
    int64_t inPlaneAligned_, outPlaneAligned_;
    int64_t ncThisCore_, ncStart_;
    bool isFloat32_;

    event_t eventIdMte2ToV_, eventIdVToMte3_;
};

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dGradNcPlane<T>::Init(GM_ADDR y_grad, GM_ADDR x_grad)
{
    blockIdx_ = GetBlockIdx();

    dIn_ = tilingData_->dIn;
    hIn_ = tilingData_->hIn;
    wIn_ = tilingData_->wIn;
    dOut_ = tilingData_->dOut;
    hOut_ = tilingData_->hOut;
    wOut_ = tilingData_->wOut;
    inPlaneSize_ = tilingData_->inPlaneSize;
    outPlaneSize_ = tilingData_->outPlaneSize;
    isFloat32_ = (sizeof(T) == sizeof(float));

    int64_t alignElems = NCPLANE_BLOCK_BYTES / static_cast<int64_t>(sizeof(T));
    inPlaneAligned_ = ((inPlaneSize_ + alignElems - 1) / alignElems) * alignElems;
    outPlaneAligned_ = ((outPlaneSize_ + alignElems - 1) / alignElems) * alignElems;

    int64_t totalNC = tilingData_->nDim * tilingData_->cDim;
    ncStart_ = blockIdx_ * tilingData_->ncPerCore;
    if (blockIdx_ < tilingData_->usedCoreNum - 1) {
        ncThisCore_ = tilingData_->ncPerCore;
    } else if (blockIdx_ == tilingData_->usedCoreNum - 1) {
        ncThisCore_ = tilingData_->ncLastCore;
    } else {
        ncThisCore_ = 0;
    }

    gradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y_grad), totalNC * outPlaneSize_);
    xGradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x_grad), totalNC * inPlaneSize_);

    pipe_->InitBuffer(outBuf_, inPlaneAligned_ * static_cast<int64_t>(sizeof(T)));
    pipe_->InitBuffer(gradBuf_, outPlaneAligned_ * static_cast<int64_t>(sizeof(T)));
    if (!isFloat32_) {
        pipe_->InitBuffer(outFloatBuf_, inPlaneAligned_ * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(gradFloatBuf_, outPlaneAligned_ * static_cast<int64_t>(sizeof(float)));
    }

    eventIdMte2ToV_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
    eventIdVToMte3_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dGradNcPlane<T>::Process()
{
    if (ncThisCore_ <= 0) {
        return;
    }
    for (int64_t i = 0; i < ncThisCore_; i++) {
        ProcessOnePlane(ncStart_ + i);
    }
    pipe_->ReleaseEventID<HardEvent::MTE2_V>(eventIdMte2ToV_);
    pipe_->ReleaseEventID<HardEvent::V_MTE3>(eventIdVToMte3_);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dGradNcPlane<T>::ProcessOnePlane(int64_t ncIdx)
{
    LocalTensor<T> outLocal = outBuf_.Get<T>();
    LocalTensor<T> gradLocal = gradBuf_.Get<T>();

    Duplicate(outLocal, static_cast<T>(0), inPlaneAligned_);
    PipeBarrier<PIPE_V>();

    int64_t gradGmOffset = ncIdx * outPlaneSize_;
    DataCopyExtParams gradCopyParams;
    gradCopyParams.blockCount = 1;
    gradCopyParams.blockLen = static_cast<uint32_t>(outPlaneSize_ * static_cast<int64_t>(sizeof(T)));
    gradCopyParams.srcStride = 0;
    gradCopyParams.dstStride = 0;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], gradCopyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV_);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV_);

    if (isFloat32_) {
        for (int64_t od = 0; od < dOut_; od++) {
            int64_t id0 = NcPlaneStartIndex(od, dOut_, dIn_);
            int64_t id1 = NcPlaneEndIndex(od, dOut_, dIn_);
            int64_t kD = id1 - id0;
            for (int64_t oh = 0; oh < hOut_; oh++) {
                int64_t ih0 = NcPlaneStartIndex(oh, hOut_, hIn_);
                int64_t ih1 = NcPlaneEndIndex(oh, hOut_, hIn_);
                int64_t kH = ih1 - ih0;
                for (int64_t ow = 0; ow < wOut_; ow++) {
                    int64_t iw0 = NcPlaneStartIndex(ow, wOut_, wIn_);
                    int64_t iw1 = NcPlaneEndIndex(ow, wOut_, wIn_);
                    int64_t kW = iw1 - iw0;

                    int64_t gradIdx = od * hOut_ * wOut_ + oh * wOut_ + ow;
                    float scale = 1.0f / static_cast<float>(kD * kH * kW);

                    for (int64_t id = id0; id < id1; id++) {
                        for (int64_t ih = ih0; ih < ih1; ih++) {
                            for (int64_t iw = iw0; iw < iw1; iw++) {
                                int64_t outIdx = id * hIn_ * wIn_ + ih * wIn_ + iw;
                                outLocal.SetValue(outIdx,
                                    outLocal.GetValue(outIdx) +
                                    gradLocal.GetValue(gradIdx) * static_cast<T>(scale));
                            }
                        }
                    }
                }
            }
        }
    } else {
        LocalTensor<float> outFloatLocal = outFloatBuf_.Get<float>();
        LocalTensor<float> gradFloatLocal = gradFloatBuf_.Get<float>();

        Cast(gradFloatLocal, gradLocal, RoundMode::CAST_NONE, outPlaneAligned_);
        Duplicate(outFloatLocal, 0.0f, inPlaneAligned_);
        PipeBarrier<PIPE_V>();

        for (int64_t od = 0; od < dOut_; od++) {
            int64_t id0 = NcPlaneStartIndex(od, dOut_, dIn_);
            int64_t id1 = NcPlaneEndIndex(od, dOut_, dIn_);
            int64_t kD = id1 - id0;
            for (int64_t oh = 0; oh < hOut_; oh++) {
                int64_t ih0 = NcPlaneStartIndex(oh, hOut_, hIn_);
                int64_t ih1 = NcPlaneEndIndex(oh, hOut_, hIn_);
                int64_t kH = ih1 - ih0;
                for (int64_t ow = 0; ow < wOut_; ow++) {
                    int64_t iw0 = NcPlaneStartIndex(ow, wOut_, wIn_);
                    int64_t iw1 = NcPlaneEndIndex(ow, wOut_, wIn_);
                    int64_t kW = iw1 - iw0;

                    int64_t gradIdx = od * hOut_ * wOut_ + oh * wOut_ + ow;
                    float scale = 1.0f / static_cast<float>(kD * kH * kW);

                    for (int64_t id = id0; id < id1; id++) {
                        for (int64_t ih = ih0; ih < ih1; ih++) {
                            for (int64_t iw = iw0; iw < iw1; iw++) {
                                int64_t outIdx = id * hIn_ * wIn_ + ih * wIn_ + iw;
                                outFloatLocal.SetValue(outIdx,
                                    outFloatLocal.GetValue(outIdx) +
                                    gradFloatLocal.GetValue(gradIdx) * scale);
                            }
                        }
                    }
                }
            }
        }
        Cast(outLocal, outFloatLocal, RoundMode::CAST_RINT, inPlaneAligned_);
    }

    PipeBarrier<PIPE_V>();

    int64_t xGradGmOffset = ncIdx * inPlaneSize_;
    DataCopyExtParams outCopyParams;
    outCopyParams.blockCount = 1;
    outCopyParams.blockLen = static_cast<uint32_t>(inPlaneSize_ * static_cast<int64_t>(sizeof(T)));
    outCopyParams.srcStride = 0;
    outCopyParams.dstStride = 0;
    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3_);
    DataCopyPad(xGradGm_[xGradGmOffset], outLocal, outCopyParams);
    PipeBarrier<PIPE_MTE3>();
}

} // namespace AdaptiveAvgPool3dGradOp

#endif // ADAPTIVE_AVG_POOL3D_GRAD_NCPLANE_H_
