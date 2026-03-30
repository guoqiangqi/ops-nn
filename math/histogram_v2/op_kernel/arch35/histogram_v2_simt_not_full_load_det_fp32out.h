/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file histogram_v2_simt_not_full_load_det_fp32out.h
 * \brief Deterministic UB not-full-load kernel with float32 output.
 *        Uses int32 accumulation in UB for deterministic results, then casts to float32 per chunk.
 */
#ifndef HISTOGRAM_V2_SIMT_NOT_FULL_LOAD_DET_FP32OUT_H
#define HISTOGRAM_V2_SIMT_NOT_FULL_LOAD_DET_FP32OUT_H

namespace HistogramV2SIMT {
using namespace AscendC;

#ifndef HISTOGRAM_V2_SIM_PARAMS
#define HISTOGRAM_V2_SIM_PARAMS
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
#else
constexpr uint32_t THREAD_NUM = 512;
#endif
#endif

template <typename X_TYPE, typename COMPUTE_TYPE>
class HistogramV2SimtNotFullLoadDetFp32Out {
public:
    __aicore__ inline HistogramV2SimtNotFullLoadDetFp32Out(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR min, GM_ADDR max, GM_ADDR y, const HistogramV2SimtTilingData* __restrict tilingData,
        TPipe* tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessMinMaxValue();
    __aicore__ inline void SimtCompute(__gm__ X_TYPE* xGmAddr, const int64_t xIndexBase, const int64_t coreDataLength);
    __aicore__ inline void AtomicAddToGm(LocalTensor<float>& yLocalFloat, int64_t ubLoop, int64_t yLocalNum);

    GlobalTensor<X_TYPE> xGm_;
    GlobalTensor<X_TYPE> minGm_;
    GlobalTensor<X_TYPE> maxGm_;
    GlobalTensor<float> yGm_;

    TPipe* pipe_;
    TBuf<TPosition::VECCALC> yIntBuf_;
    TBuf<TPosition::VECCALC> yFloatBuf_;

    COMPUTE_TYPE minValue_;
    COMPUTE_TYPE maxValue_;

    int32_t blockIdx_ = 0;
    int64_t bins_ = 0;
    int64_t ubNumCanUse_ = 0;
    int64_t ubLoopNum_ = 0;
    int64_t formerLength_ = 0;
    int64_t tailLength_ = 0;

    int64_t needXCoreNum_ = 0;
    int64_t clearYFactor_ = 0;
    int64_t clearYCoreNum_ = 0;
    int64_t clearYTail_ = 0;
};

template <typename X_TYPE, typename COMPUTE_TYPE>
__aicore__ inline void HistogramV2SimtNotFullLoadDetFp32Out<X_TYPE, COMPUTE_TYPE>::Init(
    GM_ADDR x, GM_ADDR min, GM_ADDR max, GM_ADDR y, const HistogramV2SimtTilingData* __restrict tilingData,
    TPipe* tPipe)
{
    this->pipe_ = tPipe;
    this->blockIdx_ = static_cast<int32_t>(GetBlockIdx());
    this->bins_ = tilingData->bins;
    this->ubNumCanUse_ = tilingData->ubNumCanUse;
    this->ubLoopNum_ = tilingData->ubLoopNum;
    this->formerLength_ = tilingData->formerLength;
    this->tailLength_ = tilingData->tailLength;
    this->needXCoreNum_ = tilingData->needXCoreNum;
    this->clearYFactor_ = tilingData->clearYFactor;
    this->clearYCoreNum_ = tilingData->clearYCoreNum;
    this->clearYTail_ = tilingData->clearYTail;

    this->xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ X_TYPE*>(x));
    this->minGm_.SetGlobalBuffer(reinterpret_cast<__gm__ X_TYPE*>(min));
    this->maxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ X_TYPE*>(max));
    this->yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));

    this->pipe_->InitBuffer(this->yIntBuf_, this->ubNumCanUse_ * sizeof(int32_t));
    this->pipe_->InitBuffer(this->yFloatBuf_, this->ubNumCanUse_ * sizeof(float));
}

template <typename X_TYPE, typename COMPUTE_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtCleanDet(
    __gm__ float* yGmAddr, const int32_t blockIdx, const int64_t clearYCoreNum, const int64_t clearYIndexBase,
    const int64_t clearYDataLength)
{
    if (blockIdx >= clearYCoreNum) {
        return;
    }

    for (int32_t index = static_cast<int32_t>(Simt::GetThreadIdx()); index < clearYDataLength;
         index += static_cast<int32_t>(Simt::GetThreadNum())) {
        int64_t yIndex = clearYIndexBase + index;
        yGmAddr[yIndex] = static_cast<float>(0);
    }
}

template <typename X_TYPE, typename COMPUTE_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void UbSimtComputeNotFullDet(
    __gm__ X_TYPE* xGmAddr, __ubuf__ int32_t* yLocalIntAddr, const int32_t blockIdx, const int64_t needXCoreNum,
    const int64_t xIndexBase, const int64_t coreDataLength, const COMPUTE_TYPE minValue,
    const COMPUTE_TYPE maxValue, const int64_t bins, const int64_t ubLoop, const int64_t ubNumCanUse)
{
    if (blockIdx >= needXCoreNum) {
        return;
    }

    for (int32_t index = static_cast<int32_t>(Simt::GetThreadIdx()); index < coreDataLength;
         index += static_cast<int32_t>(Simt::GetThreadNum())) {
        int64_t xIndex = xIndexBase + index;
        COMPUTE_TYPE value = static_cast<COMPUTE_TYPE>(xGmAddr[xIndex]);
        if (value >= minValue && value <= maxValue) {
            int64_t indexBin = static_cast<int64_t>((value - minValue) * bins / (maxValue - minValue));
            if (indexBin == bins) {
                indexBin -= 1;
            }
            if (ubLoop * ubNumCanUse <= indexBin && indexBin < (ubLoop + 1) * ubNumCanUse) {
                int64_t indexBinNormal = indexBin - ubLoop * ubNumCanUse;
                Simt::AtomicAdd(yLocalIntAddr + indexBinNormal, static_cast<int32_t>(1));
            }
        }
    }
}

template <typename X_TYPE, typename COMPUTE_TYPE>
__aicore__ inline void HistogramV2SimtNotFullLoadDetFp32Out<X_TYPE, COMPUTE_TYPE>::Process()
{
    if (blockIdx_ < GetBlockNum()) {
        ProcessMinMaxValue();

        int64_t clearYIndexBase = blockIdx_ * clearYFactor_;
        int64_t clearYDataLength = (blockIdx_ == clearYCoreNum_ - 1) ? clearYTail_ : clearYFactor_;
        __gm__ float* yGmAddr = (__gm__ float*)yGm_.GetPhyAddr();
        __gm__ X_TYPE* xGmAddr = (__gm__ X_TYPE*)xGm_.GetPhyAddr();

        Simt::VF_CALL<SimtCleanDet<X_TYPE, COMPUTE_TYPE>>(
            Simt::Dim3{THREAD_NUM, 1, 1}, yGmAddr, blockIdx_, clearYCoreNum_, clearYIndexBase, clearYDataLength);
#ifndef __CCE_UT_TEST__
        SyncAll();
#endif
        int64_t xIndexBase = blockIdx_ * formerLength_;
        int64_t coreDataLength = (blockIdx_ == needXCoreNum_ - 1) ? tailLength_ : formerLength_;
        SimtCompute(xGmAddr, xIndexBase, coreDataLength);
    }
}

template <typename X_TYPE, typename COMPUTE_TYPE>
__aicore__ inline void HistogramV2SimtNotFullLoadDetFp32Out<X_TYPE, COMPUTE_TYPE>::ProcessMinMaxValue()
{
    minValue_ = static_cast<COMPUTE_TYPE>(minGm_.GetValue(0));
    maxValue_ = static_cast<COMPUTE_TYPE>(maxGm_.GetValue(0));

    if (minValue_ == maxValue_) {
        minValue_ = minValue_ - 1;
        maxValue_ = maxValue_ + 1;
    }
}

template <typename X_TYPE, typename COMPUTE_TYPE>
__aicore__ inline void HistogramV2SimtNotFullLoadDetFp32Out<X_TYPE, COMPUTE_TYPE>::SimtCompute(
    __gm__ X_TYPE* xGmAddr, const int64_t xIndexBase, const int64_t coreDataLength)
{
    for (int64_t ubLoop = 0; ubLoop < ubLoopNum_; ubLoop++) {
        int64_t yLocalNum = (ubLoop == ubLoopNum_ - 1) ? (bins_ - (ubLoopNum_ - 1) * ubNumCanUse_) : ubNumCanUse_;
        LocalTensor<int32_t> yLocalInt = yIntBuf_.Get<int32_t>();
        LocalTensor<float> yLocalFloat = yFloatBuf_.Get<float>();
        Duplicate(yLocalInt, static_cast<int32_t>(0), yLocalNum);
        __ubuf__ int32_t* yLocalIntAddr = (__ubuf__ int32_t*)yLocalInt.GetPhyAddr();

        Simt::VF_CALL<UbSimtComputeNotFullDet<X_TYPE, COMPUTE_TYPE>>(
            Simt::Dim3{THREAD_NUM, 1, 1}, xGmAddr, yLocalIntAddr, blockIdx_, needXCoreNum_, xIndexBase,
            coreDataLength, minValue_, maxValue_, bins_, ubLoop, ubNumCanUse_);

        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);

        Cast(yLocalFloat, yLocalInt, RoundMode::CAST_NONE, yLocalNum);
        AtomicAddToGm(yLocalFloat, ubLoop, yLocalNum);
    }
}

template <typename X_TYPE, typename COMPUTE_TYPE>
__aicore__ inline void HistogramV2SimtNotFullLoadDetFp32Out<X_TYPE, COMPUTE_TYPE>::AtomicAddToGm(
    LocalTensor<float>& yLocalFloat, int64_t ubLoop, int64_t yLocalNum)
{
    DataCopyExtParams dataCopyExtParamsAdd{
        static_cast<uint16_t>(1), static_cast<uint32_t>(yLocalNum * sizeof(float)), 0, 0, 0};
    SetAtomicAdd<float>();
    DataCopyPad(yGm_[ubLoop * ubNumCanUse_], yLocalFloat, dataCopyExtParamsAdd);
    SetAtomicNone();
}

} // namespace HistogramV2SIMT

#endif // HISTOGRAM_V2_SIMT_NOT_FULL_LOAD_DET_FP32OUT_H
