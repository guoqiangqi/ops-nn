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
 * \file histogram_v2_simt_full_load_det_fp32out.h
 * \brief Deterministic UB full-load kernel with float32 output.
 *        Uses int32 accumulation in UB for deterministic results, then casts to float32.
 */
#ifndef HISTOGRAM_V2_SIMT_FULL_LOAD_DET_FP32OUT_H
#define HISTOGRAM_V2_SIMT_FULL_LOAD_DET_FP32OUT_H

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
class HistogramV2SimtFullLoadDetFp32Out {
public:
    __aicore__ inline HistogramV2SimtFullLoadDetFp32Out(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR min, GM_ADDR max, GM_ADDR y, const HistogramV2SimtTilingData* __restrict tilingData,
        TPipe* tPipe);
    __aicore__ inline void Process();

private:
    GlobalTensor<X_TYPE> xGm_;
    GlobalTensor<X_TYPE> minGm_;
    GlobalTensor<X_TYPE> maxGm_;
    GlobalTensor<float> yGm_;

    TPipe* pipe_;
    TBuf<TPosition::VECCALC> yIntBuf_;
    TBuf<TPosition::VECCALC> yFloatBuf_;

    int32_t blockIdx_ = 0;
    int64_t bins_ = 0;
    int64_t formerLength_ = 0;
    int64_t tailLength_ = 0;
    int64_t needXCoreNum_ = 0;
    int64_t clearYFactor_ = 0;
    int64_t clearYCoreNum_ = 0;
    int64_t clearYTail_ = 0;
};

template <typename X_TYPE, typename COMPUTE_TYPE>
__aicore__ inline void HistogramV2SimtFullLoadDetFp32Out<X_TYPE, COMPUTE_TYPE>::Init(
    GM_ADDR x, GM_ADDR min, GM_ADDR max, GM_ADDR y, const HistogramV2SimtTilingData* __restrict tilingData,
    TPipe* tPipe)
{
    this->pipe_ = tPipe;
    this->blockIdx_ = static_cast<int32_t>(GetBlockIdx());
    this->bins_ = tilingData->bins;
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

    this->pipe_->InitBuffer(this->yIntBuf_, this->bins_ * sizeof(int32_t));
    this->pipe_->InitBuffer(this->yFloatBuf_, this->bins_ * sizeof(float));
}

template <typename X_TYPE, typename COMPUTE_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void UbSimtComputeDet(
    __gm__ X_TYPE* xGmAddr, __ubuf__ int32_t* yLocalIntAddr, const int64_t xIndexBase, const int64_t coreDataLength,
    const COMPUTE_TYPE minValue, const COMPUTE_TYPE maxValue, const COMPUTE_TYPE minMaxLength, const int64_t bins)
{
    for (int32_t index = static_cast<int32_t>(Simt::GetThreadIdx()); index < coreDataLength;
         index += static_cast<int32_t>(Simt::GetThreadNum())) {
        int64_t xIndex = xIndexBase + index;
        COMPUTE_TYPE value = static_cast<COMPUTE_TYPE>(xGmAddr[xIndex]);
        if (value >= minValue && value <= maxValue) {
            int32_t indexBin = static_cast<int32_t>((value - minValue) * bins / minMaxLength);
            if (indexBin == bins) {
                indexBin -= 1;
            }
            Simt::AtomicAdd(yLocalIntAddr + indexBin, static_cast<int32_t>(1));
        }
    }
}

template <typename X_TYPE, typename COMPUTE_TYPE>
__aicore__ inline void HistogramV2SimtFullLoadDetFp32Out<X_TYPE, COMPUTE_TYPE>::Process()
{
    if (blockIdx_ < GetBlockNum()) {
        LocalTensor<int32_t> yLocalInt = this->yIntBuf_.template Get<int32_t>();
        Duplicate(yLocalInt, static_cast<int32_t>(0), this->bins_);

        if (blockIdx_ < clearYCoreNum_) {
            int64_t clearYIndexBase = blockIdx_ * this->clearYFactor_;
            int64_t clearYDataLength = blockIdx_ == this->clearYCoreNum_ - 1 ? this->clearYTail_ : this->clearYFactor_;
            LocalTensor<float> yLocalFloat = this->yFloatBuf_.template Get<float>();
            Duplicate(yLocalFloat, 0.0f, clearYDataLength);
            DataCopyExtParams dataCopyExtParams{
                static_cast<uint16_t>(1), static_cast<uint32_t>(clearYDataLength * sizeof(float)), 0, 0, 0};
            DataCopyPad(yGm_[clearYIndexBase], yLocalFloat, dataCopyExtParams);
        }

#ifndef __CCE_UT_TEST__
        SyncAll();
#endif

        if (blockIdx_ < needXCoreNum_) {
            COMPUTE_TYPE minValue = static_cast<COMPUTE_TYPE>(this->minGm_(0));
            COMPUTE_TYPE maxValue = static_cast<COMPUTE_TYPE>(this->maxGm_(0));

            if (minValue == maxValue) {
                minValue = minValue - 1;
                maxValue = maxValue + 1;
            }

            COMPUTE_TYPE minMaxLength = maxValue - minValue;
            int64_t xIndexBase = blockIdx_ * this->formerLength_;
            int64_t coreDataLength = blockIdx_ == needXCoreNum_ - 1 ? this->tailLength_ : this->formerLength_;
            __gm__ X_TYPE* xGmAddr = (__gm__ X_TYPE*)xGm_.GetPhyAddr();
            __ubuf__ int32_t* yLocalIntAddr = (__ubuf__ int32_t*)yLocalInt.GetPhyAddr();

            Simt::VF_CALL<UbSimtComputeDet<X_TYPE, COMPUTE_TYPE>>(
                Simt::Dim3{THREAD_NUM, 1, 1}, xGmAddr, yLocalIntAddr, xIndexBase, coreDataLength, minValue, maxValue,
                minMaxLength, this->bins_);

            event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventId);
            WaitFlag<HardEvent::V_MTE3>(eventId);

            LocalTensor<float> yLocalFloat = this->yFloatBuf_.template Get<float>();
            Cast(yLocalFloat, yLocalInt, RoundMode::CAST_NONE, this->bins_);

            DataCopyExtParams dataCopyExtParamsAdd{
                static_cast<uint16_t>(1), static_cast<uint32_t>(this->bins_ * sizeof(float)), 0, 0, 0};
            SetAtomicAdd<float>();
            DataCopyPad(yGm_, yLocalFloat, dataCopyExtParamsAdd);
            SetAtomicNone();
        }
    }
}

} // namespace HistogramV2SIMT

#endif // HISTOGRAM_V2_SIMT_FULL_LOAD_DET_FP32OUT_H
