/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file lars_v2_update.h
 * \brief LarsV2Update kernel class (arch35 / Ascend950).
 *
 * Implements the LARS gradient rescaling stage 2 per element:
 *
 *   wn = sqrt(w_square_sum)             // 1-element scalar
 *   gn = sqrt(g_square_sum)             // 1-element scalar
 *   if wn == 0 or gn == 0:
 *       coef = 1.0
 *   else:
 *       coef = hyperpara * wn / (gn + weight_decay * wn + epsilon)
 *       if use_clip:
 *           coef = clamp(coef / learning_rate, 0.0, 1.0)
 *   for each i:
 *       y[i] = coef * (g[i] + weight_decay * w[i])
 *
 * Layout:
 *   - 4 small 32B-aligned UB buffers stage the four scalars
 *     (w_square_sum, g_square_sum, weight_decay, learning_rate). The two
 *     "_square_sum" tensors are passed through AscendC::Sqrt before being
 *     read out via GetValue() so we never invoke stdlib sqrt() in NPU
 *     kernel context.
 *   - The vector body sees only two scalars (coef, wd) and runs the
 *     classic Muls/Add/Muls trio over each tile.
 */

#ifndef LARS_V2_UPDATE_H
#define LARS_V2_UPDATE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lars_v2_update_tiling_data.h"
#include "lars_v2_update_tiling_key.h"

namespace NsLarsV2Update {

using AscendC::TPipe;
using AscendC::TQue;
using AscendC::TBuf;
using AscendC::QuePosition;
using AscendC::HardEvent;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPadExtParams;
using AscendC::DataCopyPad;
using AscendC::GetBlockIdx;
using AscendC::Add;
using AscendC::Muls;
using AscendC::Sqrt;

constexpr int32_t BUFFER_NUM = 1;
// 32B alignment — 8 fp32 elements; only [0] is used after Sqrt.
constexpr int32_t SCALAR_BUF_BYTES = 32;
constexpr int32_t SCALAR_LANE_NUM = SCALAR_BUF_BYTES / sizeof(float);

template <typename T>
class LarsV2Update {
public:
    __aicore__ inline LarsV2Update() {}

    __aicore__ inline void Init(GM_ADDR w, GM_ADDR g,
                                GM_ADDR wSquareSum, GM_ADDR gSquareSum,
                                GM_ADDR weightDecay, GM_ADDR learningRate,
                                GM_ADDR y,
                                const LarsV2UpdateTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInTile(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOutTile(int64_t gmOffset, int64_t currentNum);

    __aicore__ inline void LoadScalarsAndComputeCoef(GM_ADDR wSquareSum,
                                                     GM_ADDR gSquareSum,
                                                     GM_ADDR weightDecay,
                                                     GM_ADDR learningRate);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> wInQue_;
    TQue<QuePosition::VECIN,  BUFFER_NUM> gInQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yOutQue_;

    TBuf<QuePosition::VECCALC> tmpBuf_;     // (g + wd*w) staging

    // Scalar staging — each holds 8 fp32 lanes (32B), only [0] is read.
    TBuf<QuePosition::VECCALC> wssBuf_;
    TBuf<QuePosition::VECCALC> gssBuf_;
    TBuf<QuePosition::VECCALC> wdBuf_;
    TBuf<QuePosition::VECCALC> lrBuf_;

    GlobalTensor<T> wGm_;
    GlobalTensor<T> gGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> wssGm_;
    GlobalTensor<T> gssGm_;
    GlobalTensor<T> wdGm_;
    GlobalTensor<T> lrGm_;

    // Tiling-derived members.
    int64_t blockOffset_ = 0;
    int64_t blockLen_    = 0;
    int64_t ubFactor_    = 0;

    float    hyperpara_  = 0.0f;
    float    epsilon_    = 0.0f;
    uint32_t useClip_    = 0U;

    // Computed in Init.
    float coef_   = 1.0f;
    float wdVal_  = 0.0f;
};

template <typename T>
__aicore__ inline void LarsV2Update<T>::Init(
    GM_ADDR w, GM_ADDR g,
    GM_ADDR wSquareSum, GM_ADDR gSquareSum,
    GM_ADDR weightDecay, GM_ADDR learningRate,
    GM_ADDR y,
    const LarsV2UpdateTilingData* tilingData)
{
    ubFactor_  = tilingData->ubFactor;
    hyperpara_ = tilingData->hyperpara;
    epsilon_   = tilingData->epsilon;
    useClip_   = tilingData->useClip;

    if (tilingData->totalElements == 0 || tilingData->blockFactor == 0) {
        blockOffset_ = 0;
        blockLen_    = 0;
        return;
    }

    blockOffset_ = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    int64_t remaining = tilingData->totalElements - blockOffset_;
    if (remaining <= 0) {
        blockLen_ = 0;
        return;
    }
    blockLen_ = (remaining > tilingData->blockFactor)
                    ? tilingData->blockFactor
                    : remaining;

    wGm_.SetGlobalBuffer((__gm__ T*)w + blockOffset_, blockLen_);
    gGm_.SetGlobalBuffer((__gm__ T*)g + blockOffset_, blockLen_);
    yGm_.SetGlobalBuffer((__gm__ T*)y + blockOffset_, blockLen_);

    wssGm_.SetGlobalBuffer((__gm__ T*)wSquareSum, 1);
    gssGm_.SetGlobalBuffer((__gm__ T*)gSquareSum, 1);
    wdGm_.SetGlobalBuffer((__gm__ T*)weightDecay, 1);
    lrGm_.SetGlobalBuffer((__gm__ T*)learningRate, 1);

    pipe_.InitBuffer(wInQue_,  BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(gInQue_,  BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(yOutQue_, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(tmpBuf_,  ubFactor_ * sizeof(T));

    pipe_.InitBuffer(wssBuf_, SCALAR_BUF_BYTES);
    pipe_.InitBuffer(gssBuf_, SCALAR_BUF_BYTES);
    pipe_.InitBuffer(wdBuf_,  SCALAR_BUF_BYTES);
    pipe_.InitBuffer(lrBuf_,  SCALAR_BUF_BYTES);

    LoadScalarsAndComputeCoef(wSquareSum, gSquareSum, weightDecay, learningRate);
}

// =============================================================================
// LoadScalarsAndComputeCoef: pull the 4 single-element scalars from GM, run
// AscendC::Sqrt on the two square-sum tensors (Vector op), and derive the
// scalar coef + wdVal cached for the per-tile compute. Synchronisation:
//   - MTE2 -> V before Sqrt
//   - V    -> S before GetValue() of the Sqrt result
//   - MTE2 -> S before GetValue() of the still-on-UB raw weight_decay /
//                        learning_rate tensors
// =============================================================================
template <typename T>
__aicore__ inline void LarsV2Update<T>::LoadScalarsAndComputeCoef(
    GM_ADDR /*wSquareSum*/, GM_ADDR /*gSquareSum*/,
    GM_ADDR /*weightDecay*/, GM_ADDR /*learningRate*/)
{
    LocalTensor<T> wssL = wssBuf_.template Get<T>();
    LocalTensor<T> gssL = gssBuf_.template Get<T>();
    LocalTensor<T> wdL  = wdBuf_.template Get<T>();
    LocalTensor<T> lrL  = lrBuf_.template Get<T>();

    DataCopyExtParams cpyOne{1U, static_cast<uint32_t>(1 * sizeof(T)), 0U, 0U, 0U};
    DataCopyPadExtParams<T> padNone{false, 0U, 0U, static_cast<T>(0)};

    DataCopyPad(wssL, wssGm_, cpyOne, padNone);
    DataCopyPad(gssL, gssGm_, cpyOne, padNone);
    DataCopyPad(wdL,  wdGm_,  cpyOne, padNone);
    DataCopyPad(lrL,  lrGm_,  cpyOne, padNone);

    auto evtM2V = static_cast<AscendC::TEventID>(
        GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    AscendC::SetFlag<HardEvent::MTE2_V>(evtM2V);
    AscendC::WaitFlag<HardEvent::MTE2_V>(evtM2V);

    Sqrt(wssL, wssL, SCALAR_LANE_NUM);
    Sqrt(gssL, gssL, SCALAR_LANE_NUM);

    auto evtV2S = static_cast<AscendC::TEventID>(
        GetTPipePtr()->FetchEventID(HardEvent::V_S));
    AscendC::SetFlag<HardEvent::V_S>(evtV2S);
    AscendC::WaitFlag<HardEvent::V_S>(evtV2S);

    auto evtM2S = static_cast<AscendC::TEventID>(
        GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    AscendC::SetFlag<HardEvent::MTE2_S>(evtM2S);
    AscendC::WaitFlag<HardEvent::MTE2_S>(evtM2S);

    float wn    = static_cast<float>(wssL.GetValue(0));
    float gn    = static_cast<float>(gssL.GetValue(0));
    float wdVal = static_cast<float>(wdL.GetValue(0));
    float lrVal = static_cast<float>(lrL.GetValue(0));

    wdVal_ = wdVal;
    if (wn == 0.0f || gn == 0.0f) {
        coef_ = 1.0f;
    } else {
        float denom = gn + wdVal * wn + epsilon_;
        float coef  = hyperpara_ * wn / denom;
        if (useClip_ != 0U) {
            // TBE-clip path: clamp (coef / learning_rate) to [0, 1].
            float c = (lrVal != 0.0f) ? (coef / lrVal) : 0.0f;
            if (c < 0.0f) c = 0.0f;
            if (c > 1.0f) c = 1.0f;
            coef = c;
        }
        coef_ = coef;
    }
}

template <typename T>
__aicore__ inline void LarsV2Update<T>::CopyInTile(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> wL = wInQue_.template AllocTensor<T>();
    LocalTensor<T> gL = gInQue_.template AllocTensor<T>();

    DataCopyExtParams cpy{1U, static_cast<uint32_t>(currentNum * sizeof(T)),
                          0U, 0U, 0U};
    DataCopyPadExtParams<T> padNone{false, 0U, 0U, static_cast<T>(0)};

    DataCopyPad(wL, wGm_[gmOffset], cpy, padNone);
    DataCopyPad(gL, gGm_[gmOffset], cpy, padNone);

    wInQue_.EnQue(wL);
    gInQue_.EnQue(gL);
}

template <typename T>
__aicore__ inline void LarsV2Update<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> wL  = wInQue_.template DeQue<T>();
    LocalTensor<T> gL  = gInQue_.template DeQue<T>();
    LocalTensor<T> yL  = yOutQue_.template AllocTensor<T>();
    LocalTensor<T> tmp = tmpBuf_.template Get<T>();

    int32_t n = static_cast<int32_t>(currentNum);

    // tmp = wd * w
    Muls(tmp, wL, static_cast<T>(wdVal_), n);
    // tmp = g + tmp
    Add(tmp, gL, tmp, n);
    // y = coef * tmp
    Muls(yL, tmp, static_cast<T>(coef_), n);

    yOutQue_.template EnQue<T>(yL);
    wInQue_.FreeTensor(wL);
    gInQue_.FreeTensor(gL);
}

template <typename T>
__aicore__ inline void LarsV2Update<T>::CopyOutTile(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> yL = yOutQue_.template DeQue<T>();
    DataCopyExtParams cpy{1U, static_cast<uint32_t>(currentNum * sizeof(T)),
                          0U, 0U, 0U};
    DataCopyPad(yGm_[gmOffset], yL, cpy);
    yOutQue_.FreeTensor(yL);
}

template <typename T>
__aicore__ inline void LarsV2Update<T>::Process()
{
    if (blockLen_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLen_ + ubFactor_ - 1) / ubFactor_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t gmOffset = i * ubFactor_;
        int64_t currentNum = (i == (loopCount - 1))
                                 ? (blockLen_ - gmOffset)
                                 : ubFactor_;
        CopyInTile(gmOffset, currentNum);
        Compute(currentNum);
        CopyOutTile(gmOffset, currentNum);
    }
}

}  // namespace NsLarsV2Update

#endif  // LARS_V2_UPDATE_H
