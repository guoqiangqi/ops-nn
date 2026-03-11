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
 * \file apply_adam_w_quant_base.h
 * \brief
 */
#ifndef _APPLY_ADAM_W_QUANT_BASE_H_
#define _APPLY_ADAM_W_QUANT_BASE_H_

#include "kernel_operator.h"

namespace ApplyAdamWQuantNS {
using namespace AscendC;

constexpr int32_t Q_MAP_SIZE = 256;
constexpr uint32_t CALC_BUF_NUM = 6;
constexpr uint32_t PER_UINT8_8BITS = 8;
constexpr uint32_t REPEAT_NUM = 64;
constexpr uint32_t REPEAT_7_TIMES = 7;
constexpr uint32_t REPEAT_NUM_128 = 128;
constexpr uint32_t STRIDE_8 = 8;
constexpr uint32_t PER_4NUM_ONEMAX = 4;
constexpr uint32_t BROADCAST_DIM2 = 2;
constexpr uint32_t BROADCAST_AXIS1 = 1;

template <typename T>
__aicore__ inline void DataCopyIn(
    const AscendC::LocalTensor<T>& dst, const AscendC::GlobalTensor<T>& src, uint32_t count)
{
    AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    AscendC::DataCopyPad(dst, src, copyParams, padParams);
}

template <typename T>
__aicore__ inline void DataCopyOut(
    const AscendC::GlobalTensor<T>& dst, const AscendC::LocalTensor<T>& src, uint32_t count)
{
    AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    
    AscendC::DataCopyPad(dst, src, copyParams);
}

template <typename T, typename T1>
__aicore__ inline void CastF16ToFp32(
    const AscendC::LocalTensor<T>& dst, const AscendC::LocalTensor<T1>& src, uint32_t count)
{
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, count);
}

template <typename T, typename T1>
__aicore__ inline void CastFp32ToF16(
    const AscendC::LocalTensor<T>& dst, const AscendC::LocalTensor<T1>& src, uint32_t count)
{
    if constexpr (AscendC::IsSameType<T, half>::value) {
        Cast(dst, src, AscendC::RoundMode::CAST_NONE, count);
    } else { // bf16
        Cast(dst, src, AscendC::RoundMode::CAST_RINT, count);
    }
}

template <AscendC::HardEvent hardEvent>
__aicore__ inline void PipeSync()
{
    int32_t eventID = static_cast<int32_t>(GetTPipePtr()->FetchEventID(hardEvent));
    AscendC::SetFlag<hardEvent>(eventID);
    AscendC::WaitFlag<hardEvent>(eventID);
}

__aicore__ inline float PowS(
    const AscendC::LocalTensor<float>& dst, float srcScalar, const AscendC::LocalTensor<float>& src)
{
    AscendC::Power<float>(dst, srcScalar, src);
    PipeSync<AscendC::HardEvent::V_S>();
    float ret = dst.GetValue(0);
    AscendC::PipeBarrier<PIPE_ALL>();
    return ret;
}

template <typename T>
__aicore__ inline void BinarySearch(
    const AscendC::LocalTensor<T>& normState, const AscendC::LocalTensor<T>& qMap,
    AscendC::LocalTensor<uint8_t>& qState, AscendC::TBuf<>& calcBuf, int32_t singleBlockNum)
{
    uint32_t offset = 0;
    AscendC::LocalTensor<int32_t> lowerPivot = calcBuf.GetWithOffset<int32_t>(singleSize, offset);
    offset += singleSize * sizeof(int32_t);
    AscendC::LocalTensor<int32_t> upperPivot = calcBuf.GetWithOffset<int32_t>(singleSize, offset);
    offset += singleSize * sizeof(int32_t);
    AscendC::LocalTensor<int32_t> pivot = calcBuf.GetWithOffset<int32_t>(singleSize, offset);
    offset += singleSize * sizeof(int32_t);
    AscendC::LocalTensor<int32_t> gatherOffset = calcBuf.GetWithOffset<int32_t>(singleSize, offset);
    offset += singleSize * sizeof(int32_t);
    AscendC::LocalTensor<T> stateTmp = calcBuf.GetWithOffset<T>(singleSize, offset);
    offset += singleSize * sizeof(T);
    AscendC::LocalTensor<uint8_t> higgerMask = calcBuf.GetWithOffset<uint8_t>(singleSize / PER_UINT8_8BITS, offset);

    AscendC::Duplicate<int32_t>(lowerPivot, 0, singleSize);
    AscendC::Duplicate<int32_t>(upperPivot, Q_MAP_SIZE - 1, singleSize);
    AscendC::Duplicate<int32_t>(pivot, (Q_MAP_SIZE - 1) >> 1, singleSize);

    T midValue = qMap.GetValue((Q_MAP_SIZE - 1) >> 1);

    PipeSync<AscendC::HardEvent::S_V>();

    AscendC::Duplicate<T>(stateTmp, midValue, singleSize);

    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare<T, uint8_t>(higgerMask, normState, stateTmp, AscendC::CMPMODE::GT, singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Select<float, uint8_t>(
        lowerPivot.template ReinterpretCast<float>(), higgerMask, pivot.template ReinterpretCast<float>(),
        lowerPivot.template ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, REPEAT_NUM,
        singleSize / REPEAT_NUM, {1, 1, 1, 8, 8, 8});
    AscendC::Select<float, uint8_t>(
        upperPivot.template ReinterpretCast<float>(), higgerMask, upperPivot.template ReinterpretCast<float>(),
        pivot.template ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, REPEAT_NUM,
        singleSize / REPEAT_NUM, {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();

    for (int32_t i = 0; i < REPEAT_7_TIMES; ++i) {
        AscendC::Add<int32_t>(pivot, lowerPivot, upperPivot, singleSize);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight<int32_t>(pivot, pivot, 1, singleSize);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls<int32_t>(gatherOffset, pivot, sizeof(T), singleSize);
        AscendC::PipeBarrier<PIPE_V>();
#ifdef ASCENDC_CPU_DEBUG
        for (int i = 0; i < singleSize / Q_MAP_SIZE; i++) {
            AscendC::Gather<T>(
                stateTmp[i * Q_MAP_SIZE], qMap, gatherOffset.template ReinterpretCast<uint32_t>()[i * Q_MAP_SIZE],
                0, Q_MAP_SIZE);
        }
#else
        AscendC::Gather<T>(stateTmp, qMap, gatherOffset.template ReinterpretCast<uint32_t>(), 0, singleSize);
#endif
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Compare<T, uint8_t>(higgerMask, normState, stateTmp, AscendC::CMPMODE::GT, singleSize);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Select<float, uint8_t>(
            lowerPivot.template ReinterpretCast<float>(), higgerMask, pivot.template ReinterpretCast<float>(),
            lowerPivot.template ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, REPEAT_NUM,
            singleSize / REPEAT_NUM, {1, 1, 1, 8, 8, 8});

        AscendC::Select<float, uint8_t>(
            upperPivot.template ReinterpretCast<float>(), higgerMask, upperPivot.template ReinterpretCast<float>(),
            pivot.template ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, REPEAT_NUM,
            singleSize / REPEAT_NUM, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
    }

    AscendC::LocalTensor<T> lowerState = stateTmp;
    AscendC::LocalTensor<T> upperState = pivot.template ReinterpretCast<T>();

    AscendC::Muls<int32_t>(gatherOffset, lowerPivot, sizeof(T), singleSize);
    AscendC::PipeBarrier<PIPE_V>();
#ifdef ASCENDC_CPU_DEBUG
    for (int i = 0; i < singleSize / Q_MAP_SIZE; i++) {
        AscendC::Gather<T>(
            lowerState[i * Q_MAP_SIZE], qMap, gatherOffset.template ReinterpretCast<uint32_t>()[i * Q_MAP_SIZE], 0,
            Q_MAP_SIZE);
    }
#else
    AscendC::Gather<T>(lowerState, qMap, gatherOffset.template ReinterpretCast<uint32_t>(), 0, singleSize);
#endif
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub<T>(lowerState, normState, lowerState, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Abs<T>(lowerState, lowerState, singleSize);

    AscendC::Muls<int32_t>(gatherOffset, upperPivot, sizeof(T), singleSize);
    AscendC::PipeBarrier<PIPE_V>();
#ifdef ASCENDC_CPU_DEBUG
    for (int i = 0; i < singleSize / Q_MAP_SIZE; i++) {
        AscendC::Gather<T>(
            upperState[i * Q_MAP_SIZE], qMap, gatherOffset.template ReinterpretCast<uint32_t>()[i * Q_MAP_SIZE], 0,
            Q_MAP_SIZE);
    }
#else
    AscendC::Gather<T>(upperState, qMap, gatherOffset.template ReinterpretCast<uint32_t>(), 0, singleSize);
#endif
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub<T>(upperState, normState, upperState, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Abs<T>(upperState, upperState, singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Compare<T, uint8_t>(higgerMask, lowerState, upperState, AscendC::CMPMODE::LE, singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Select<float, uint8_t>(
        pivot.template ReinterpretCast<float>(), higgerMask, lowerPivot.template ReinterpretCast<float>(),
        upperPivot.template ReinterpretCast<float>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, REPEAT_NUM,
        singleSize / REPEAT_NUM, {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<int16_t, int32_t>(
        stateTmp.template ReinterpretCast<int16_t>(), pivot, AscendC::RoundMode::CAST_NONE, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<half, int16_t>(
        pivot.template ReinterpretCast<half>(), stateTmp.template ReinterpretCast<int16_t>(),
        AscendC::RoundMode::CAST_NONE, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<uint8_t, half>(
        qState, pivot.template ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void CheckSign(
    const AscendC::LocalTensor<T>& normState, const AscendC::LocalTensor<T>& qMap,
    AscendC::LocalTensor<uint8_t>& qState, AscendC::TBuf<>& calcBuf, int32_t singleBlockNum)
{
    uint32_t offset = 0;
    AscendC::LocalTensor<T> dqState = calcBuf.GetWithOffset<T>(singleSize, offset);
    offset += singleSize * sizeof(T);
    AscendC::LocalTensor<int32_t> gatherOffset = calcBuf.GetWithOffset<int32_t>(singleSize, offset);
    offset += singleSize * sizeof(int32_t);
    AscendC::LocalTensor<int16_t> oriQState = calcBuf.GetWithOffset<int16_t>(singleSize, offset);
    offset += singleSize * sizeof(int16_t);
    AscendC::LocalTensor<int16_t> negState = calcBuf.GetWithOffset<int16_t>(singleSize, offset);
    offset += singleSize * sizeof(int16_t);
    AscendC::LocalTensor<int16_t> posState = calcBuf.GetWithOffset<int16_t>(singleSize, offset);
    offset += singleSize * sizeof(int16_t);
    AscendC::LocalTensor<uint8_t> signChangeMask =
        calcBuf.GetWithOffset<uint8_t>(singleSize / PER_UINT8_8BITS, offset);
    offset += singleSize / PER_UINT8_8BITS;
    AscendC::LocalTensor<uint8_t> negMask = calcBuf.GetWithOffset<uint8_t>(singleSize / PER_UINT8_8BITS, offset);
    offset += singleSize / PER_UINT8_8BITS;
    AscendC::LocalTensor<uint8_t> posMask = calcBuf.GetWithOffset<uint8_t>(singleSize / PER_UINT8_8BITS, offset);

    AscendC::Cast<half, uint8_t>(
        oriQState.template ReinterpretCast<half>(), qState, AscendC::RoundMode::CAST_NONE, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<int16_t, half>(
        oriQState, oriQState.template ReinterpretCast<half>(), AscendC::RoundMode::CAST_RINT, singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Adds<int16_t>(negState, oriQState, -1, singleSize);
    AscendC::Adds<int16_t>(posState, oriQState, 1, singleSize);

    AscendC::Cast<half, uint8_t>(
        gatherOffset[singleSize >> 1].template ReinterpretCast<half>(), qState, AscendC::RoundMode::CAST_NONE,
        singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<int32_t, half>(
        gatherOffset, gatherOffset[singleSize >> 1].template ReinterpretCast<half>(), AscendC::RoundMode::CAST_RINT,
        singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls<int32_t>(gatherOffset, gatherOffset, sizeof(T), singleSize);
    AscendC::PipeBarrier<PIPE_V>();
#ifdef ASCENDC_CPU_DEBUG
    for (int i = 0; i < singleSize / Q_MAP_SIZE; i++) {
        AscendC::Gather<T>(
            dqState[i * Q_MAP_SIZE], qMap, gatherOffset.template ReinterpretCast<uint32_t>()[i * Q_MAP_SIZE], 0,
            Q_MAP_SIZE);
    }
#else
    AscendC::Gather<T>(dqState, qMap, gatherOffset.template ReinterpretCast<uint32_t>(), 0, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sign<T>(dqState, dqState, singleSize);
#endif
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::CompareScalar<T, uint8_t>(negMask, dqState, 0.0f, AscendC::CMPMODE::LT, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::CompareScalar<T, uint8_t>(posMask, dqState, 0.0f, AscendC::CMPMODE::GT, singleSize);

    AscendC::LocalTensor<T> signNormState = gatherOffset.template ReinterpretCast<T>();
    AscendC::Sign<T>(signNormState, normState, singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Compare<T, uint8_t>(signChangeMask, signNormState, dqState, AscendC::CMPMODE::NE, singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And<uint16_t>(
        negMask.template ReinterpretCast<uint16_t>(), signChangeMask.template ReinterpretCast<uint16_t>(),
        negMask.template ReinterpretCast<uint16_t>(), singleSize / PER_UINT8_8BITS / sizeof(uint16_t));
    AscendC::And<uint16_t>(
        posMask.template ReinterpretCast<uint16_t>(), signChangeMask.template ReinterpretCast<uint16_t>(),
        posMask.template ReinterpretCast<uint16_t>(), singleSize / PER_UINT8_8BITS / sizeof(uint16_t));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Select<half, uint8_t>(
        oriQState.template ReinterpretCast<half>(), negMask, negState.template ReinterpretCast<half>(),
        oriQState.template ReinterpretCast<half>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, REPEAT_NUM_128,
        singleSize / REPEAT_NUM_128, {1, 1, 1, 8, 8, 8});
    AscendC::Select<half, uint8_t>(
        oriQState.template ReinterpretCast<half>(), posMask, posState.template ReinterpretCast<half>(),
        oriQState.template ReinterpretCast<half>(), AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, REPEAT_NUM_128,
        singleSize / REPEAT_NUM_128, {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Cast<uint8_t, half>(
        qState, oriQState.template ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void UpdateStateAndParam(
    const AscendC::LocalTensor<T>& dqStateM, const AscendC::LocalTensor<T>& dqStateV, AscendC::LocalTensor<T>& grad,
    AscendC::LocalTensor<T>& var, AscendC::TBuf<>& calcBuf, int32_t singleBlockNum)
{
    uint32_t offset = 0;
    AscendC::LocalTensor<T> tmpVar = calcBuf.GetWithOffset<T>(singleSize, offset);

    AscendC::Muls<T>(grad, grad, static_cast<T>(gnormScale), singleSize);
    AscendC::Muls<T>(dqStateM, dqStateM, static_cast<T>(beta1), singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls<T>(tmpVar, grad, static_cast<T>(1 - beta1), singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<T>(dqStateM, dqStateM, tmpVar, singleSize);

    AscendC::Muls<T>(dqStateV, dqStateV, static_cast<T>(beta2), singleSize);
    AscendC::Mul<T>(grad, grad, grad, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls<T>(tmpVar, grad, static_cast<T>(1 - beta2), singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<T>(dqStateV, dqStateV, tmpVar, singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Sqrt<T>(tmpVar, dqStateV, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds<T>(tmpVar, tmpVar, static_cast<T>(eps * correction2), singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::LocalTensor<T> tmpVar1 = grad;
    AscendC::Muls<T>(tmpVar1, dqStateM, static_cast<T>(stepSize), singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Div<T>(tmpVar, tmpVar1, tmpVar, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<T>(var, var, tmpVar, singleSize);
    AscendC::PipeBarrier<PIPE_V>();

    if (weightDecay > 0) {
        AscendC::Muls<T>(var, var, static_cast<T>(1 - lr * weightDecay), singleSize);
    }
}

template <typename T>
__aicore__ inline void DeQuant(
    const AscendC::LocalTensor<uint8_t>& state, const AscendC::LocalTensor<T>& qMap,
    AscendC::LocalTensor<T>& absMax, AscendC::TBuf<>& calcBuf, int32_t singleBlockNum)
{
    uint32_t offset = 0;
    AscendC::LocalTensor<T> dqState = calcBuf.GetWithOffset<T>(singleSize, offset);
    offset += singleSize * sizeof(T);
    AscendC::LocalTensor<int32_t> gatherOffset = calcBuf.GetWithOffset<int32_t>(singleSize, offset);
    offset += singleSize * sizeof(int32_t);
    AscendC::LocalTensor<T> absMaxBrcb = calcBuf.GetWithOffset<T>(singleSize, offset);

    AscendC::Cast<half, uint8_t>(
        gatherOffset[singleSize >> 1].template ReinterpretCast<half>(), state, AscendC::RoundMode::CAST_NONE,
        singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<int32_t, half>(
        gatherOffset, gatherOffset[singleSize >> 1].template ReinterpretCast<half>(), AscendC::RoundMode::CAST_RINT,
        singleSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls<int32_t>(gatherOffset, gatherOffset, sizeof(T), singleSize);
    AscendC::PipeBarrier<PIPE_V>();
#ifdef ASCENDC_CPU_DEBUG
    for (int i = 0; i < singleSize / Q_MAP_SIZE; i++) {
        AscendC::Gather<T>(
            dqState[i * Q_MAP_SIZE], qMap, gatherOffset.template ReinterpretCast<uint32_t>()[i * Q_MAP_SIZE], 0,
            Q_MAP_SIZE);
    }
#else
    AscendC::Gather<T>(dqState, qMap, gatherOffset.template ReinterpretCast<uint32_t>(), 0, singleSize);
#endif
    uint32_t srcShape[2] = {static_cast<uint32_t>(singleBlockNum), 1};
    uint32_t dstShape[2] = {static_cast<uint32_t>(singleBlockNum), blockSize};
    AscendC::Broadcast<T, BROADCAST_DIM2, BROADCAST_AXIS1>(absMaxBrcb, absMax, dstShape, srcShape);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul<T>(state.template ReinterpretCast<T>(), dqState, absMaxBrcb, singleSize);
    AscendC::PipeBarrier<PIPE_V>();
}

}

#endif // _APPLY_ADAM_W_QUANT_BASE_H_