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
 * \file apply_ftrl_regbase.h
 * \brief
 */

#ifndef APPLY_FTRL_REGBASE_H
#define APPLY_FTRL_REGBASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_ftrl_tiling_data.h"
#include "apply_ftrl_tiling_key.h"

namespace NsApplyFtrl {

using AscendC::Cast;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPad;
using AscendC::DataCopyPadExtParams;
using AscendC::Duplicate;
using AscendC::GetBlockIdx;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::PipeBarrier;
using AscendC::Power;
using AscendC::QuePosition;
using AscendC::RoundMode;
using AscendC::SetFlag;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TQue;
using AscendC::WaitFlag;

constexpr AscendC::Reg::CastTrait CAST_TRAIT_B16_TO_B32 = {AscendC::Reg::RegLayout::ZERO,
                                                           AscendC::Reg::SatMode::UNKNOWN,
                                                           AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait CAST_TRAIT_B32_TO_BF16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr AscendC::Reg::CastTrait CAST_TRAIT_B32_TO_FP16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                            AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T>
__simd_callee__ inline void LoadAsFp32(AscendC::Reg::RegTensor<float>& dst, __ubuf__ T* src, uint32_t offset,
                                       AscendC::Reg::MaskReg mask)
{
    if constexpr (std::is_same_v<T, float>) {
        AscendC::Reg::LoadAlign(dst, src + offset);
    } else {
        AscendC::Reg::RegTensor<T> low;
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(low, src + offset);
        AscendC::Reg::Cast<float, T, CAST_TRAIT_B16_TO_B32>(dst, low, mask);
    }
}

template <typename T>
__simd_callee__ inline void StoreFromFp32(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src, uint32_t offset,
                                          AscendC::Reg::MaskReg mask)
{
    if constexpr (std::is_same_v<T, float>) {
        AscendC::Reg::StoreAlign(dst + offset, src, mask);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        AscendC::Reg::RegTensor<T> low;
        AscendC::Reg::Cast<T, float, CAST_TRAIT_B32_TO_BF16>(low, src, mask);
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, low, mask);
    } else {
        AscendC::Reg::RegTensor<T> low;
        AscendC::Reg::Cast<T, float, CAST_TRAIT_B32_TO_FP16>(low, src, mask);
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, low, mask);
    }
}

template <typename T>
__simd_vf__ inline void ApplyFtrlPreVF(__ubuf__ float* accumNewOut, __ubuf__ float* accumCopyOut, __ubuf__ T* accum,
                                       __ubuf__ T* grad, uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    using namespace AscendC::Reg;
    RegTensor<float> accReg, gradReg, tmpReg;
    MaskReg mask;
    uint32_t remain = count;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        uint32_t curCount = remain > oneRepeatSize ? oneRepeatSize : remain;
        mask = UpdateMask<float>(curCount);
        uint32_t offset = i * oneRepeatSize;
        __VEC_SCOPE__
        {
            LoadAsFp32<T>(accReg, accum, offset, mask);
            LoadAsFp32<T>(gradReg, grad, offset, mask);
            Mul(tmpReg, gradReg, gradReg, mask);       // grad^2
            Add(tmpReg, accReg, tmpReg, mask);         // accum + grad^2 = accum_new
            StoreAlign(accumNewOut + offset, tmpReg, mask);  // -> powSrc first half (anp src)
            StoreAlign(accumCopyOut + offset, accReg, mask); // raw accum -> powSrc second half (ap src)
        }
        remain = remain > oneRepeatSize ? remain - oneRepeatSize : 0;
    }
}

template <typename T>
__simd_vf__ inline void ApplyFtrlPostVF(__ubuf__ T* varOut, __ubuf__ T* accumOut, __ubuf__ T* linearOut,
                                        __ubuf__ float* anp, __ubuf__ float* ap, __ubuf__ T* var, __ubuf__ T* linear,
                                        __ubuf__ T* grad, __ubuf__ float* accumNew, float lr, float l1, float twoL2,
                                        uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    using namespace AscendC::Reg;
    RegTensor<float> anpReg, apReg, varReg, linReg, gradReg, accNewReg;
    RegTensor<float> lnReg, quadReg, numReg, signReg, posReg, negReg, tmpReg;
    RegTensor<float> lrReg, oneReg, zeroReg;
    MaskReg mask, mGt, mLt, mAbs;

    Duplicate<float, float, RegTensor<float>>(lrReg, lr);
    Duplicate<float, float, RegTensor<float>>(oneReg, 1.0f);
    Duplicate<float, float, RegTensor<float>>(zeroReg, 0.0f);

    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        uint32_t curCount = remain > oneRepeatSize ? oneRepeatSize : remain;
        mask = UpdateMask<float>(curCount);
        uint32_t offset = i * oneRepeatSize;
        __VEC_SCOPE__
        {
            LoadAlign(anpReg, anp + offset);
            LoadAlign(apReg, ap + offset);
            LoadAsFp32<T>(varReg, var, offset, mask);
            LoadAsFp32<T>(linReg, linear, offset, mask);
            LoadAsFp32<T>(gradReg, grad, offset, mask);

            // linear_new = linear + grad - (anp - ap) * var / lr
            Sub(tmpReg, anpReg, apReg, mask);   // anp - ap
            Mul(tmpReg, tmpReg, varReg, mask);  // * var
            Div(tmpReg, tmpReg, lrReg, mask);   // / lr
            Sub(tmpReg, gradReg, tmpReg, mask); // grad - tmp
            Add(lnReg, linReg, tmpReg, mask);   // linear_new

            // quadratic = anp / lr + 2*l2
            Div(quadReg, anpReg, lrReg, mask);
            Adds(quadReg, quadReg, twoL2, mask);

            // sign(linear_new) = [linear_new > 0] - [linear_new < 0]
            Compares<float, AscendC::CMPMODE::GT>(mGt, lnReg, 0.0f, mask);
            Select<float>(posReg, oneReg, zeroReg, mGt); // [linear_new > 0]
            Compares<float, AscendC::CMPMODE::LT>(mLt, lnReg, 0.0f, mask);
            Select<float>(negReg, oneReg, zeroReg, mLt); // [linear_new < 0]
            Sub(signReg, posReg, negReg, mask);   // sign

            // numerator = sign*l1 - linear_new ; var_select = numerator / quadratic
            Muls(numReg, signReg, l1, mask);
            Sub(numReg, numReg, lnReg, mask);
            Div(numReg, numReg, quadReg, mask);

            // var_new = (|linear_new| > l1) ? var_select : 0
            Abs(tmpReg, lnReg, mask);
            Compares<float, AscendC::CMPMODE::GT>(mAbs, tmpReg, l1, mask);
            Select<float>(tmpReg, numReg, zeroReg, mAbs); // reuse tmpReg as var_new

            // accum_out = accum_new (accum already consumed by Power).
            LoadAlign(accNewReg, accumNew + offset);

            StoreFromFp32<T>(varOut, tmpReg, offset, mask);
            StoreFromFp32<T>(linearOut, lnReg, offset, mask);
            StoreFromFp32<T>(accumOut, accNewReg, offset, mask);
        }
        remain = remain > oneRepeatSize ? remain - oneRepeatSize : 0;
    }
}

__simd_vf__ inline void BuildBf16OneConstVF(__ubuf__ bfloat16_t* dst, uint32_t count)
{
    using namespace AscendC::Reg;
    RegTensor<float> oneF32Reg;
    RegTensor<bfloat16_t> oneBf16Reg;
    MaskReg mask = UpdateMask<float>(count);
    Duplicate<float, float, RegTensor<float>>(oneF32Reg, 1.0f);
    Cast<bfloat16_t, float, CAST_TRAIT_B32_TO_BF16>(oneBf16Reg, oneF32Reg, mask);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst, oneBf16Reg, mask);
}

template <typename T>
class ApplyFtrl {
    static constexpr int32_t BUFFER_NUM = 2;

public:
    __aicore__ inline ApplyFtrl() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr, GM_ADDR l1,
                                GM_ADDR l2, GM_ADDR lr_power, GM_ADDR varOut, GM_ADDR accumOut, GM_ADDR linearOut,
                                const ApplyFtrlTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitUbBuffers();
    __aicore__ inline void BuildBf16OneConstant();
    __aicore__ inline void LoadAllScalars();

    __aicore__ inline void CopyInTile(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOutTile(int64_t gmOffset, int64_t currentNum);

    __aicore__ inline void ComputeCore(const LocalTensor<T>& var, const LocalTensor<T>& accum,
                                       const LocalTensor<T>& linear, const LocalTensor<T>& grad,
                                       const LocalTensor<T>& varOut, const LocalTensor<T>& accumOut,
                                       const LocalTensor<T>& linearOut, int32_t n);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> varInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> accumInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> linearInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradInQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> varOutQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> accumOutQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> linearOutQue_;
    TBuf<QuePosition::VECCALC> powSrcBuf_; // [accum_new | accum]  (Power src, 2*ubFactor)
    TBuf<QuePosition::VECCALC> powDstBuf_; // [anp | ap]           (Power dst, 2*ubFactor)
    TBuf<QuePosition::VECCALC> powTmpBuf_;
    TBuf<QuePosition::VECCALC> scalarBatchBuf_;    // 4*32B, all dtypes
    TBuf<QuePosition::VECCALC> scalarBatchF32Buf_; // bf16: batched Cast dst for LoadAllScalars
    TBuf<QuePosition::VECCALC> bf16ConstBuf_;      // cached bf16(1.0)

    GlobalTensor<T> varGm_;
    GlobalTensor<T> accumGm_;
    GlobalTensor<T> linearGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> lrGm_;
    GlobalTensor<T> l1Gm_;
    GlobalTensor<T> l2Gm_;
    GlobalTensor<T> lrPowerGm_;
    GlobalTensor<T> varOutGm_;
    GlobalTensor<T> accumOutGm_;
    GlobalTensor<T> linearOutGm_;

    float lrScalar_ = 0.0f;
    float l1Scalar_ = 0.0f;
    float l2Scalar_ = 0.0f;
    float lrPowerScalar_ = 0.0f;

    int64_t blockOffset_ = 0;
    int64_t blockLen_ = 0;
    int64_t ubFactor_ = 0;
    int64_t powTmpBytes_ = 0;
};

template <typename T>
__aicore__ inline void ApplyFtrl<T>::LoadAllScalars()
{
    constexpr int32_t SL = static_cast<int32_t>(AscendC::GetDataBlockSizeInBytes()) / static_cast<int32_t>(sizeof(T));
    LocalTensor<T> buf = scalarBatchBuf_.template Get<T>(); // 4*SL elems (4 data blocks)

    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};

    DataCopyPad(buf[0 * SL], lrGm_, params, pad);
    DataCopyPad(buf[1 * SL], l1Gm_, params, pad);
    DataCopyPad(buf[2 * SL], l2Gm_, params, pad);
    DataCopyPad(buf[3 * SL], lrPowerGm_, params, pad);

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        event_t evtMte2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(evtMte2V);
        WaitFlag<HardEvent::MTE2_V>(evtMte2V);

        LocalTensor<float> f32 = scalarBatchF32Buf_.template Get<float>();
        Cast(f32, buf, RoundMode::CAST_NONE, 4 * SL); // one Cast over the whole span

        event_t evtVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evtVS);
        WaitFlag<HardEvent::V_S>(evtVS);

        lrScalar_ = f32.GetValue(0 * SL);
        l1Scalar_ = f32.GetValue(1 * SL);
        l2Scalar_ = f32.GetValue(2 * SL);
        lrPowerScalar_ = f32.GetValue(3 * SL);
    } else {
        event_t evtMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(evtMte2S);
        WaitFlag<HardEvent::MTE2_S>(evtMte2S);

        lrScalar_ = static_cast<float>(buf.GetValue(0 * SL));
        l1Scalar_ = static_cast<float>(buf.GetValue(1 * SL));
        l2Scalar_ = static_cast<float>(buf.GetValue(2 * SL));
        lrPowerScalar_ = static_cast<float>(buf.GetValue(3 * SL));
    }
}

template <typename T>
__aicore__ inline void ApplyFtrl<T>::InitUbBuffers()
{
    pipe_.InitBuffer(varInQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(accumInQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(linearInQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(gradInQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(varOutQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(accumOutQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(linearOutQue_, 2, ubFactor_ * sizeof(T));

    constexpr int32_t kBlockBytes = static_cast<int32_t>(AscendC::GetDataBlockSizeInBytes());
    pipe_.InitBuffer(scalarBatchBuf_, 4 * kBlockBytes);
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        constexpr int32_t kBf16PerBlock = kBlockBytes / static_cast<int32_t>(sizeof(T));
        pipe_.InitBuffer(scalarBatchF32Buf_, 4 * kBf16PerBlock * static_cast<int32_t>(sizeof(float)));
        pipe_.InitBuffer(bf16ConstBuf_, kBlockBytes);
    }

    pipe_.InitBuffer(powSrcBuf_, 2 * ubFactor_ * sizeof(float));
    pipe_.InitBuffer(powDstBuf_, 2 * ubFactor_ * sizeof(float));

    pipe_.InitBuffer(powTmpBuf_, static_cast<int32_t>(powTmpBytes_));
}

template <typename T>
__aicore__ inline void ApplyFtrl<T>::BuildBf16OneConstant()
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        LocalTensor<T> oneConst = bf16ConstBuf_.template Get<T>();
        constexpr int32_t kBlockF32 = static_cast<int32_t>(AscendC::GetDataBlockSizeInBytes()) / sizeof(float);
        asc_vf_call<BuildBf16OneConstVF>((__ubuf__ bfloat16_t*)oneConst.GetPhyAddr(),
                                          static_cast<uint32_t>(kBlockF32));
        event_t evtVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evtVS);
        WaitFlag<HardEvent::V_S>(evtVS);
    }
}

template <typename T>
__aicore__ inline void ApplyFtrl<T>::Init(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr,
                                          GM_ADDR l1, GM_ADDR l2, GM_ADDR lr_power, GM_ADDR varOut, GM_ADDR accumOut,
                                          GM_ADDR linearOut, const ApplyFtrlTilingData* tilingData)
{
    ubFactor_ = tilingData->ubFactor;
    powTmpBytes_ = tilingData->powTmpBytes;

    if (tilingData->totalElements == 0 || tilingData->blockFactor == 0) {
        blockOffset_ = 0;
        blockLen_ = 0;
        return;
    }

    blockOffset_ = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    int64_t remaining = tilingData->totalElements - blockOffset_;
    if (remaining <= 0) {
        blockLen_ = 0;
        return;
    }
    blockLen_ = (remaining > tilingData->blockFactor) ? tilingData->blockFactor : remaining;

    varGm_.SetGlobalBuffer((__gm__ T*)var + blockOffset_, blockLen_);
    accumGm_.SetGlobalBuffer((__gm__ T*)accum + blockOffset_, blockLen_);
    linearGm_.SetGlobalBuffer((__gm__ T*)linear + blockOffset_, blockLen_);
    gradGm_.SetGlobalBuffer((__gm__ T*)grad + blockOffset_, blockLen_);
    varOutGm_.SetGlobalBuffer((__gm__ T*)varOut + blockOffset_, blockLen_);
    accumOutGm_.SetGlobalBuffer((__gm__ T*)accumOut + blockOffset_, blockLen_);
    linearOutGm_.SetGlobalBuffer((__gm__ T*)linearOut + blockOffset_, blockLen_);

    lrGm_.SetGlobalBuffer((__gm__ T*)lr, 1);
    l1Gm_.SetGlobalBuffer((__gm__ T*)l1, 1);
    l2Gm_.SetGlobalBuffer((__gm__ T*)l2, 1);
    lrPowerGm_.SetGlobalBuffer((__gm__ T*)lr_power, 1);

    InitUbBuffers();

    LoadAllScalars();

    BuildBf16OneConstant();
}

template <typename T>
__aicore__ inline void ApplyFtrl<T>::CopyInTile(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> varLocal = varInQue_.template AllocTensor<T>();
    LocalTensor<T> accumLocal = accumInQue_.template AllocTensor<T>();
    LocalTensor<T> linearLocal = linearInQue_.template AllocTensor<T>();
    LocalTensor<T> gradLocal = gradInQue_.template AllocTensor<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    constexpr int64_t kAlignBlock = static_cast<int64_t>(AscendC::GetDataBlockSizeInBytes()) / sizeof(T);
    int64_t alignedNum = ((currentNum + kAlignBlock - 1) / kAlignBlock) * kAlignBlock;
    uint8_t rightPadCount = static_cast<uint8_t>(alignedNum - currentNum);

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        DataCopyPadExtParams<T> padIntZeroParams{true, 0, rightPadCount, 0};
        DataCopyPadExtParams<T> padNoneParams{false, 0, 0, 0};

        LocalTensor<T> oneConst = bf16ConstBuf_.template Get<T>();
        T oneVal = oneConst.GetValue(0);
        event_t evtSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(evtSV);
        WaitFlag<HardEvent::S_V>(evtSV);
        Duplicate(accumLocal, oneVal, static_cast<int32_t>(alignedNum));
        event_t evtVMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(evtVMte2);
        WaitFlag<HardEvent::V_MTE2>(evtVMte2);

        DataCopyPad(varLocal, varGm_[gmOffset], copyParams, padIntZeroParams);
        DataCopyPad(accumLocal, accumGm_[gmOffset], copyParams, padNoneParams);
        DataCopyPad(linearLocal, linearGm_[gmOffset], copyParams, padIntZeroParams);
        DataCopyPad(gradLocal, gradGm_[gmOffset], copyParams, padIntZeroParams);
    } else {
        DataCopyPadExtParams<T> padZeroParams{true, 0, rightPadCount, static_cast<T>(0)};
        DataCopyPadExtParams<T> padOneParams{true, 0, rightPadCount, static_cast<T>(1.0f)};

        DataCopyPad(varLocal, varGm_[gmOffset], copyParams, padZeroParams);
        DataCopyPad(accumLocal, accumGm_[gmOffset], copyParams, padOneParams);
        DataCopyPad(linearLocal, linearGm_[gmOffset], copyParams, padZeroParams);
        DataCopyPad(gradLocal, gradGm_[gmOffset], copyParams, padZeroParams);
    }

    varInQue_.EnQue(varLocal);
    accumInQue_.EnQue(accumLocal);
    linearInQue_.EnQue(linearLocal);
    gradInQue_.EnQue(gradLocal);
}

template <typename T>
__aicore__ inline void ApplyFtrl<T>::ComputeCore(const LocalTensor<T>& var, const LocalTensor<T>& accum,
                                                  const LocalTensor<T>& linear, const LocalTensor<T>& grad,
                                                  const LocalTensor<T>& varOut, const LocalTensor<T>& accumOut,
                                                  const LocalTensor<T>& linearOut, int32_t n)
{
    LocalTensor<float> powSrc = powSrcBuf_.template Get<float>(); // [accum_new | accum]
    LocalTensor<float> powDst = powDstBuf_.template Get<float>(); // [anp | ap]

    const float index = -lrPowerScalar_;
    const float lr = lrScalar_;
    const float l1 = l1Scalar_;
    const float twoL2 = 2.0f * l2Scalar_;

    const uint32_t count = static_cast<uint32_t>(n);
    constexpr uint32_t VL_F = AscendC::GetVecLen() / sizeof(float);
    const uint16_t rep = AscendC::CeilDivision(count, VL_F);
    constexpr uint32_t kAlign8 = static_cast<uint32_t>(AscendC::GetDataBlockSizeInBytes()) / sizeof(float);
    const uint32_t alignedN = ((count + kAlign8 - 1) / kAlign8) * kAlign8;
    __ubuf__ float* powSrcA = (__ubuf__ float*)powSrc.GetPhyAddr(); // accum_new half
    __ubuf__ float* powSrcB = powSrcA + alignedN;                   // accum half
    __ubuf__ float* powDstA = (__ubuf__ float*)powDst.GetPhyAddr(); // anp half
    __ubuf__ float* powDstB = powDstA + alignedN;                   // ap  half

    asc_vf_call<ApplyFtrlPreVF<T>>(powSrcA, powSrcB, (__ubuf__ T*)accum.GetPhyAddr(),
                                   (__ubuf__ T*)grad.GetPhyAddr(), count, VL_F, rep);
    PipeBarrier<PIPE_V>();

    static constexpr AscendC::PowerConfig kPowerCfg = {AscendC::PowerAlgo::DOUBLE_FLOAT_TECH};
    Power<float, false, kPowerCfg>(powDst, powSrc, index, powTmpBuf_.template Get<uint8_t>(), alignedN + count);
    PipeBarrier<PIPE_V>();

    asc_vf_call<ApplyFtrlPostVF<T>>((__ubuf__ T*)varOut.GetPhyAddr(), (__ubuf__ T*)accumOut.GetPhyAddr(),
                                     (__ubuf__ T*)linearOut.GetPhyAddr(), powDstA, powDstB,
                                     (__ubuf__ T*)var.GetPhyAddr(), (__ubuf__ T*)linear.GetPhyAddr(),
                                     (__ubuf__ T*)grad.GetPhyAddr(), powSrcA, lr, l1, twoL2, count, VL_F, rep);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void ApplyFtrl<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> varLocal = varInQue_.template DeQue<T>();
    LocalTensor<T> accumLocal = accumInQue_.template DeQue<T>();
    LocalTensor<T> linearLocal = linearInQue_.template DeQue<T>();
    LocalTensor<T> gradLocal = gradInQue_.template DeQue<T>();

    LocalTensor<T> varOutLocal = varOutQue_.template AllocTensor<T>();
    LocalTensor<T> accumOutLocal = accumOutQue_.template AllocTensor<T>();
    LocalTensor<T> linearOutLocal = linearOutQue_.template AllocTensor<T>();

    int32_t count = static_cast<int32_t>(currentNum);
    ComputeCore(varLocal, accumLocal, linearLocal, gradLocal, varOutLocal, accumOutLocal, linearOutLocal, count);

    varOutQue_.template EnQue<T>(varOutLocal);
    accumOutQue_.template EnQue<T>(accumOutLocal);
    linearOutQue_.template EnQue<T>(linearOutLocal);

    varInQue_.FreeTensor(varLocal);
    accumInQue_.FreeTensor(accumLocal);
    linearInQue_.FreeTensor(linearLocal);
    gradInQue_.FreeTensor(gradLocal);
}

template <typename T>
__aicore__ inline void ApplyFtrl<T>::CopyOutTile(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> varOutLocal = varOutQue_.template DeQue<T>();
    LocalTensor<T> accumOutLocal = accumOutQue_.template DeQue<T>();
    LocalTensor<T> linearOutLocal = linearOutQue_.template DeQue<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(varOutGm_[gmOffset], varOutLocal, copyParams);
    DataCopyPad(accumOutGm_[gmOffset], accumOutLocal, copyParams);
    DataCopyPad(linearOutGm_[gmOffset], linearOutLocal, copyParams);

    varOutQue_.FreeTensor(varOutLocal);
    accumOutQue_.FreeTensor(accumOutLocal);
    linearOutQue_.FreeTensor(linearOutLocal);
}

template <typename T>
__aicore__ inline void ApplyFtrl<T>::Process()
{
    if (blockLen_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLen_ + ubFactor_ - 1) / ubFactor_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t gmOffset = i * ubFactor_;
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLen_ - gmOffset) : ubFactor_;
        CopyInTile(gmOffset, currentNum);
        Compute(currentNum);
        CopyOutTile(gmOffset, currentNum);
    }
}

} // namespace NsApplyFtrl

#endif // APPLY_FTRL_REGBASE_H
