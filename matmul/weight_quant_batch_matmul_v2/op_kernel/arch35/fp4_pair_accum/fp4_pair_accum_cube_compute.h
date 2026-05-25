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
 * \file fp4_pair_accum_cube_compute.h
 * \brief Initial standalone AIC-side FP4 E1M2 pair-accum compute.
 */
#pragma once

#include "fp4_pair_accum_config.h"

using AscendC::FixpipeParamsC310;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LoadData2DMxParams;
using AscendC::LoadData2DParamsV2;
using AscendC::LocalTensor;
using AscendC::MmadParams;
using AscendC::PipeBarrier;
using AscendC::SetFlag;
using AscendC::TEventID;
using AscendC::TPosition;
using AscendC::WaitFlag;

namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum {

template <typename xType, typename yType, typename biasType>
class Fp4PairAccumCubeCompute {
    using L0DataType = typename AscendC::GetL0DataType<xType, true>::Type;

public:
    __aicore__ inline Fp4PairAccumCubeCompute() {}
    __aicore__ inline void Init(const Fp4PairAccumTiling& tiling, TPipe* pipe);
    __aicore__ inline void UpdateGlobalAddr(__gm__ xType* a, __gm__ xType* b, __gm__ fp8_e8m0_t* scaleA,
                                            __gm__ fp8_e8m0_t* scaleB, __gm__ biasType* bias, __gm__ yType* y);
    __aicore__ inline void Compute(const Fp4PairAccumOffsetParam& param);
    __aicore__ inline void End();

private:
    __aicore__ inline void CopyAPathGmToL1(uint64_t path, const Fp4PairAccumOffsetParam& param, uint64_t kOffset,
                                           uint64_t kReal);
    __aicore__ inline void CopyBGmToL1(const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal);
    __aicore__ inline void CopyScaleAPathGmToL1(uint64_t path, const Fp4PairAccumOffsetParam& param, uint64_t kOffset,
                                                uint64_t kReal);
    __aicore__ inline void CopyScaleBGmToL1(const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal);
    __aicore__ inline void CopyBiasGmToL1(const Fp4PairAccumOffsetParam& param);
    __aicore__ inline void LaunchPairAccum(const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal);
    __aicore__ inline void LoadAL1ToL0A(uint64_t realK, uint64_t l0aOffset, uint64_t l1KOffset, uint64_t mL0Size,
                                        uint64_t aL1Stride, uint64_t scaleAL1Stride,
                                        const LocalTensor<xType>& aL1,
                                        const LocalTensor<fp8_e8m0_t>& scaleAL1);
    __aicore__ inline void LoadBL1ToL0B(uint64_t realK, uint64_t l0bOffset, uint64_t l1KOffset, uint64_t nL0Size,
                                        uint64_t bL1Stride, uint64_t scaleBL1Stride,
                                        const LocalTensor<xType>& bL1,
                                        const LocalTensor<fp8_e8m0_t>& scaleBL1);
    __aicore__ inline void LoadBiasToBt(uint64_t nL0Size);
    __aicore__ inline void DoA0MmadCompute(bool firstAccum, uint64_t realK, uint64_t l0aOffset, uint64_t l0bOffset,
                                           uint64_t mL0Size, uint64_t nL0Size);
    __aicore__ inline void DoA0MmadComputeWithBias(uint64_t realK, uint64_t l0aOffset, uint64_t l0bOffset,
                                                   uint64_t mL0Size, uint64_t nL0Size);
    __aicore__ inline void DoA1MmadCompute(bool finalAccum, uint64_t realK, uint64_t l0aOffset, uint64_t l0bOffset,
                                           uint64_t mL0Size, uint64_t nL0Size);
    __aicore__ inline void FixL0CToGm(const Fp4PairAccumOffsetParam& param);

    TEventID eventIdMToMte1A_ = 3;
    TEventID eventIdMToMte1B_ = 4;
    TEventID eventIdMte1ToM_ = 3;

    GlobalTensor<xType> aGlobal_;
    GlobalTensor<xType> bGlobal_;
    GlobalTensor<fp8_e8m0_t> scaleAGlobal_;
    GlobalTensor<fp8_e8m0_t> scaleBGlobal_;
    GlobalTensor<biasType> biasGlobal_;
    GlobalTensor<yType> yGlobal_;

    LocalTensor<xType> a0L1_;
    LocalTensor<xType> a1L1_;
    LocalTensor<xType> bL1_;
    LocalTensor<fp8_e8m0_t> scaleA0L1_;
    LocalTensor<fp8_e8m0_t> scaleA1L1_;
    LocalTensor<fp8_e8m0_t> scaleBL1_;
    LocalTensor<biasType> biasL1_;

    LocalTensor<L0DataType> l0a_{TPosition::A2, 0, 64 * 1024 / sizeof(L0DataType)};
    LocalTensor<L0DataType> l0b_{TPosition::B2, 0, 64 * 1024 / sizeof(L0DataType)};
    LocalTensor<float> l0c_{TPosition::CO1, 0, FP4_PAIR_ACCUM_L1_M * FP4_PAIR_ACCUM_L1_N};
    LocalTensor<float> biasTable_{TPosition::C2, 0, 4 * 1024 / sizeof(float)};

    bool hasBias_ = false;
};

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::Init(
    const Fp4PairAccumTiling& tiling, TPipe* pipe)
{
    (void)pipe;
    hasBias_ = tiling.hasBias;

    uint64_t kL1Size = tiling.kL1Size == 0 ? FP4_PAIR_ACCUM_DEFAULT_K_L1 : tiling.kL1Size;
    uint64_t aElems = FP4_PAIR_ACCUM_L1_M * kL1Size;
    uint64_t bElems = FP4_PAIR_ACCUM_L1_N * kL1Size;
    uint64_t scaleK = Fp4PairAccumCeilDiv(kL1Size, static_cast<uint64_t>(MX_GROUPSIZE));
    uint64_t scaleAElems = FP4_PAIR_ACCUM_L1_M * scaleK;
    uint64_t scaleBElems = FP4_PAIR_ACCUM_L1_N * scaleK;
    uint64_t aBytes = PackedElemToBytes<xType>(aElems);
    uint64_t bBytes = PackedElemToBytes<xType>(bElems);
    uint64_t scaleABytes = scaleAElems * sizeof(fp8_e8m0_t);
    uint64_t scaleBBytes = scaleBElems * sizeof(fp8_e8m0_t);
    uint64_t biasBytes =
        Fp4PairAccumCeilAlign(FP4_PAIR_ACCUM_L1_N, static_cast<uint64_t>(BLOCK_CUBE)) * sizeof(biasType);

    uint64_t offsetBytes = 0;
    a0L1_ = LocalTensor<xType>(TPosition::TSCM, offsetBytes, BytesToL1Elements<xType>(aBytes));
    offsetBytes += aBytes;
    a1L1_ = LocalTensor<xType>(TPosition::TSCM, offsetBytes, BytesToL1Elements<xType>(aBytes));
    offsetBytes += aBytes;
    bL1_ = LocalTensor<xType>(TPosition::TSCM, offsetBytes, BytesToL1Elements<xType>(bBytes));
    offsetBytes += bBytes;
    scaleA0L1_ = LocalTensor<fp8_e8m0_t>(TPosition::TSCM, offsetBytes, scaleAElems);
    offsetBytes += scaleABytes;
    scaleA1L1_ = LocalTensor<fp8_e8m0_t>(TPosition::TSCM, offsetBytes, scaleAElems);
    offsetBytes += scaleABytes;
    scaleBL1_ = LocalTensor<fp8_e8m0_t>(TPosition::TSCM, offsetBytes, scaleBElems);
    offsetBytes += scaleBBytes;
    biasL1_ = LocalTensor<biasType>(TPosition::TSCM, offsetBytes,
                                    Fp4PairAccumCeilAlign(
                                        FP4_PAIR_ACCUM_L1_N, static_cast<uint64_t>(BLOCK_CUBE)));
    offsetBytes += hasBias_ ? biasBytes : 0;

#if defined(__CCE_KT_TEST__)
    ASCENDC_ASSERT(offsetBytes <= FP4_PAIR_ACCUM_L1_SIZE_BYTES, {
        KERNEL_LOG(KERNEL_ERROR, "fp4 pair accum L1 usage[%lu] exceeds 512KB.", offsetBytes);
    });
#endif

    SetFlag<HardEvent::M_MTE1>(eventIdMToMte1A_);
    SetFlag<HardEvent::M_MTE1>(eventIdMToMte1B_);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::UpdateGlobalAddr(
    __gm__ xType* a, __gm__ xType* b, __gm__ fp8_e8m0_t* scaleA, __gm__ fp8_e8m0_t* scaleB, __gm__ biasType* bias,
    __gm__ yType* y)
{
    aGlobal_.SetGlobalBuffer(a);
    bGlobal_.SetGlobalBuffer(b);
    scaleAGlobal_.SetGlobalBuffer(scaleA);
    scaleBGlobal_.SetGlobalBuffer(scaleB);
    if (bias != nullptr) {
        biasGlobal_.SetGlobalBuffer(bias);
    }
    yGlobal_.SetGlobalBuffer(y);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::CopyAPathGmToL1(
    uint64_t path, const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    uint64_t gmOffset = path * param.mSize * param.kSize + param.mOffset * param.kSize + kOffset;
    LocalTensor<xType> dst = (path == 0) ? a0L1_ : a1L1_;
    CopyGm2L1Direct2D(dst, aGlobal_[gmOffset], param.mL1Size, kReal, kReal, param.kSize);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::CopyBGmToL1(
    const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    uint64_t gmOffset = param.nOffset * param.kSize + kOffset;
    CopyGm2L1Direct2D(bL1_, bGlobal_[gmOffset], param.nL1Size, kReal, kReal, param.kSize);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::CopyScaleAPathGmToL1(
    uint64_t path, const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    uint64_t scaleKOffset = kOffset / MX_GROUPSIZE;
    uint64_t scaleRealK = Fp4PairAccumCeilDiv(kReal, static_cast<uint64_t>(MX_GROUPSIZE));
    uint64_t gmOffset = path * param.mSize * param.scaleKSize + param.mOffset * param.scaleKSize + scaleKOffset;
    LocalTensor<fp8_e8m0_t> dst = (path == 0) ? scaleA0L1_ : scaleA1L1_;
    CopyGm2L1Direct2D(dst, scaleAGlobal_[gmOffset], param.mL1Size, scaleRealK, scaleRealK, param.scaleKSize);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::CopyScaleBGmToL1(
    const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    uint64_t scaleKOffset = kOffset / MX_GROUPSIZE;
    uint64_t scaleRealK = Fp4PairAccumCeilDiv(kReal, static_cast<uint64_t>(MX_GROUPSIZE));
    uint64_t gmOffset = param.nOffset * param.scaleKSize + scaleKOffset;
    CopyGm2L1Direct2D(scaleBL1_, scaleBGlobal_[gmOffset], param.nL1Size, scaleRealK, scaleRealK, param.scaleKSize);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::CopyBiasGmToL1(
    const Fp4PairAccumOffsetParam& param)
{
    if (!hasBias_) {
        return;
    }
    AscendC::DataCopy(biasL1_, biasGlobal_[param.nOffset],
                      Fp4PairAccumCeilAlign(param.nL1Size, static_cast<uint64_t>(BLOCK_CUBE)));
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::LoadAL1ToL0A(
    uint64_t realK, uint64_t l0aOffset, uint64_t l1KOffset, uint64_t mL0Size, uint64_t aL1Stride,
    uint64_t scaleAL1Stride, const LocalTensor<xType>& aL1, const LocalTensor<fp8_e8m0_t>& scaleAL1)
{
    LoadData2DParamsV2 loadParams;
    loadParams.mStartPosition = 0;
    loadParams.kStartPosition = Fp4PairAccumCeilDiv(PackedElemToBytes<xType>(l1KOffset), static_cast<uint64_t>(32));
    loadParams.mStep = Fp4PairAccumCeilDiv(mL0Size, static_cast<uint64_t>(BLOCK_CUBE));
    loadParams.kStep = Fp4PairAccumCeilDiv(PackedElemToBytes<xType>(realK), static_cast<uint64_t>(32));
    loadParams.srcStride = Fp4PairAccumCeilDiv(PackedElemToBytes<xType>(aL1Stride), static_cast<uint64_t>(512));
    loadParams.dstStride = loadParams.srcStride;

    LoadData2DMxParams mxParams;
    mxParams.xStartPosition = 0;
    mxParams.yStartPosition = l1KOffset / MX_GROUPSIZE;
    mxParams.xStep = Fp4PairAccumCeilDiv(mL0Size, static_cast<uint64_t>(BLOCK_CUBE));
    mxParams.yStep = Fp4PairAccumCeilDiv(realK, static_cast<uint64_t>(MX_GROUPSIZE));
    mxParams.srcStride = scaleAL1Stride;
    mxParams.dstStride = mxParams.yStep;

    AscendC::LoadData(l0a_[l0aOffset], aL1, scaleAL1, loadParams, mxParams);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::LoadBL1ToL0B(
    uint64_t realK, uint64_t l0bOffset, uint64_t l1KOffset, uint64_t nL0Size, uint64_t bL1Stride,
    uint64_t scaleBL1Stride, const LocalTensor<xType>& bL1, const LocalTensor<fp8_e8m0_t>& scaleBL1)
{
    LoadData2DParamsV2 loadParams;
    loadParams.mStartPosition = 0;
    loadParams.kStartPosition = Fp4PairAccumCeilDiv(PackedElemToBytes<xType>(l1KOffset), static_cast<uint64_t>(32));
    loadParams.mStep = Fp4PairAccumCeilDiv(nL0Size, static_cast<uint64_t>(BLOCK_CUBE));
    loadParams.kStep = Fp4PairAccumCeilDiv(PackedElemToBytes<xType>(realK), static_cast<uint64_t>(32));
    loadParams.srcStride = Fp4PairAccumCeilDiv(PackedElemToBytes<xType>(bL1Stride), static_cast<uint64_t>(512));
    loadParams.dstStride = loadParams.srcStride;

    LoadData2DMxParams mxParams;
    mxParams.xStartPosition = 0;
    mxParams.yStartPosition = l1KOffset / MX_GROUPSIZE;
    mxParams.xStep = Fp4PairAccumCeilDiv(nL0Size, static_cast<uint64_t>(BLOCK_CUBE));
    mxParams.yStep = Fp4PairAccumCeilDiv(realK, static_cast<uint64_t>(MX_GROUPSIZE));
    mxParams.srcStride = scaleBL1Stride;
    mxParams.dstStride = mxParams.yStep;

    AscendC::LoadData(l0b_[l0bOffset], bL1, scaleBL1, loadParams, mxParams);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::LoadBiasToBt(
    uint64_t nL0Size)
{
    AscendC::DataCopy(biasTable_[FP4_PAIR_ACCUM_BIAS_TABLE_OFFSET_B32], biasL1_,
                      {1, static_cast<uint16_t>(
                              Fp4PairAccumCeilDiv(nL0Size * sizeof(float), static_cast<uint64_t>(64))),
                       0, 0});
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::DoA0MmadCompute(
    bool firstAccum, uint64_t realK, uint64_t l0aOffset, uint64_t l0bOffset, uint64_t mL0Size, uint64_t nL0Size)
{
    MmadParams mmParams;
    mmParams.m = mL0Size;
    mmParams.n = nL0Size;
    mmParams.k = realK;
    mmParams.disableGemv = true;
    mmParams.cmatrixSource = false;
    mmParams.cmatrixInitVal = firstAccum;
    mmParams.unitFlag = FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE;

    SetFlag<HardEvent::MTE1_M>(eventIdMte1ToM_);
    WaitFlag<HardEvent::MTE1_M>(eventIdMte1ToM_);
    AscendC::Mmad(l0c_, l0a_[l0aOffset], l0b_[l0bOffset], mmParams);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::DoA0MmadComputeWithBias(
    uint64_t realK, uint64_t l0aOffset, uint64_t l0bOffset, uint64_t mL0Size, uint64_t nL0Size)
{
    MmadParams mmParams;
    mmParams.m = mL0Size;
    mmParams.n = nL0Size;
    mmParams.k = realK;
    mmParams.disableGemv = true;
    mmParams.cmatrixSource = false;
    mmParams.cmatrixInitVal = false;
    mmParams.unitFlag = FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE;

    LoadBiasToBt(nL0Size);
    SetFlag<HardEvent::MTE1_M>(eventIdMte1ToM_);
    WaitFlag<HardEvent::MTE1_M>(eventIdMte1ToM_);
    AscendC::Mmad(l0c_, l0a_[l0aOffset], l0b_[l0bOffset],
                  biasTable_[FP4_PAIR_ACCUM_BIAS_TABLE_OFFSET_B32], mmParams);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::DoA1MmadCompute(
    bool finalAccum, uint64_t realK, uint64_t l0aOffset, uint64_t l0bOffset, uint64_t mL0Size, uint64_t nL0Size)
{
    MmadParams mmParams;
    mmParams.m = mL0Size;
    mmParams.n = nL0Size;
    mmParams.k = realK;
    mmParams.disableGemv = true;
    mmParams.cmatrixSource = false;
    mmParams.cmatrixInitVal = false;
    mmParams.unitFlag = finalAccum ? FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE_AUTO_CLOSE : FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE;

    SetFlag<HardEvent::MTE1_M>(eventIdMte1ToM_);
    WaitFlag<HardEvent::MTE1_M>(eventIdMte1ToM_);
    AscendC::Mmad(l0c_, l0a_[l0aOffset], l0b_[l0bOffset], mmParams);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::LaunchPairAccum(
    const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    uint64_t scaleL1Stride = Fp4PairAccumCeilDiv(kReal, static_cast<uint64_t>(MX_GROUPSIZE));
    for (uint64_t l1KOffset = 0; l1KOffset < kReal; l1KOffset += FP4_PAIR_ACCUM_L0_K) {
        uint64_t realL0K =
            (l1KOffset + FP4_PAIR_ACCUM_L0_K) > kReal ? kReal - l1KOffset : FP4_PAIR_ACCUM_L0_K;
        WaitFlag<HardEvent::M_MTE1>(eventIdMToMte1B_);
        LoadBL1ToL0B(realL0K, FP4_PAIR_ACCUM_L0B_OFFSET_B8, l1KOffset, param.nL1Size, kReal, scaleL1Stride, bL1_,
                     scaleBL1_);

        WaitFlag<HardEvent::M_MTE1>(eventIdMToMte1A_);
        LoadAL1ToL0A(realL0K, FP4_PAIR_ACCUM_L0A_A0_OFFSET_B8, l1KOffset, param.mL1Size, kReal, scaleL1Stride,
                     a0L1_, scaleA0L1_);
        LoadAL1ToL0A(realL0K, FP4_PAIR_ACCUM_L0A_A1_OFFSET_B8, l1KOffset, param.mL1Size, kReal, scaleL1Stride,
                     a1L1_, scaleA1L1_);

        bool firstAccum = (kOffset == 0) && (l1KOffset == 0);
        if (hasBias_ && firstAccum) {
            DoA0MmadComputeWithBias(realL0K, FP4_PAIR_ACCUM_L0A_A0_OFFSET_B8, FP4_PAIR_ACCUM_L0B_OFFSET_B8,
                                    param.mL1Size, param.nL1Size);
        } else {
            DoA0MmadCompute(firstAccum, realL0K, FP4_PAIR_ACCUM_L0A_A0_OFFSET_B8, FP4_PAIR_ACCUM_L0B_OFFSET_B8,
                            param.mL1Size, param.nL1Size);
        }
        bool finalAccum = (kOffset + kReal >= param.kSize) && (l1KOffset + realL0K >= kReal);
        DoA1MmadCompute(finalAccum, realL0K, FP4_PAIR_ACCUM_L0A_A1_OFFSET_B8, FP4_PAIR_ACCUM_L0B_OFFSET_B8,
                        param.mL1Size, param.nL1Size);
        SetFlag<HardEvent::M_MTE1>(eventIdMToMte1A_);
        SetFlag<HardEvent::M_MTE1>(eventIdMToMte1B_);
    }
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::FixL0CToGm(
    const Fp4PairAccumOffsetParam& param)
{
    constexpr uint64_t FP32_64_AS_UINT64 = 0x42800000;

    uint64_t outOffset = param.mOffset * param.nSize + param.nOffset;
    FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fixParams;
    fixParams.mSize = param.mL1Size;
    fixParams.nSize = param.nL1Size;
    fixParams.srcStride = Fp4PairAccumCeilAlign(param.mL1Size, static_cast<uint64_t>(BLOCK_CUBE));
    fixParams.dstStride = param.nSize;
    if constexpr (IsSameType<yType, bfloat16_t>::value) {
        fixParams.quantPre = QuantMode_t::QF322BF16_PRE;
    } else {
        fixParams.quantPre = QuantMode_t::QF322F16_PRE;
    }
    fixParams.deqScalar = FP32_64_AS_UINT64;
    fixParams.unitFlag = FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE_AUTO_CLOSE;
    fixParams.params.ndNum = 1;
    AscendC::Fixpipe<yType, float, AscendC::CFG_ROW_MAJOR>(yGlobal_[outOffset], l0c_, fixParams);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::Compute(
    const Fp4PairAccumOffsetParam& param)
{
    if (hasBias_) {
        CopyBiasGmToL1(param);
    }

    for (uint64_t kOffset = 0; kOffset < param.kSize; kOffset += param.kL1Size) {
        uint64_t kReal = (kOffset + param.kL1Size) > param.kSize ? param.kSize - kOffset : param.kL1Size;

        CopyAPathGmToL1(0, param, kOffset, kReal);
        CopyAPathGmToL1(1, param, kOffset, kReal);
        CopyBGmToL1(param, kOffset, kReal);
        CopyScaleAPathGmToL1(0, param, kOffset, kReal);
        CopyScaleAPathGmToL1(1, param, kOffset, kReal);
        CopyScaleBGmToL1(param, kOffset, kReal);
        PipeBarrier<PIPE_MTE2>();
        LaunchPairAccum(param, kOffset, kReal);
    }

    FixL0CToGm(param);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType>::End()
{
    WaitFlag<HardEvent::M_MTE1>(eventIdMToMte1A_);
    WaitFlag<HardEvent::M_MTE1>(eventIdMToMte1B_);
}

} // namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum
