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

#include "basic_api/fp4_pair_accum_basic_api_v1.h"

using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::PipeBarrier;
using AscendC::TPosition;

namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum {

template <typename xType, typename yType, typename biasType,
          typename BasicApi = Fp4PairAccumBasicApiV1<xType, yType, biasType>>
class Fp4PairAccumCubeCompute {
public:
    __aicore__ inline Fp4PairAccumCubeCompute() {}
    __aicore__ inline void Init(const Fp4PairAccumTiling* tiling, TPipe* pipe);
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
    __aicore__ inline void GetTensorC(const Fp4PairAccumOffsetParam& param);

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

    BasicApi basicApi_;
    bool hasBias_ = false;
};

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::Init(
    const Fp4PairAccumTiling* tiling, TPipe* pipe)
{
    (void)pipe;
    hasBias_ = tiling->hasBias;

    uint64_t kL1Size = tiling->kL1Size == 0 ? FP4_PAIR_ACCUM_DEFAULT_K_L1 : tiling->kL1Size;
    uint64_t aElems = FP4_PAIR_ACCUM_L1_M * kL1Size;
    uint64_t bElems = FP4_PAIR_ACCUM_L1_N * kL1Size;
    uint64_t scaleK = CeilDiv(kL1Size, static_cast<uint64_t>(MX_GROUPSIZE));
    uint64_t scaleAElems = FP4_PAIR_ACCUM_L1_M * scaleK;
    uint64_t scaleBElems = FP4_PAIR_ACCUM_L1_N * scaleK;
    uint64_t aBytes = PackedElemToBytes<xType>(aElems);
    uint64_t bBytes = PackedElemToBytes<xType>(bElems);
    uint64_t scaleABytes = scaleAElems * sizeof(fp8_e8m0_t);
    uint64_t scaleBBytes = scaleBElems * sizeof(fp8_e8m0_t);
    uint64_t biasBytes = CeilAlign(FP4_PAIR_ACCUM_L1_N, static_cast<uint64_t>(BLOCK_CUBE)) * sizeof(biasType);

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
                                    CeilAlign(FP4_PAIR_ACCUM_L1_N, static_cast<uint64_t>(BLOCK_CUBE)));
    offsetBytes += hasBias_ ? biasBytes : 0;

#if defined(__CCE_KT_TEST__)
    ASCENDC_ASSERT(offsetBytes <= FP4_PAIR_ACCUM_L1_SIZE_BYTES, {
        KERNEL_LOG(KERNEL_ERROR, "fp4 pair accum L1 usage[%lu] exceeds 512KB.", offsetBytes);
    });
#endif
    basicApi_.Init();
}

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::UpdateGlobalAddr(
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

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::CopyAPathGmToL1(
    uint64_t path, const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    uint64_t gmOffset = path * param.mSize * param.kSize + param.mOffset * param.kSize + kOffset;
    LocalTensor<xType> dst = (path == 0) ? a0L1_ : a1L1_;
    CopyGm2L1Direct2D(dst, aGlobal_[gmOffset], param.mL1Size, kReal, kReal, param.kSize);
}

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::CopyBGmToL1(
    const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    uint64_t gmOffset = param.nOffset * param.kSize + kOffset;
    CopyGm2L1Direct2D(bL1_, bGlobal_[gmOffset], param.nL1Size, kReal, kReal, param.kSize);
}

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::CopyScaleAPathGmToL1(
    uint64_t path, const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    uint64_t scaleKOffset = kOffset / MX_GROUPSIZE;
    uint64_t scaleRealK = CeilDiv(kReal, static_cast<uint64_t>(MX_GROUPSIZE));
    uint64_t gmOffset = path * param.mSize * param.scaleKSize + param.mOffset * param.scaleKSize + scaleKOffset;
    LocalTensor<fp8_e8m0_t> dst = (path == 0) ? scaleA0L1_ : scaleA1L1_;
    CopyGm2L1Direct2D(dst, scaleAGlobal_[gmOffset], param.mL1Size, scaleRealK, scaleRealK, param.scaleKSize);
}

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::CopyScaleBGmToL1(
    const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    uint64_t scaleKOffset = kOffset / MX_GROUPSIZE;
    uint64_t scaleRealK = CeilDiv(kReal, static_cast<uint64_t>(MX_GROUPSIZE));
    uint64_t gmOffset = param.nOffset * param.scaleKSize + scaleKOffset;
    CopyGm2L1Direct2D(scaleBL1_, scaleBGlobal_[gmOffset], param.nL1Size, scaleRealK, scaleRealK, param.scaleKSize);
}

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::CopyBiasGmToL1(
    const Fp4PairAccumOffsetParam& param)
{
    if (!hasBias_) {
        return;
    }
    AscendC::DataCopy(biasL1_, biasGlobal_[param.nOffset],
                      CeilAlign(param.nL1Size, static_cast<uint64_t>(BLOCK_CUBE)));
}

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::LaunchPairAccum(
    const Fp4PairAccumOffsetParam& param, uint64_t kOffset, uint64_t kReal)
{
    Fp4PairAccumApiParams apiParams;
    apiParams.isBias = hasBias_;
    apiParams.isFirstGmK = (kOffset == 0);
    apiParams.isLastGmK = (kOffset + kReal >= param.kSize);
    apiParams.l0MSize = param.mL1Size;
    apiParams.l0NSize = param.nL1Size;
    apiParams.l1KSize = kReal;
    apiParams.l0KSize = FP4_PAIR_ACCUM_L0_K;
    apiParams.aL1Stride = kReal;
    apiParams.bL1Stride = kReal;
    apiParams.scaleAL1Stride = CeilDiv(kReal, static_cast<uint64_t>(MX_GROUPSIZE));
    apiParams.scaleBL1Stride = apiParams.scaleAL1Stride;

    basicApi_.Iterate(a0L1_, a1L1_, bL1_, scaleA0L1_, scaleA1L1_, scaleBL1_, biasL1_, apiParams);
}

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::GetTensorC(
    const Fp4PairAccumOffsetParam& param)
{
    uint64_t outOffset = param.mOffset * param.nSize + param.nOffset;
    basicApi_.GetTensorC(param.mL1Size, param.nL1Size, param.nSize, yGlobal_[outOffset]);
}

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::Compute(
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

    GetTensorC(param);
}

template <typename xType, typename yType, typename biasType, typename BasicApi>
__aicore__ inline void Fp4PairAccumCubeCompute<xType, yType, biasType, BasicApi>::End()
{
    basicApi_.End();
}

} // namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum
