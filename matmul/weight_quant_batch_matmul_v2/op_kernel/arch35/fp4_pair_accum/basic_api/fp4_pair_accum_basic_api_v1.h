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
 * \file fp4_pair_accum_basic_api_v1.h
 * \brief Initial L1/L0 runner for FP4 E1M2 pair-accum matmul.
 */
#pragma once

#include "../fp4_pair_accum_config.h"

using AscendC::FixpipeParamsC310;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LoadData2DMxParams;
using AscendC::LoadData2DParamsV2;
using AscendC::LocalTensor;
using AscendC::MmadParams;
using AscendC::SetFlag;
using AscendC::TEventID;
using AscendC::TPosition;
using AscendC::WaitFlag;

namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum {

template <typename xType, typename yType, typename biasType>
class Fp4PairAccumBasicApiV1 {
    using L0DataType = typename AscendC::GetL0DataType<xType, true>::Type;

public:
    __aicore__ inline Fp4PairAccumBasicApiV1() {}
    __aicore__ inline void Init();
    __aicore__ inline void Iterate(const LocalTensor<xType>& a0L1, const LocalTensor<xType>& a1L1,
                                   const LocalTensor<xType>& bL1, const LocalTensor<fp8_e8m0_t>& scaleA0L1,
                                   const LocalTensor<fp8_e8m0_t>& scaleA1L1,
                                   const LocalTensor<fp8_e8m0_t>& scaleBL1,
                                   const LocalTensor<biasType>& biasL1, const Fp4PairAccumApiParams& params);
    __aicore__ inline void GetTensorC(uint64_t mL0Size, uint64_t nL0Size, uint64_t nDstSize,
                                      const GlobalTensor<yType>& yGm);
    __aicore__ inline void End();

private:
    __aicore__ inline void LoadAL1ToL0A(uint64_t realK, uint64_t loopId, uint64_t l1KOffset,
                                        const LocalTensor<xType>& aL1,
                                        const LocalTensor<fp8_e8m0_t>& scaleAL1,
                                        const Fp4PairAccumApiParams& params);
    __aicore__ inline void LoadBL1ToL0B(uint64_t realK, uint64_t loopId, uint64_t l1KOffset,
                                        const LocalTensor<xType>& bL1,
                                        const LocalTensor<fp8_e8m0_t>& scaleBL1,
                                        const Fp4PairAccumApiParams& params);
    __aicore__ inline void LoadBiasToBt(uint64_t nL0Size, uint64_t loopId, const LocalTensor<biasType>& biasL1);
    __aicore__ inline void MmadPath(bool firstAccum, bool finalAccum, bool useBias, uint64_t realK, uint64_t loopId,
                                    const Fp4PairAccumApiParams& params);

    TEventID eventIdMToMte1_ = 3;
    TEventID eventIdMte1ToM_ = 3;
    uint64_t l0LoopIdx_ = 0;

    LocalTensor<L0DataType> l0a_{TPosition::A2, 0, 64 * 1024 / sizeof(L0DataType)};
    LocalTensor<L0DataType> l0b_{TPosition::B2, 0, 64 * 1024 / sizeof(L0DataType)};
    LocalTensor<float> l0c_{TPosition::CO1, 0, FP4_PAIR_ACCUM_L1_M * FP4_PAIR_ACCUM_L1_N};
    LocalTensor<float> biasTable_{TPosition::C2, 0, 4 * 1024 / sizeof(float)};
};

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumBasicApiV1<xType, yType, biasType>::Init()
{
    for (uint64_t i = 0; i < FP4_PAIR_ACCUM_L0_BUFFER_NUM; ++i) {
        SetFlag<HardEvent::M_MTE1>(eventIdMToMte1_ + i);
    }
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumBasicApiV1<xType, yType, biasType>::LoadAL1ToL0A(
    uint64_t realK, uint64_t loopId, uint64_t l1KOffset, const LocalTensor<xType>& aL1,
    const LocalTensor<fp8_e8m0_t>& scaleAL1, const Fp4PairAccumApiParams& params)
{
    LoadData2DParamsV2 loadParams;
    loadParams.mStartPosition = 0;
    loadParams.kStartPosition = CeilDiv(PackedElemToBytes<xType>(l1KOffset), static_cast<uint64_t>(32));
    loadParams.mStep = CeilDiv(params.l0MSize, static_cast<uint64_t>(BLOCK_CUBE));
    loadParams.kStep = CeilDiv(PackedElemToBytes<xType>(realK), static_cast<uint64_t>(32));
    loadParams.srcStride = CeilDiv(PackedElemToBytes<xType>(params.aL1Stride), static_cast<uint64_t>(512));
    loadParams.dstStride = loadParams.srcStride;

    LoadData2DMxParams mxParams;
    mxParams.xStartPosition = 0;
    mxParams.yStartPosition = l1KOffset / MX_GROUPSIZE;
    mxParams.xStep = CeilDiv(params.l0MSize, static_cast<uint64_t>(BLOCK_CUBE));
    mxParams.yStep = CeilDiv(realK, static_cast<uint64_t>(MX_GROUPSIZE));
    mxParams.srcStride = params.scaleAL1Stride;
    mxParams.dstStride = mxParams.yStep;

    AscendC::LoadData(l0a_[loopId * FP4_PAIR_ACCUM_L0_OFFSET_B8], aL1, scaleAL1, loadParams, mxParams);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumBasicApiV1<xType, yType, biasType>::LoadBL1ToL0B(
    uint64_t realK, uint64_t loopId, uint64_t l1KOffset, const LocalTensor<xType>& bL1,
    const LocalTensor<fp8_e8m0_t>& scaleBL1, const Fp4PairAccumApiParams& params)
{
    LoadData2DParamsV2 loadParams;
    loadParams.mStartPosition = 0;
    loadParams.kStartPosition = CeilDiv(PackedElemToBytes<xType>(l1KOffset), static_cast<uint64_t>(32));
    loadParams.mStep = CeilDiv(params.l0NSize, static_cast<uint64_t>(BLOCK_CUBE));
    loadParams.kStep = CeilDiv(PackedElemToBytes<xType>(realK), static_cast<uint64_t>(32));
    loadParams.srcStride = CeilDiv(PackedElemToBytes<xType>(params.bL1Stride), static_cast<uint64_t>(512));
    loadParams.dstStride = loadParams.srcStride;

    LoadData2DMxParams mxParams;
    mxParams.xStartPosition = 0;
    mxParams.yStartPosition = l1KOffset / MX_GROUPSIZE;
    mxParams.xStep = CeilDiv(params.l0NSize, static_cast<uint64_t>(BLOCK_CUBE));
    mxParams.yStep = CeilDiv(realK, static_cast<uint64_t>(MX_GROUPSIZE));
    mxParams.srcStride = params.scaleBL1Stride;
    mxParams.dstStride = mxParams.yStep;

    AscendC::LoadData(l0b_[loopId * FP4_PAIR_ACCUM_L0_OFFSET_B8], bL1, scaleBL1, loadParams, mxParams);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumBasicApiV1<xType, yType, biasType>::LoadBiasToBt(
    uint64_t nL0Size, uint64_t loopId, const LocalTensor<biasType>& biasL1)
{
    AscendC::DataCopy(biasTable_[loopId * FP4_PAIR_ACCUM_BIAS_TABLE_OFFSET_B32], biasL1,
                      {1, static_cast<uint16_t>(CeilDiv(nL0Size * sizeof(float), static_cast<uint64_t>(64))), 0, 0});
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumBasicApiV1<xType, yType, biasType>::MmadPath(
    bool firstAccum, bool finalAccum, bool useBias, uint64_t realK, uint64_t loopId,
    const Fp4PairAccumApiParams& params)
{
    MmadParams mmParams;
    mmParams.m = params.l0MSize;
    mmParams.n = params.l0NSize;
    mmParams.k = realK;
    mmParams.disableGemv = true;
    mmParams.cmatrixSource = false;
    mmParams.cmatrixInitVal = firstAccum && !useBias;
    mmParams.unitFlag = finalAccum ? FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE_AUTO_CLOSE : FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE;

    SetFlag<HardEvent::MTE1_M>(eventIdMte1ToM_);
    WaitFlag<HardEvent::MTE1_M>(eventIdMte1ToM_);
    if (useBias) {
        AscendC::Mmad(l0c_, l0a_[loopId * FP4_PAIR_ACCUM_L0_OFFSET_B8],
                      l0b_[loopId * FP4_PAIR_ACCUM_L0_OFFSET_B8],
                      biasTable_[loopId * FP4_PAIR_ACCUM_BIAS_TABLE_OFFSET_B32], mmParams);
    } else {
        AscendC::Mmad(l0c_, l0a_[loopId * FP4_PAIR_ACCUM_L0_OFFSET_B8],
                      l0b_[loopId * FP4_PAIR_ACCUM_L0_OFFSET_B8], mmParams);
    }
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumBasicApiV1<xType, yType, biasType>::Iterate(
    const LocalTensor<xType>& a0L1, const LocalTensor<xType>& a1L1, const LocalTensor<xType>& bL1,
    const LocalTensor<fp8_e8m0_t>& scaleA0L1, const LocalTensor<fp8_e8m0_t>& scaleA1L1,
    const LocalTensor<fp8_e8m0_t>& scaleBL1, const LocalTensor<biasType>& biasL1,
    const Fp4PairAccumApiParams& params)
{
    for (uint64_t l1KOffset = 0; l1KOffset < params.l1KSize; l1KOffset += params.l0KSize) {
        uint64_t realK = (l1KOffset + params.l0KSize) > params.l1KSize ? params.l1KSize - l1KOffset : params.l0KSize;
        uint64_t loopId = l0LoopIdx_ & 1;

        WaitFlag<HardEvent::M_MTE1>(eventIdMToMte1_ + loopId);
        LoadBL1ToL0B(realK, loopId, l1KOffset, bL1, scaleBL1, params);

        LoadAL1ToL0A(realK, loopId, l1KOffset, a0L1, scaleA0L1, params);
        bool firstAccum = params.isFirstGmK && l1KOffset == 0;
        bool useBias = params.isBias && firstAccum;
        if (useBias) {
            LoadBiasToBt(params.l0NSize, loopId, biasL1);
        }
        MmadPath(firstAccum, false, useBias, realK, loopId, params);

        LoadAL1ToL0A(realK, loopId, l1KOffset, a1L1, scaleA1L1, params);
        bool finalAccum = params.isLastGmK && (l1KOffset + realK >= params.l1KSize);
        MmadPath(false, finalAccum, false, realK, loopId, params);

        SetFlag<HardEvent::M_MTE1>(eventIdMToMte1_ + loopId);
        ++l0LoopIdx_;
    }
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumBasicApiV1<xType, yType, biasType>::GetTensorC(
    uint64_t mL0Size, uint64_t nL0Size, uint64_t nDstSize, const GlobalTensor<yType>& yGm)
{
    constexpr uint64_t FP32_64_AS_UINT64 = 0x42800000;

    FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fixParams;
    fixParams.mSize = mL0Size;
    fixParams.nSize = nL0Size;
    fixParams.srcStride = CeilAlign(mL0Size, static_cast<uint64_t>(BLOCK_CUBE));
    fixParams.dstStride = nDstSize;
    if constexpr (IsSameType<yType, bfloat16_t>::value) {
        fixParams.quantPre = QuantMode_t::QF322BF16_PRE;
    } else {
        fixParams.quantPre = QuantMode_t::QF322F16_PRE;
    }
    fixParams.deqScalar = FP32_64_AS_UINT64;
    fixParams.unitFlag = FP4_PAIR_ACCUM_UNIT_FLAG_ENABLE_AUTO_CLOSE;
    fixParams.params.ndNum = 1;
    AscendC::Fixpipe<yType, float, AscendC::CFG_ROW_MAJOR>(yGm, l0c_, fixParams);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void Fp4PairAccumBasicApiV1<xType, yType, biasType>::End()
{
    for (uint64_t i = 0; i < FP4_PAIR_ACCUM_L0_BUFFER_NUM; ++i) {
        WaitFlag<HardEvent::M_MTE1>(eventIdMToMte1_ + i);
    }
}

} // namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum
