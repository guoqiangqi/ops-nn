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
 * \file sort_lib_vf.h
 * \brief SIMD VF micro-operations for radix sort (histogram, scatter, lookback, twiddle).
 *
 * \internal  Do not include directly — used internally by sort_lib_core.h.
 */

#ifndef SORT_LIB_VF_H
#define SORT_LIB_VF_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "sort_lib_util.h"
#include "sort_lib_constants.h"

namespace RadixSortSimdNs {

using namespace AscendC;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;

// ── Twiddle ──

template <typename KeyT, bool isDescend>
__simd_callee__ __aicore__ inline void Twiddle(uint16_t repeatTime, uint32_t vfLen, uint32_t inputNum,
                                               RegTensor<KeyT>& xorReg, __local_mem__ KeyT* xValuePtr,
                                               __local_mem__ KeyT* uXValuePtr)
{
    MicroAPI::MaskReg xorMask;
    MicroAPI::RegTensor<KeyT> inputReg;
    MicroAPI::RegTensor<KeyT> vnotReg;
    MicroAPI::RegTensor<KeyT> xorResult;
    for (uint16_t i = 0; i < repeatTime; i++) {
        xorMask = MicroAPI::UpdateMask<KeyT>(inputNum);
        MicroAPI::LoadAlign<KeyT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(inputReg, xValuePtr, vfLen);
        MicroAPI::Xor(xorResult, inputReg, xorReg, xorMask);
        if constexpr (!isDescend) {
            MicroAPI::StoreAlign<KeyT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(uXValuePtr, xorResult, vfLen, xorMask);
        } else {
            MicroAPI::Not(vnotReg, xorResult, xorMask);
            MicroAPI::StoreAlign<KeyT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(uXValuePtr, vnotReg, vfLen, xorMask);
        }
    }
}

template <typename KeyT, bool isDescend, uint32_t VF_LEN>
__simd_vf__ __aicore__ inline void TwiddleSignedVf(__ubuf__ KeyT* src, __ubuf__ KeyT* dst, uint16_t rpt, uint32_t n)
{
    constexpr KeyT xorVal = static_cast<KeyT>(static_cast<KeyT>(1) << (sizeof(KeyT) * 8 - 1));
    MicroAPI::RegTensor<KeyT> xorValue;
    MicroAPI::MaskReg mask = MicroAPI::CreateMask<KeyT>();
    MicroAPI::Duplicate(xorValue, xorVal, mask);
    Twiddle<KeyT, isDescend>(rpt, VF_LEN, n, xorValue, src, dst);
}

template <typename ValT, typename KeyT, bool isDescend>
__aicore__ inline void TwiddleInSignedInt(LocalTensor<ValT> inputX, LocalTensor<KeyT> uInputX, uint32_t numTileData)
{
    constexpr uint32_t vfLen = 256 / sizeof(KeyT);
    uint16_t repeatTime = AscendC::CeilDivision(numTileData, vfLen);
    asc_vf_call<TwiddleSignedVf<KeyT, isDescend, vfLen>>((__ubuf__ KeyT*)inputX.GetPhyAddr(),
                                                         (__ubuf__ KeyT*)uInputX.GetPhyAddr(), repeatTime, numTileData);
}

template <typename T, bool isDescend, uint32_t VF_LEN>
__simd_vf__ __aicore__ inline void TwiddleFpVf(__ubuf__ T* src, __ubuf__ T* dst, uint16_t rpt, uint32_t n, T lowestKey,
                                               T xorVal, T minusZero)
{
    MicroAPI::RegTensor<T> inputReg, vnotReg;
    MicroAPI::RegTensor<T> xorMaskReg, vandMask;
    MicroAPI::RegTensor<T> twiddledZeroReg;
    MicroAPI::MaskReg mask = MicroAPI::CreateMask<T>();
    MicroAPI::MaskReg xorMask;
    MicroAPI::Duplicate(xorMaskReg, lowestKey, mask);
    MicroAPI::Duplicate(vandMask, xorVal, mask);
    MicroAPI::Duplicate(twiddledZeroReg, minusZero, mask);

    for (uint16_t i = 0; i < rpt; i++) {
        xorMask = MicroAPI::UpdateMask<T>(n);
        MicroAPI::LoadAlign<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(inputReg, src, VF_LEN);
        MicroAPI::RegTensor<T> andValueOne;
        MicroAPI::And(andValueOne, inputReg, vandMask, mask);
        MicroAPI::MaskReg cmpValueOne;
        MicroAPI::CompareScalar<T, CMPMODE::NE>(cmpValueOne, andValueOne, 0, mask);
        MicroAPI::RegTensor<T> finalMaskOne;
        MicroAPI::Select(finalMaskOne, xorMaskReg, vandMask, cmpValueOne);
        MicroAPI::RegTensor<T> xorVector;
        MicroAPI::Xor(xorVector, inputReg, finalMaskOne, mask);
        MicroAPI::MaskReg minusZeroMask;
        MicroAPI::CompareScalar<T, CMPMODE::EQ>(minusZeroMask, xorVector, minusZero, mask);
        MicroAPI::RegTensor<T> resultReg;
        MicroAPI::Select(resultReg, twiddledZeroReg, xorVector, minusZeroMask);

        if constexpr (!isDescend) {
            MicroAPI::LoadAlign<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dst, resultReg, VF_LEN, xorMask);
        } else {
            MicroAPI::Not(vnotReg, resultReg, xorMask);
            MicroAPI::LoadAlign<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dst, vnotReg, VF_LEN, xorMask);
        }
    }
}

template <typename ValT, typename KeyT, bool isDescend, typename T>
__aicore__ inline void TwiddleInFp(LocalTensor<ValT> inputX, LocalTensor<KeyT> uintInputX, uint32_t numTileData,
                                   T lowestKey, T xorValue, T minusZero)
{
    constexpr uint32_t vfLen = 256 / sizeof(T);
    uint16_t repeatTime = AscendC::CeilDivision(numTileData, vfLen);
    asc_vf_call<TwiddleFpVf<T, isDescend, vfLen>>((__ubuf__ T*)inputX.GetPhyAddr(),
                                                  (__ubuf__ T*)uintInputX.GetPhyAddr(), repeatTime, numTileData,
                                                  lowestKey, xorValue, minusZero);
}

template <typename KeyT, uint32_t VF_LEN>
__simd_vf__ __aicore__ inline void ReverseInputVf(__ubuf__ KeyT* src, __ubuf__ KeyT* dst, uint16_t rpt, uint32_t n)
{
    MicroAPI::RegTensor<KeyT> inputVectorOne;
    MicroAPI::RegTensor<KeyT> vnotVectorZero;
    MicroAPI::MaskReg predicateDefault = MicroAPI::CreateMask<KeyT>();
    for (uint16_t i = 0; i < rpt; i++) {
        MicroAPI::MaskReg vnotMask = MicroAPI::UpdateMask<KeyT>(n);
        MicroAPI::LoadAlign<KeyT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(inputVectorOne, src, VF_LEN);
        MicroAPI::Not(vnotVectorZero, inputVectorOne, predicateDefault);
        MicroAPI::StoreAlign<KeyT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dst, vnotVectorZero, VF_LEN, vnotMask);
    }
}

template <typename ValT, typename KeyT>
__aicore__ inline void ReverseInputData(LocalTensor<ValT> inputX, LocalTensor<KeyT> uintInputX, uint32_t numTileData)
{
    constexpr uint32_t vfLen = 256 / sizeof(KeyT);
    uint16_t repeatTime = AscendC::CeilDivision(numTileData, vfLen);
    asc_vf_call<ReverseInputVf<KeyT, vfLen>>((__ubuf__ KeyT*)inputX.GetPhyAddr(),
                                             (__ubuf__ KeyT*)uintInputX.GetPhyAddr(), repeatTime, numTileData);
}

// ── Histogram ──

template <typename CountT>
__simd_callee__ __aicore__ inline void ComputeSumChist(RegTensor<uint16_t>& chist0, RegTensor<uint16_t>& chist1,
                                                       RegTensor<uint16_t>& hist0, RegTensor<uint16_t>& hist1,
                                                       MaskReg& maskB16, MaskReg& maskB32,
                                                       __local_mem__ CountT* blockExclusiveUbRPtr,
                                                       __local_mem__ CountT* blockExclusiveUbWPtr,
                                                       __local_mem__ uint16_t* histUbPtr,
                                                       __local_mem__ uint16_t* histCumsumUbPtr)
{
    // chist is inclusive per-tile cumulative histogram. Subtract the current bin count to get the per-bin exclusive
    // offset used by the later scatter phase.
    MicroAPI::RegTensor<uint16_t> exclusiveSumZero, exclusiveSumOne, zeroReg;
    MicroAPI::Sub(exclusiveSumZero, chist0, hist0, maskB16);
    MicroAPI::Sub(exclusiveSumOne, chist1, hist1, maskB16);

    // Persist each tile's histogram and exclusive cumsum. ComputeOnePass reloads these after global bin offsets have
    // been accumulated across tiles/cores.
    MicroAPI::StoreAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(histUbPtr, hist0, VF_LEN_B16, maskB16);
    MicroAPI::StoreAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(histUbPtr, hist1, VF_LEN_B16, maskB16);
    MicroAPI::StoreAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(histCumsumUbPtr, exclusiveSumZero,
                                                                            VF_LEN_B16, maskB16);
    MicroAPI::StoreAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(histCumsumUbPtr, exclusiveSumOne,
                                                                            VF_LEN_B16, maskB16);

    MicroAPI::Duplicate(zeroReg, 0, maskB16);
    MicroAPI::RegTensor<uint32_t> sum0, sum1, sum2, sum3;
    MicroAPI::Interleave((MicroAPI::RegTensor<uint16_t>&)sum0, (MicroAPI::RegTensor<uint16_t>&)sum1, exclusiveSumZero,
                         zeroReg);
    MicroAPI::Interleave((MicroAPI::RegTensor<uint16_t>&)sum2, (MicroAPI::RegTensor<uint16_t>&)sum3, exclusiveSumOne,
                         zeroReg);
    if constexpr (sizeof(CountT) == sizeof(uint32_t)) {
        MicroAPI::RegTensor<uint32_t> sumIn0, sumIn1, sumIn2, sumIn3;
        MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(sumIn0, blockExclusiveUbRPtr,
                                                                               VF_LEN_B32);
        MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(sumIn1, blockExclusiveUbRPtr,
                                                                               VF_LEN_B32);
        MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(sumIn2, blockExclusiveUbRPtr,
                                                                               VF_LEN_B32);
        MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(sumIn3, blockExclusiveUbRPtr,
                                                                               VF_LEN_B32);
        // Accumulate the current tile's exclusive cumsum into this core's block-level bin totals.
        MicroAPI::Add(sumIn0, sumIn0, sum0, maskB32);
        MicroAPI::Add(sumIn1, sumIn1, sum1, maskB32);
        MicroAPI::Add(sumIn2, sumIn2, sum2, maskB32);
        MicroAPI::Add(sumIn3, sumIn3, sum3, maskB32);
        MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, sumIn0,
                                                                                VF_LEN_B32, maskB32);
        MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, sumIn1,
                                                                                VF_LEN_B32, maskB32);
        MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, sumIn2,
                                                                                VF_LEN_B32, maskB32);
        MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, sumIn3,
                                                                                VF_LEN_B32, maskB32);
    } else {
        MicroAPI::MaskReg maskB64 = MicroAPI::CreateMask<int64_t>();
        MicroAPI::RegTensor<int64_t> sum0Int64, sum1Int64, sum2Int64, sum3Int64;
        MicroAPI::RegTensor<int64_t> sum4Int64, sum5Int64, sum6Int64, sum7Int64;
        MicroAPI::Interleave((MicroAPI::RegTensor<uint32_t>&)sum0Int64, (MicroAPI::RegTensor<uint32_t>&)sum1Int64, sum0,
                             (MicroAPI::RegTensor<uint32_t>&)zeroReg);
        MicroAPI::Interleave((MicroAPI::RegTensor<uint32_t>&)sum2Int64, (MicroAPI::RegTensor<uint32_t>&)sum3Int64, sum1,
                             (MicroAPI::RegTensor<uint32_t>&)zeroReg);
        MicroAPI::Interleave((MicroAPI::RegTensor<uint32_t>&)sum4Int64, (MicroAPI::RegTensor<uint32_t>&)sum5Int64, sum2,
                             (MicroAPI::RegTensor<uint32_t>&)zeroReg);
        MicroAPI::Interleave((MicroAPI::RegTensor<uint32_t>&)sum6Int64, (MicroAPI::RegTensor<uint32_t>&)sum7Int64, sum3,
                             (MicroAPI::RegTensor<uint32_t>&)zeroReg);
        MicroAPI::RegTensor<int64_t> int64In0, int64In1, int64In2, int64In3;
        MicroAPI::RegTensor<int64_t> int64In4, int64In5, int64In6, int64In7;
        MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(int64In0, blockExclusiveUbRPtr,
                                                                              VF_LEN_B64);
        MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(int64In1, blockExclusiveUbRPtr,
                                                                              VF_LEN_B64);
        MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(int64In2, blockExclusiveUbRPtr,
                                                                              VF_LEN_B64);
        MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(int64In3, blockExclusiveUbRPtr,
                                                                              VF_LEN_B64);
        MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(int64In4, blockExclusiveUbRPtr,
                                                                              VF_LEN_B64);
        MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(int64In5, blockExclusiveUbRPtr,
                                                                              VF_LEN_B64);
        MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(int64In6, blockExclusiveUbRPtr,
                                                                              VF_LEN_B64);
        MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(int64In7, blockExclusiveUbRPtr,
                                                                              VF_LEN_B64);
        // Accumulate the current tile's exclusive cumsum into this core's block-level bin totals.
        MicroAPI::Add(int64In0, int64In0, sum0Int64, maskB64);
        MicroAPI::Add(int64In1, int64In1, sum1Int64, maskB64);
        MicroAPI::Add(int64In2, int64In2, sum2Int64, maskB64);
        MicroAPI::Add(int64In3, int64In3, sum3Int64, maskB64);
        MicroAPI::Add(int64In4, int64In4, sum4Int64, maskB64);
        MicroAPI::Add(int64In5, int64In5, sum5Int64, maskB64);
        MicroAPI::Add(int64In6, int64In6, sum6Int64, maskB64);
        MicroAPI::Add(int64In7, int64In7, sum7Int64, maskB64);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, int64In0,
                                                                               VF_LEN_B64, maskB64);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, int64In1,
                                                                               VF_LEN_B64, maskB64);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, int64In2,
                                                                               VF_LEN_B64, maskB64);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, int64In3,
                                                                               VF_LEN_B64, maskB64);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, int64In4,
                                                                               VF_LEN_B64, maskB64);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, int64In5,
                                                                               VF_LEN_B64, maskB64);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, int64In6,
                                                                               VF_LEN_B64, maskB64);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockExclusiveUbWPtr, int64In7,
                                                                               VF_LEN_B64, maskB64);
    }
}

template <typename KeyT, typename CountT>
__simd_vf__ __aicore__ inline void HistogramB32Vf(__ubuf__ KeyT* inP, __ubuf__ CountT* ebW, __ubuf__ uint16_t* hp,
                                                  __ubuf__ uint16_t* cp, __ubuf__ uint8_t* b8p, uint32_t sz,
                                                  uint16_t repeatTime, uint32_t round)
{
    uint32_t bitOffset = round * SHIFT_BIT_NUM;
    __local_mem__ CountT* blockExclusiveUbWPtr = ebW;
    __local_mem__ CountT* blockExclusiveUbRPtr = ebW;
    uint32_t inputElementNum = sz;
    MicroAPI::RegTensor<uint32_t> in0, in1, in2, in3;
    MicroAPI::RegTensor<uint16_t> hist0, hist1, chist0, chist1;
    MicroAPI::MaskReg histMask;
    MicroAPI::MaskReg maskB32 = MicroAPI::CreateMask<uint32_t>();
    MicroAPI::MaskReg maskB16 = MicroAPI::CreateMask<uint16_t>();
    MicroAPI::Duplicate(hist0, 0, maskB16);
    MicroAPI::Duplicate(hist1, 0, maskB16);
    MicroAPI::Duplicate(chist0, 0, maskB16);
    MicroAPI::Duplicate(chist1, 0, maskB16);
    for (uint16_t i = 0; i < repeatTime; i++) {
        histMask = MicroAPI::UpdateMask<uint8_t>(inputElementNum);
        MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in0, inP, VF_LEN_B32);
        MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in1, inP, VF_LEN_B32);
        MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in2, inP, VF_LEN_B32);
        MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in3, inP, VF_LEN_B32);
        MicroAPI::RegTensor<uint32_t> shift0, shift1, shift2, shift3;
        MicroAPI::ShiftRights<uint32_t, int16_t>(shift0, in0, bitOffset, maskB32);
        MicroAPI::ShiftRights<uint32_t, int16_t>(shift1, in1, bitOffset, maskB32);
        MicroAPI::ShiftRights<uint32_t, int16_t>(shift2, in2, bitOffset, maskB32);
        MicroAPI::ShiftRights<uint32_t, int16_t>(shift3, in3, bitOffset, maskB32);
        MicroAPI::RegTensor<uint16_t> deInter0, deInter1, deInter2, deInter3;
        MicroAPI::DeInterleave(deInter0, deInter1, (MicroAPI::RegTensor<uint16_t>&)shift0,
                               (MicroAPI::RegTensor<uint16_t>&)shift1);
        MicroAPI::DeInterleave(deInter2, deInter3, (MicroAPI::RegTensor<uint16_t>&)shift2,
                               (MicroAPI::RegTensor<uint16_t>&)shift3);
        MicroAPI::RegTensor<uint8_t> deInter0B8, deInter1B8;
        MicroAPI::DeInterleave(deInter0B8, deInter1B8, (MicroAPI::RegTensor<uint8_t>&)deInter0,
                               (MicroAPI::RegTensor<uint8_t>&)deInter2);
        MicroAPI::StoreAlign<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(b8p, deInter0B8, VF_LEN_B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN0, MicroAPI::HistogramsType::FREQUENCY>(
            hist0, deInter0B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN1, MicroAPI::HistogramsType::FREQUENCY>(
            hist1, deInter0B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN0,
                             MicroAPI::HistogramsType::ACCUMULATE>(chist0, deInter0B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN1,
                             MicroAPI::HistogramsType::ACCUMULATE>(chist1, deInter0B8, histMask);
    }
    ComputeSumChist<CountT>(chist0, chist1, hist0, hist1, maskB16, maskB32, blockExclusiveUbRPtr, blockExclusiveUbWPtr,
                            hp, cp);
}

template <typename KeyT, typename CountT>
__simd_vf__ __aicore__ inline void HistogramB64Vf(__ubuf__ KeyT* inP, __ubuf__ CountT* ebW, __ubuf__ uint16_t* hp,
                                                  __ubuf__ uint16_t* cp, __ubuf__ uint8_t* b8p, uint32_t sz,
                                                  uint16_t repeatTime, uint32_t round)
{
    uint32_t bitOffset = round * SHIFT_BIT_NUM;
    __local_mem__ CountT* blockExclusiveUbWPtr = ebW;
    __local_mem__ CountT* blockExclusiveUbRPtr = ebW;
    uint32_t inputElementNum = sz;
    MicroAPI::RegTensor<uint64_t> in0, in1, in2, in3, in4, in5, in6, in7;
    MicroAPI::RegTensor<uint16_t> hist0, hist1, chist0, chist1;
    MicroAPI::MaskReg histMask;
    MicroAPI::MaskReg maskB64 = MicroAPI::CreateMask<uint64_t>();
    MicroAPI::MaskReg maskB32 = MicroAPI::CreateMask<uint32_t>();
    MicroAPI::MaskReg maskB16 = MicroAPI::CreateMask<uint16_t>();
    MicroAPI::Duplicate(hist0, 0, maskB16);
    MicroAPI::Duplicate(hist1, 0, maskB16);
    MicroAPI::Duplicate(chist0, 0, maskB16);
    MicroAPI::Duplicate(chist1, 0, maskB16);
    for (uint16_t i = 0; i < repeatTime; i++) {
        histMask = MicroAPI::UpdateMask<uint8_t>(inputElementNum);
        MicroAPI::LoadAlign<uint64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in0, inP, VF_LEN_B64);
        MicroAPI::LoadAlign<uint64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in1, inP, VF_LEN_B64);
        MicroAPI::LoadAlign<uint64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in2, inP, VF_LEN_B64);
        MicroAPI::LoadAlign<uint64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in3, inP, VF_LEN_B64);
        MicroAPI::LoadAlign<uint64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in4, inP, VF_LEN_B64);
        MicroAPI::LoadAlign<uint64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in5, inP, VF_LEN_B64);
        MicroAPI::LoadAlign<uint64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in6, inP, VF_LEN_B64);
        MicroAPI::LoadAlign<uint64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in7, inP, VF_LEN_B64);
        MicroAPI::RegTensor<uint64_t> shift0, shift1, shift2, shift3, shift4, shift5, shift6, shift7;
        MicroAPI::ShiftRights<uint64_t, int16_t>(shift0, in0, bitOffset, maskB64);
        MicroAPI::ShiftRights<uint64_t, int16_t>(shift1, in1, bitOffset, maskB64);
        MicroAPI::ShiftRights<uint64_t, int16_t>(shift2, in2, bitOffset, maskB64);
        MicroAPI::ShiftRights<uint64_t, int16_t>(shift3, in3, bitOffset, maskB64);
        MicroAPI::ShiftRights<uint64_t, int16_t>(shift4, in4, bitOffset, maskB64);
        MicroAPI::ShiftRights<uint64_t, int16_t>(shift5, in5, bitOffset, maskB64);
        MicroAPI::ShiftRights<uint64_t, int16_t>(shift6, in6, bitOffset, maskB64);
        MicroAPI::ShiftRights<uint64_t, int16_t>(shift7, in7, bitOffset, maskB64);
        MicroAPI::RegTensor<uint32_t> deInter0, deInter1, deInter2, deInter3, deInter4, deInter5, deInter6, deInter7;
        MicroAPI::DeInterleave(deInter0, deInter1, (MicroAPI::RegTensor<uint32_t>&)shift0,
                               (MicroAPI::RegTensor<uint32_t>&)shift1);
        MicroAPI::DeInterleave(deInter2, deInter3, (MicroAPI::RegTensor<uint32_t>&)shift2,
                               (MicroAPI::RegTensor<uint32_t>&)shift3);
        MicroAPI::DeInterleave(deInter4, deInter5, (MicroAPI::RegTensor<uint32_t>&)shift4,
                               (MicroAPI::RegTensor<uint32_t>&)shift5);
        MicroAPI::DeInterleave(deInter6, deInter7, (MicroAPI::RegTensor<uint32_t>&)shift6,
                               (MicroAPI::RegTensor<uint32_t>&)shift7);
        MicroAPI::RegTensor<uint16_t> deInter0B16, deInter1B16, deInter2B16, deInter3B16;
        MicroAPI::DeInterleave(deInter0B16, deInter1B16, (MicroAPI::RegTensor<uint16_t>&)deInter0,
                               (MicroAPI::RegTensor<uint16_t>&)deInter2);
        MicroAPI::DeInterleave(deInter2B16, deInter3B16, (MicroAPI::RegTensor<uint16_t>&)deInter4,
                               (MicroAPI::RegTensor<uint16_t>&)deInter6);
        MicroAPI::RegTensor<uint8_t> deInter0B8, deInter1B8;
        MicroAPI::DeInterleave(deInter0B8, deInter1B8, (MicroAPI::RegTensor<uint8_t>&)deInter0B16,
                               (MicroAPI::RegTensor<uint8_t>&)deInter2B16);
        MicroAPI::StoreAlign<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(b8p, deInter0B8, VF_LEN_B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN0, MicroAPI::HistogramsType::FREQUENCY>(
            hist0, deInter0B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN1, MicroAPI::HistogramsType::FREQUENCY>(
            hist1, deInter0B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN0,
                             MicroAPI::HistogramsType::ACCUMULATE>(chist0, deInter0B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN1,
                             MicroAPI::HistogramsType::ACCUMULATE>(chist1, deInter0B8, histMask);
    }
    ComputeSumChist<CountT>(chist0, chist1, hist0, hist1, maskB16, maskB32, blockExclusiveUbRPtr, blockExclusiveUbWPtr,
                            hp, cp);
}

template <typename KeyT, typename CountT>
__simd_vf__ __aicore__ inline void HistogramB16Vf(__ubuf__ KeyT* inP, __ubuf__ CountT* ebW, __ubuf__ uint16_t* hp,
                                                  __ubuf__ uint16_t* cp, __ubuf__ uint8_t* b8p, uint32_t sz,
                                                  uint16_t repeatTime, uint32_t round)
{
    uint32_t bitOffset = round * SHIFT_BIT_NUM;
    __local_mem__ CountT* blockExclusiveUbWPtr = ebW;
    __local_mem__ CountT* blockExclusiveUbRPtr = ebW;
    uint32_t inputElementNum = sz;
    MicroAPI::MaskReg histMask;
    MicroAPI::RegTensor<uint16_t> in0, in1;
    MicroAPI::RegTensor<uint16_t> shift0, shift1;
    MicroAPI::RegTensor<uint16_t> hist0, hist1, chist0, chist1;
    MicroAPI::MaskReg maskB32 = MicroAPI::CreateMask<uint32_t>();
    MicroAPI::MaskReg maskB16 = MicroAPI::CreateMask<uint16_t>();
    MicroAPI::Duplicate(hist0, 0, maskB16);
    MicroAPI::Duplicate(hist1, 0, maskB16);
    MicroAPI::Duplicate(chist0, 0, maskB16);
    MicroAPI::Duplicate(chist1, 0, maskB16);
    for (uint16_t i = 0; i < repeatTime; i++) {
        histMask = MicroAPI::UpdateMask<uint8_t>(inputElementNum);
        MicroAPI::LoadAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in0, inP, VF_LEN_B16);
        MicroAPI::LoadAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in1, inP, VF_LEN_B16);
        MicroAPI::ShiftRights<uint16_t, int16_t>(shift0, in0, bitOffset, maskB16);
        MicroAPI::ShiftRights<uint16_t, int16_t>(shift1, in1, bitOffset, maskB16);
        MicroAPI::RegTensor<uint8_t> deInter0B8, deInter1B8;
        MicroAPI::DeInterleave(deInter0B8, deInter1B8, (MicroAPI::RegTensor<uint8_t>&)shift0,
                               (MicroAPI::RegTensor<uint8_t>&)shift1);
        MicroAPI::StoreAlign<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(b8p, deInter0B8, VF_LEN_B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN0, MicroAPI::HistogramsType::FREQUENCY>(
            hist0, deInter0B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN1, MicroAPI::HistogramsType::FREQUENCY>(
            hist1, deInter0B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN0,
                             MicroAPI::HistogramsType::ACCUMULATE>(chist0, deInter0B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN1,
                             MicroAPI::HistogramsType::ACCUMULATE>(chist1, deInter0B8, histMask);
    }
    ComputeSumChist<CountT>(chist0, chist1, hist0, hist1, maskB16, maskB32, blockExclusiveUbRPtr, blockExclusiveUbWPtr,
                            hp, cp);
}

template <typename KeyT, typename CountT>
__simd_vf__ __aicore__ inline void HistogramB8Vf(__ubuf__ KeyT* inP, __ubuf__ CountT* ebW, __ubuf__ uint16_t* hp,
                                                 __ubuf__ uint16_t* cp, __ubuf__ uint8_t* b8p, uint32_t sz,
                                                 uint16_t repeatTime, uint32_t round)
{
    (void)round;
    __local_mem__ CountT* blockExclusiveUbWPtr = ebW;
    __local_mem__ CountT* blockExclusiveUbRPtr = ebW;
    uint32_t inputElementNum = sz;
    MicroAPI::MaskReg histMask;
    MicroAPI::RegTensor<uint8_t> in0;
    MicroAPI::RegTensor<uint16_t> hist0, hist1, chist0, chist1;
    MicroAPI::MaskReg maskB32 = MicroAPI::CreateMask<uint32_t>();
    MicroAPI::MaskReg maskB16 = MicroAPI::CreateMask<uint16_t>();
    MicroAPI::Duplicate(hist0, 0, maskB16);
    MicroAPI::Duplicate(hist1, 0, maskB16);
    MicroAPI::Duplicate(chist0, 0, maskB16);
    MicroAPI::Duplicate(chist1, 0, maskB16);
    for (uint16_t i = 0; i < repeatTime; i++) {
        histMask = MicroAPI::UpdateMask<uint8_t>(inputElementNum);
        MicroAPI::LoadAlign<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(in0, inP, VF_LEN_B8);
        MicroAPI::StoreAlign<uint8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(b8p, in0, VF_LEN_B8, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN0, MicroAPI::HistogramsType::FREQUENCY>(
            hist0, in0, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN1, MicroAPI::HistogramsType::FREQUENCY>(
            hist1, in0, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN0,
                             MicroAPI::HistogramsType::ACCUMULATE>(chist0, in0, histMask);
        MicroAPI::Histograms<uint8_t, uint16_t, MicroAPI::HistogramsBinType::BIN1,
                             MicroAPI::HistogramsType::ACCUMULATE>(chist1, in0, histMask);
    }
    ComputeSumChist<CountT>(chist0, chist1, hist0, hist1, maskB16, maskB32, blockExclusiveUbRPtr, blockExclusiveUbWPtr,
                            hp, cp);
}

// ── Scatter / Lookback / Prefix ──

template <typename CountT>
__simd_vf__ __aicore__ inline void EncodeHistVf(__ubuf__ uint16_t* blockHistPtr, __ubuf__ CountT* blockHistWithFlagPtr)
{
    MicroAPI::MaskReg predicateDefaultB16 = MicroAPI::CreateMask<uint16_t>();
    MicroAPI::RegTensor<uint16_t> blockHistZero, blockHistOne;
    MicroAPI::RegTensor<uint16_t> lookaheadOutZero, lookaheadOutOne, lookaheadOutTwo, lookaheadOutThree;
    MicroAPI::RegTensor<uint16_t> zeroVector;
    MicroAPI::Duplicate(zeroVector, 0, predicateDefaultB16);
    MicroAPI::LoadAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockHistZero, blockHistPtr, VF_LEN_B16);
    MicroAPI::LoadAlign<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(blockHistOne, blockHistPtr, VF_LEN_B16);
    MicroAPI::Interleave(lookaheadOutZero, lookaheadOutOne, blockHistZero, zeroVector);
    MicroAPI::Interleave(lookaheadOutTwo, lookaheadOutThree, blockHistOne, zeroVector);
    if constexpr (IsSameType<CountT, uint32_t>::value) {
        MicroAPI::RegTensor<uint32_t> aggregateReadyMask;
        MicroAPI::MaskReg predicateDefault = MicroAPI::CreateMask<uint32_t>();
        MicroAPI::Duplicate(aggregateReadyMask, AGGREGATE_READY_MASK, predicateDefault);
        MicroAPI::RegTensor<uint32_t> lookaheadOutZeroMask, lookaheadOutOneMask, lookaheadOutTwoMask,
            lookaheadOutThreeMask;
        MicroAPI::Or(lookaheadOutZeroMask, (MicroAPI::RegTensor<uint32_t>&)lookaheadOutZero, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::Or(lookaheadOutOneMask, (MicroAPI::RegTensor<uint32_t>&)lookaheadOutOne, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::Or(lookaheadOutTwoMask, (MicroAPI::RegTensor<uint32_t>&)lookaheadOutTwo, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::Or(lookaheadOutThreeMask, (MicroAPI::RegTensor<uint32_t>&)lookaheadOutThree, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutZeroMask, VF_LEN_B32, predicateDefault);
        MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutOneMask, VF_LEN_B32, predicateDefault);
        MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutTwoMask, VF_LEN_B32, predicateDefault);
        MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutThreeMask, VF_LEN_B32, predicateDefault);
    } else {
        MicroAPI::RegTensor<int64_t> aggregateReadyMask;
        MicroAPI::MaskReg predicateDefault = MicroAPI::CreateMask<int64_t>();
        MicroAPI::Duplicate(aggregateReadyMask, AGGREGATE_READY_MASK_B64, predicateDefault);
        MicroAPI::RegTensor<uint16_t> lookaheadOutZeroB64A, lookaheadOutZeroB64B;
        MicroAPI::RegTensor<uint16_t> lookaheadOutOneB64A, lookaheadOutOneB64B;
        MicroAPI::RegTensor<uint16_t> lookaheadOutTwoB64A, lookaheadOutTwoB64B;
        MicroAPI::RegTensor<uint16_t> lookaheadOutThreeB64A, lookaheadOutThreeB64B;
        MicroAPI::Interleave(lookaheadOutZeroB64A, lookaheadOutZeroB64B, lookaheadOutZero, zeroVector);
        MicroAPI::Interleave(lookaheadOutOneB64A, lookaheadOutOneB64B, lookaheadOutOne, zeroVector);
        MicroAPI::Interleave(lookaheadOutTwoB64A, lookaheadOutTwoB64B, lookaheadOutTwo, zeroVector);
        MicroAPI::Interleave(lookaheadOutThreeB64A, lookaheadOutThreeB64B, lookaheadOutThree, zeroVector);
        MicroAPI::RegTensor<int64_t> lookaheadOutZeroMaskB64A, lookaheadOutZeroMaskB64B;
        MicroAPI::RegTensor<int64_t> lookaheadOutOneMaskB64A, lookaheadOutOneMaskB64B;
        MicroAPI::RegTensor<int64_t> lookaheadOutTwoMaskB64A, lookaheadOutTwoMaskB64B;
        MicroAPI::RegTensor<int64_t> lookaheadOutThreeMaskB64A, lookaheadOutThreeMaskB64B;
        MicroAPI::Or(lookaheadOutZeroMaskB64A, (MicroAPI::RegTensor<int64_t>&)lookaheadOutZeroB64A, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::Or(lookaheadOutZeroMaskB64B, (MicroAPI::RegTensor<int64_t>&)lookaheadOutZeroB64B, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::Or(lookaheadOutOneMaskB64A, (MicroAPI::RegTensor<int64_t>&)lookaheadOutOneB64A, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::Or(lookaheadOutOneMaskB64B, (MicroAPI::RegTensor<int64_t>&)lookaheadOutOneB64B, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::Or(lookaheadOutTwoMaskB64A, (MicroAPI::RegTensor<int64_t>&)lookaheadOutTwoB64A, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::Or(lookaheadOutTwoMaskB64B, (MicroAPI::RegTensor<int64_t>&)lookaheadOutTwoB64B, aggregateReadyMask,
                     predicateDefault);
        MicroAPI::Or(lookaheadOutThreeMaskB64A, (MicroAPI::RegTensor<int64_t>&)lookaheadOutThreeB64A,
                     aggregateReadyMask, predicateDefault);
        MicroAPI::Or(lookaheadOutThreeMaskB64B, (MicroAPI::RegTensor<int64_t>&)lookaheadOutThreeB64B,
                     aggregateReadyMask, predicateDefault);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutZeroMaskB64A, VF_LEN_B64, predicateDefault);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutZeroMaskB64B, VF_LEN_B64, predicateDefault);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutOneMaskB64A, VF_LEN_B64, predicateDefault);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutOneMaskB64B, VF_LEN_B64, predicateDefault);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutTwoMaskB64A, VF_LEN_B64, predicateDefault);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutTwoMaskB64B, VF_LEN_B64, predicateDefault);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutThreeMaskB64A, VF_LEN_B64, predicateDefault);
        MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            blockHistWithFlagPtr, lookaheadOutThreeMaskB64B, VF_LEN_B64, predicateDefault);
    }
}

template <typename CountT>
__simd_vf__ __aicore__ inline void LookbackCheckStateVf(__ubuf__ CountT* tilePrevHistValuePtr,
                                                        __ubuf__ uint32_t* ubFlagTensorPtr, uint16_t repeatTime)
{
    MicroAPI::MaskReg pRegSelect;
    MicroAPI::MaskReg maskB32 = MicroAPI::CreateMask<uint32_t>();
    MicroAPI::RegTensor<uint32_t> notInitCount, aggReadyCount, prefixReadyCount;
    MicroAPI::Duplicate(notInitCount, 0, maskB32);
    MicroAPI::Duplicate(aggReadyCount, 0, maskB32);
    MicroAPI::Duplicate(prefixReadyCount, 0, maskB32);
    MicroAPI::RegTensor<uint32_t> onesVector, zerosVector;
    MicroAPI::Duplicate(onesVector, 1, maskB32);
    MicroAPI::Duplicate(zerosVector, 0, maskB32);
    for (uint16_t i = 0; i < repeatTime; i++) {
        MicroAPI::RegTensor<CountT> prevTileHistValue;
        MicroAPI::RegTensor<uint32_t> stateBitValue;
        if constexpr (IsSameType<CountT, uint32_t>::value) {
            MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(prevTileHistValue,
                                                                                   tilePrevHistValuePtr, VF_LEN_B32);
            MicroAPI::ShiftRights<uint32_t, int16_t>(stateBitValue, prevTileHistValue, STATE_BIT_SHF_VALUE, maskB32);
            pRegSelect = maskB32;
        } else {
            MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(prevTileHistValue,
                                                                                  tilePrevHistValuePtr, VF_LEN_B64);
            MicroAPI::MaskReg maskB64 = MicroAPI::CreateMask<int64_t>();
            MicroAPI::RegTensor<uint64_t> stateTmp;
            MicroAPI::ShiftRights<uint64_t, int16_t>(stateTmp, (MicroAPI::RegTensor<uint64_t>&)prevTileHistValue,
                                                     STATE_BIT_SHF_VALUE_B64, maskB64);
            MicroAPI::Pack(stateBitValue, stateTmp);
            pRegSelect = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::H>();
        }
        MicroAPI::MaskReg maskNotInit;
        MicroAPI::RegTensor<uint32_t> maskNotInitCount;
        MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(maskNotInit, stateBitValue, NOT_INIT_MODE, pRegSelect);
        MicroAPI::Select(maskNotInitCount, onesVector, zerosVector, maskNotInit);
        MicroAPI::Add(notInitCount, notInitCount, maskNotInitCount, maskNotInit);
        MicroAPI::MaskReg maskAggReady;
        MicroAPI::RegTensor<uint32_t> maskAggReadyCount;
        MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(maskAggReady, stateBitValue, AGG_READY_MODE, pRegSelect);
        MicroAPI::Select(maskAggReadyCount, onesVector, zerosVector, maskAggReady);
        MicroAPI::Add(aggReadyCount, aggReadyCount, maskAggReadyCount, maskAggReady);
        MicroAPI::MaskReg maskPrefixReady;
        MicroAPI::RegTensor<uint32_t> maskPrefixReadyCount;
        MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(maskPrefixReady, stateBitValue, PREFIX_READY_MODE, pRegSelect);
        MicroAPI::Select(maskPrefixReadyCount, onesVector, zerosVector, maskPrefixReady);
        MicroAPI::Add(prefixReadyCount, prefixReadyCount, maskPrefixReadyCount, maskPrefixReady);
    }
    MicroAPI::Reduce<MicroAPI::ReduceType::SUM>(notInitCount, notInitCount, maskB32);
    MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                         MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(ubFlagTensorPtr, notInitCount, HIST_MASK_OUT_LEN,
                                                                      maskB32);
    MicroAPI::Reduce<MicroAPI::ReduceType::SUM>(aggReadyCount, aggReadyCount, maskB32);
    MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                         MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(ubFlagTensorPtr, aggReadyCount, HIST_MASK_OUT_LEN,
                                                                      maskB32);
    MicroAPI::Reduce<MicroAPI::ReduceType::SUM>(prefixReadyCount, prefixReadyCount, maskB32);
    MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE,
                         MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(ubFlagTensorPtr, prefixReadyCount,
                                                                      HIST_MASK_OUT_LEN, maskB32);
}

template <typename CountT>
__simd_vf__ __aicore__ inline void LookbackAccumVf(__ubuf__ CountT* nowTileHistBufferPtr,
                                                   __ubuf__ CountT* nowTileHistBufferPtrCopy,
                                                   __ubuf__ CountT* tilePrevHistValuePtrCopy, uint16_t repeatTime)
{
    MicroAPI::MaskReg predicateDefault = MicroAPI::CreateMask<uint16_t>();
    MicroAPI::RegTensor<CountT> histMask;
    if constexpr (IsSameType<CountT, uint32_t>::value) {
        MicroAPI::Duplicate(histMask, VALUE_MASK, predicateDefault);
        for (uint16_t i = 0; i < repeatTime; i++) {
            MicroAPI::RegTensor<uint32_t> nowTileHistVal, prevTileHistVal;
            MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(nowTileHistVal, nowTileHistBufferPtr,
                                                                                   VF_LEN_B32);
            MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                prevTileHistVal, tilePrevHistValuePtrCopy, VF_LEN_B32);
            MicroAPI::And(nowTileHistVal, nowTileHistVal, histMask, predicateDefault);
            MicroAPI::And(prevTileHistVal, prevTileHistVal, histMask, predicateDefault);
            MicroAPI::Add(nowTileHistVal, nowTileHistVal, prevTileHistVal, predicateDefault);
            MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                nowTileHistBufferPtrCopy, nowTileHistVal, VF_LEN_B32, predicateDefault);
        }
    } else {
        MicroAPI::Duplicate(histMask, VALUE_MASK_B64, predicateDefault);
        for (uint16_t i = 0; i < repeatTime; i++) {
            MicroAPI::RegTensor<int64_t> nowTileHistVal, prevTileHistVal;
            MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(nowTileHistVal, nowTileHistBufferPtr,
                                                                                  VF_LEN_B64);
            MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(prevTileHistVal,
                                                                                  tilePrevHistValuePtrCopy, VF_LEN_B64);
            MicroAPI::And(nowTileHistVal, nowTileHistVal, histMask, predicateDefault);
            MicroAPI::And(prevTileHistVal, prevTileHistVal, histMask, predicateDefault);
            MicroAPI::Add(nowTileHistVal, nowTileHistVal, prevTileHistVal, predicateDefault);
            MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                nowTileHistBufferPtrCopy, nowTileHistVal, VF_LEN_B64, predicateDefault);
        }
    }
}

template <typename CountT>
__simd_vf__ __aicore__ inline void SetPrefixReadyVf(__ubuf__ CountT* histCumsumPtr, __ubuf__ CountT* histCumsumPtrCopy,
                                               uint16_t repeatTime)
{
    MicroAPI::RegTensor<CountT> prefixReadyMask, prefixRemainMask;
    MicroAPI::MaskReg predicateDefault = MicroAPI::CreateMask<CountT>();
    if constexpr (IsSameType<CountT, uint32_t>::value) {
        MicroAPI::Duplicate(prefixReadyMask, PREFIX_READY_MASK, predicateDefault);
        MicroAPI::Duplicate(prefixRemainMask, VALUE_MASK, predicateDefault);
        for (uint16_t repate = 0; repate < repeatTime; repate++) {
            MicroAPI::RegTensor<uint32_t> keyCumsumValue;
            MicroAPI::LoadAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(keyCumsumValue, histCumsumPtr,
                                                                                   VF_LEN_B32);
            MicroAPI::And(keyCumsumValue, keyCumsumValue, prefixRemainMask, predicateDefault);
            MicroAPI::Or(keyCumsumValue, keyCumsumValue, prefixReadyMask, predicateDefault);
            MicroAPI::StoreAlign<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(histCumsumPtrCopy, keyCumsumValue,
                                                                                    VF_LEN_B32, predicateDefault);
        }
    } else {
        MicroAPI::Duplicate(prefixReadyMask, PREFIX_READY_MASK_B64, predicateDefault);
        MicroAPI::Duplicate(prefixRemainMask, VALUE_MASK_B64, predicateDefault);
        for (uint16_t repate = 0; repate < repeatTime; repate++) {
            MicroAPI::RegTensor<int64_t> keyCumsumValue;
            MicroAPI::LoadAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(keyCumsumValue, histCumsumPtr,
                                                                                  VF_LEN_B64);
            MicroAPI::And(keyCumsumValue, keyCumsumValue, prefixRemainMask, predicateDefault);
            MicroAPI::Or(keyCumsumValue, keyCumsumValue, prefixReadyMask, predicateDefault);
            MicroAPI::StoreAlign<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(histCumsumPtrCopy, keyCumsumValue,
                                                                                   VF_LEN_B64, predicateDefault);
        }
    }
}

// ── Histogram wrappers ──

template <typename KeyT, typename CountT>
__aicore__ inline void GetGlobalExclusiveSumB32(LocalTensor<KeyT>& inputX, LocalTensor<CountT>& blockExclusiveUb,
                                                LocalTensor<uint16_t>& histUb, LocalTensor<uint16_t>& histCumsumUb,
                                                LocalTensor<uint8_t>& inputB8Ub, uint32_t currTileSize, uint32_t round)
{
    uint16_t repeatTime = CeilDivision(currTileSize, VF_LEN_B8);
    asc_vf_call<HistogramB32Vf<KeyT, CountT>>(
        (__ubuf__ KeyT*)inputX.GetPhyAddr(), (__ubuf__ CountT*)blockExclusiveUb.GetPhyAddr(),
        (__ubuf__ uint16_t*)histUb.GetPhyAddr(), (__ubuf__ uint16_t*)histCumsumUb.GetPhyAddr(),
        (__ubuf__ uint8_t*)inputB8Ub.GetPhyAddr(), currTileSize, repeatTime, round);
}

template <typename KeyT, typename CountT>
__aicore__ inline void GetGlobalExclusiveSumB64(LocalTensor<KeyT>& inputX, LocalTensor<CountT>& blockExclusiveUb,
                                                LocalTensor<uint16_t>& histUb, LocalTensor<uint16_t>& histCumsumUb,
                                                LocalTensor<uint8_t>& inputB8Ub, uint32_t currTileSize, uint32_t round)
{
    uint16_t repeatTime = CeilDivision(currTileSize, VF_LEN_B8);
    asc_vf_call<HistogramB64Vf<KeyT, CountT>>(
        (__ubuf__ KeyT*)inputX.GetPhyAddr(), (__ubuf__ CountT*)blockExclusiveUb.GetPhyAddr(),
        (__ubuf__ uint16_t*)histUb.GetPhyAddr(), (__ubuf__ uint16_t*)histCumsumUb.GetPhyAddr(),
        (__ubuf__ uint8_t*)inputB8Ub.GetPhyAddr(), currTileSize, repeatTime, round);
}

template <typename KeyT, typename CountT>
__aicore__ inline void GetGlobalExclusiveSumB16(LocalTensor<KeyT>& inputX, LocalTensor<CountT>& blockExclusiveUb,
                                                LocalTensor<uint16_t>& histUb, LocalTensor<uint16_t>& histCumsumUb,
                                                LocalTensor<uint8_t>& inputB8Ub, uint32_t currTileSize, uint32_t round)
{
    uint16_t repeatTime = CeilDivision(currTileSize, VF_LEN_B8);
    asc_vf_call<HistogramB16Vf<KeyT, CountT>>(
        (__ubuf__ KeyT*)inputX.GetPhyAddr(), (__ubuf__ CountT*)blockExclusiveUb.GetPhyAddr(),
        (__ubuf__ uint16_t*)histUb.GetPhyAddr(), (__ubuf__ uint16_t*)histCumsumUb.GetPhyAddr(),
        (__ubuf__ uint8_t*)inputB8Ub.GetPhyAddr(), currTileSize, repeatTime, round);
}

template <typename KeyT, typename CountT>
__aicore__ inline void GetGlobalExclusiveSumB8(LocalTensor<KeyT>& inputX, LocalTensor<CountT>& blockExclusiveUb,
                                               LocalTensor<uint16_t>& histUb, LocalTensor<uint16_t>& histCumsumUb,
                                               LocalTensor<uint8_t>& inputB8Ub, uint32_t currTileSize, uint32_t round)
{
    uint16_t repeatTime = CeilDivision(currTileSize, VF_LEN_B8);
    asc_vf_call<HistogramB8Vf<KeyT, CountT>>(
        (__ubuf__ KeyT*)inputX.GetPhyAddr(), (__ubuf__ CountT*)blockExclusiveUb.GetPhyAddr(),
        (__ubuf__ uint16_t*)histUb.GetPhyAddr(), (__ubuf__ uint16_t*)histCumsumUb.GetPhyAddr(),
        (__ubuf__ uint8_t*)inputB8Ub.GetPhyAddr(), currTileSize, repeatTime, round);
}

// ── SIMT global ops ──
template <typename CountT>
__simt_vf__ LAUNCH_BOUND(RADIX_SORT_NUM) __aicore__
    void SimtGlobalOffset(uint32_t exclusiveBinOffset, __gm__ CountT* exclusiveBinsGm,
                          __ubuf__ CountT* blockExclusiveBuffer)
{
    for (int32_t i = threadIdx.x; i < RADIX_SORT_NUM; i += RADIX_SORT_NUM) {
        CountT srcData = blockExclusiveBuffer[i];
        asc_atomic_add(exclusiveBinsGm + exclusiveBinOffset + i, srcData);
    }
}

template <typename ValT, typename CountT, typename IdxT, bool propagateIndex>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM_NUM) __aicore__
    void CopyOutGm(CountT tileDataStart, uint32_t cureTileSize, uint64_t outputXUnsortedAxisOffset,
                   uint64_t exclRoundOffset, __ubuf__ uint16_t* blockExclusiveSumAddr,
                   __gm__ volatile CountT* exclusiveBinsGmAddr, __ubuf__ CountT* blockDataInGlobalPosAddr,
                   __ubuf__ uint32_t* sortedIndexLocalAddr, __ubuf__ CountT* xInputIndexLocalAddr,
                   __ubuf__ uint8_t* sortedValueLocalAddr, __ubuf__ ValT* xInputValueLocalAddr,
                   __ubuf__ CountT* blockHistFlagAddr, __ubuf__ uint16_t* blockHistAddr,
                   __gm__ volatile IdxT* indexDoubleBufferGmAddr, __gm__ volatile ValT* inputXDoubleBufferAddr)
{
    for (int i = threadIdx.x; i < RADIX_SORT_NUM; i += THREAD_DIM_NUM) {
        CountT blockHistCumsumVal = blockHistFlagAddr[i];
        if constexpr (IsSameType<CountT, uint32_t>::value) {
            blockHistCumsumVal = blockHistCumsumVal & VALUE_MASK;
        } else {
            blockHistCumsumVal = blockHistCumsumVal & VALUE_MASK_B64;
        }
        uint32_t blockExclusiveSumVal = blockExclusiveSumAddr[i];
        uint32_t blockHistVal = blockHistAddr[i];
        CountT globalKeyOffsetVal = exclusiveBinsGmAddr[exclRoundOffset + i];
        CountT finalpos = globalKeyOffsetVal + blockHistCumsumVal - blockHistVal - blockExclusiveSumVal;
        blockDataInGlobalPosAddr[i] = finalpos;
    }
    asc_syncthreads();
    for (int i = threadIdx.x; i < cureTileSize; i += THREAD_DIM_NUM) {
        CountT localDataIndex = static_cast<CountT>(sortedIndexLocalAddr[i]);
        CountT dataInitIndex = 0;
        if constexpr (propagateIndex) {
            dataInitIndex = xInputIndexLocalAddr[localDataIndex];
        } else {
            dataInitIndex = tileDataStart + localDataIndex;
        }
        CountT dataFinalGlobalPos = blockDataInGlobalPosAddr[sortedValueLocalAddr[i]] + i;
        inputXDoubleBufferAddr[dataFinalGlobalPos + outputXUnsortedAxisOffset] = xInputValueLocalAddr[localDataIndex];
        indexDoubleBufferGmAddr[dataFinalGlobalPos + outputXUnsortedAxisOffset] = static_cast<IdxT>(dataInitIndex);
    }
}

} // namespace RadixSortSimdNs

#endif // SORT_LIB_VF_H
