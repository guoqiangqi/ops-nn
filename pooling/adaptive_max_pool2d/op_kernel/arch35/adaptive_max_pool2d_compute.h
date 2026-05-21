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
 * \file adaptive_max_pool2d_compute.h
 * \brief AdaptiveMaxPool2dCompute - child class (RegBase reduction logic)
 *
 * Iteration 3: All 6 TilingKeys (fp32/fp16/bf16 x int32/int64)
 *   - bf16 support: LoadAlign with DIST_UNPACK_B16, Cast bf16->float for compute, Cast float->bf16 for store
 *   - int64 index support: internal reduction uses int32, final Cast to int64 for output
 *
 * Fix 1: Uses __simd_vf__ functions + asc_vf_call() instead of __VEC_SCOPE__ + MicroAPI::
 * Fix 2: Removed unnecessary if guard on tail padding (dataCount=0 excluded by design)
 * Fix 3: Uses FetchEventID(HardEvent::XXX) + SetFlag/WaitFlag instead of PipeBarrier<PIPE_ALL>
 */
#ifndef ADAPTIVE_MAX_POOL2D_COMPUTE_H
#define ADAPTIVE_MAX_POOL2D_COMPUTE_H

#include "kernel_operator.h"
#include <type_traits>

namespace NsAdaptiveMaxPool2d {

using namespace AscendC;

// ============================================================================
// Type traits for dtype dispatch
// ============================================================================

// Computation type dispatch:
//   float     -> compute in float, index int32_t, repeatCount=64
//   half      -> compute in half,  index int16_t, repeatCount=128
//   bfloat16_t-> compute in float, index int32_t, repeatCount=64 (bf16 loaded via DIST_UNPACK_B16 + Cast)
template <typename T_X>
struct ComputeTraits {
    using ValueType = float;
    using IndexType = int32_t;
    static constexpr uint32_t REPEAT_COUNT = AscendC::GetVecLen() / sizeof(float); // 64
};

template <>
struct ComputeTraits<half> {
    using ValueType = half;
    using IndexType = int16_t;
    static constexpr uint32_t REPEAT_COUNT = AscendC::GetVecLen() / sizeof(half); // 128
};

template <>
struct ComputeTraits<bfloat16_t> {
    using ValueType = float;    // bf16 computes in float precision
    using IndexType = int32_t;  // bf16 uses int32 internally (register width 32-bit)
    static constexpr uint32_t REPEAT_COUNT = AscendC::GetVecLen() / sizeof(float); // 64 (256B/4B)
};

// -inf bit patterns
constexpr uint32_t NEG_INF_FP32_BITS = 0xFF800000;
constexpr uint16_t NEG_INF_FP16_BITS = 0xFC00;
constexpr uint16_t NEG_INF_BF16_BITS = 0xFF80;

// GetNegInfValue: constructs -inf value for the compute type U (__aicore__ context)
// For bf16 path, U=float, so returns float -inf
template <typename U>
__aicore__ inline U GetNegInfValue()
{
    if constexpr (std::is_same_v<U, half>) {
        uint16_t bits = NEG_INF_FP16_BITS;
        return *reinterpret_cast<U*>(&bits);
    } else {
        uint32_t bits = NEG_INF_FP32_BITS;
        return *reinterpret_cast<U*>(&bits);
    }
}

// CastTrait constants for coordinate conversion and type promotion
#if defined(__NPU_ARCH__)
constexpr Reg::CastTrait kCastI2F = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr Reg::CastTrait kCastF2I = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
// int16 -> int32 expansion (2B -> 4B)
constexpr Reg::CastTrait kCastB2ToB4 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
// int32 -> int64 expansion (4B -> 8B)
constexpr Reg::CastTrait kCastB4ToB8 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
// bf16 -> float expansion
constexpr Reg::CastTrait kCastBf16ToF32 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
// float -> bf16 truncation
constexpr Reg::CastTrait kCastF32ToBf16 = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
#endif

// ============================================================================
// VF Function: PadWithNegInfVF
// Pads UB tail with -inf in the storage type T_X.
// For bf16: pads bf16 -inf (0xFF80) in UB.
// ============================================================================
template <typename T_X>
__simd_vf__ inline void PadWithNegInfVF(
    __ubuf__ T_X* addr,
    uint32_t startOffset,
    uint32_t fillCount,
    T_X negInfStorage)
{
    Reg::MaskReg mask = Reg::CreateMask<T_X, Reg::MaskPattern::ALL>();
    Reg::RegTensor<T_X> padReg;
    Reg::Duplicate<T_X>(padReg, negInfStorage);
    Reg::Store<T_X>(addr + startOffset, padReg, fillCount);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// ============================================================================
// VF Function: ComputeMaxVF - six-step RegBase reduction
// T_X: storage type in UB (float / half / bfloat16_t)
// U:   compute type (float / half) -- bf16 computes as float
// UINDEX: index type matching U width (int32_t / int16_t)
// Writes max value and flat UB index to result addresses (single element each)
// ============================================================================
template <typename T_X, typename U, typename UINDEX>
__simd_vf__ inline void ComputeMaxVF(
    __ubuf__ T_X* inputAddr,
    __ubuf__ U* resultValAddr,
    __ubuf__ UINDEX* resultIdxAddr,
    uint32_t dataCount,
    uint32_t totalAligned,
    U negInf)
{
    constexpr uint32_t repeatCount = AscendC::GetVecLen() / sizeof(U);
    // For bf16: totalAligned is in T_X elements, but we compute in U=float
    // repeatCount = 256/4 = 64 (float), and bf16 DIST_UNPACK_B16 loads 64 bf16 -> 64 float
    uint16_t repeatTimes = static_cast<uint16_t>((totalAligned + repeatCount - 1) / repeatCount);

    Reg::MaskReg fullMask = Reg::CreateMask<U, Reg::MaskPattern::ALL>();

    // Step 2: Initialize registers
    Reg::RegTensor<U> maxValReg;
    Reg::RegTensor<UINDEX> maxIdxReg;
    Reg::RegTensor<UINDEX> counterReg;
    Reg::RegTensor<U> dataReg;

    Reg::Duplicate<U>(maxValReg, negInf);
    Reg::Duplicate<UINDEX>(maxIdxReg, static_cast<UINDEX>(-1));
    Reg::Arange<UINDEX, Reg::IndexOrder::INCREASE_ORDER>(counterReg, static_cast<UINDEX>(0));

    // Step 3: Per-repeat reduction loop
    Reg::MaskReg nanMask, gtMask, cmpMask;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        // Load data from UB to register
        if constexpr (std::is_same_v<T_X, bfloat16_t>) {
            // bf16 path: LoadAlign with DIST_UNPACK_B16 expands bf16 to 32-bit, then Cast to float
            Reg::AddrReg addrOff = Reg::CreateAddrReg<bfloat16_t>(i, repeatCount);
            Reg::RegTensor<bfloat16_t> bf16Reg;
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(bf16Reg, inputAddr, addrOff);
            Reg::Cast<float, bfloat16_t, kCastBf16ToF32>(dataReg, bf16Reg, fullMask);
        } else {
            // fp32 / fp16 path: direct load
            Reg::AddrReg addrOff = Reg::CreateAddrReg<U>(i, repeatCount);
            Reg::Duplicate<U>(dataReg, negInf);
            Reg::LoadAlign<U, Reg::LoadDist::DIST_NORM>(dataReg, reinterpret_cast<__ubuf__ U*>(inputAddr), addrOff);
        }

        // NaN detection: NaN != NaN
        Reg::Compare<U, CMPMODE::NE>(nanMask, dataReg, dataReg, fullMask);
        // Greater-than comparison
        Reg::Compare<U, CMPMODE::GT>(gtMask, dataReg, maxValReg, fullMask);
        // Mask correction: Xor for NaN propagation
        Reg::Xor(cmpMask, gtMask, nanMask, fullMask);

        // Conditional update
        Reg::Select<U>(maxValReg, dataReg, maxValReg, cmpMask);
        Reg::Select<UINDEX>(maxIdxReg, counterReg, maxIdxReg, cmpMask);

        // Increment counter
        Reg::Adds<UINDEX>(counterReg, counterReg, static_cast<UINDEX>(repeatCount), fullMask);
    }

    // Step 4: Final in-register reduction (NaN-aware, 3-phase + fallback)

    // Phase A: NaN index locating
    Reg::MaskReg finalNanMask;
    Reg::Compare<U, CMPMODE::NE>(finalNanMask, maxValReg, maxValReg, fullMask);
    Reg::RegTensor<UINDEX> negOneReg;
    Reg::Duplicate<UINDEX>(negOneReg, static_cast<UINDEX>(-1));
    Reg::RegTensor<UINDEX> nanIdxReg;
    Reg::Select<UINDEX>(nanIdxReg, maxIdxReg, negOneReg, finalNanMask);
    Reg::RegTensor<UINDEX> nanFinalIdxReg;
    Reg::Reduce<Reg::ReduceType::MAX, UINDEX, UINDEX, Reg::MaskMergeMode::ZEROING>(
        nanFinalIdxReg, nanIdxReg, fullMask);

    // Phase B: Normal max value locating
    Reg::RegTensor<U> negInfReg;
    Reg::Duplicate<U>(negInfReg, negInf);
    Reg::MaskReg notNanMask;
    Reg::Not(notNanMask, finalNanMask, fullMask);
    Reg::RegTensor<U> normalValReg;
    Reg::Select<U>(normalValReg, maxValReg, negInfReg, notNanMask);

    Reg::RegTensor<U> normalMaxReg;
    Reg::Reduce<Reg::ReduceType::MAX, U, U, Reg::MaskMergeMode::ZEROING>(
        normalMaxReg, normalValReg, fullMask);
    Reg::RegTensor<U> broadcastReg;
    Reg::Duplicate<U, Reg::HighLowPart::LOWEST, Reg::MaskMergeMode::ZEROING>(
        broadcastReg, normalMaxReg, fullMask);

    Reg::MaskReg eqMask;
    Reg::Compare<U, CMPMODE::EQ>(eqMask, normalValReg, broadcastReg, fullMask);
    Reg::RegTensor<UINDEX> maxIntReg;
    if constexpr (std::is_same_v<UINDEX, int16_t>) {
        Reg::Duplicate<UINDEX>(maxIntReg, static_cast<UINDEX>(0x7FFF));
    } else {
        Reg::Duplicate<UINDEX>(maxIntReg, static_cast<UINDEX>(0x7FFFFFFF));
    }
    Reg::RegTensor<UINDEX> eqIdxReg;
    Reg::Select<UINDEX>(eqIdxReg, maxIdxReg, maxIntReg, eqMask);
    Reg::RegTensor<UINDEX> normalIdxReg;
    Reg::Reduce<Reg::ReduceType::MIN, UINDEX, UINDEX, Reg::MaskMergeMode::ZEROING>(
        normalIdxReg, eqIdxReg, fullMask);

    // Phase C: Priority merge
    Reg::MaskReg hasNanMask;
    Reg::Compares<UINDEX, CMPMODE::EQ>(hasNanMask, nanFinalIdxReg, static_cast<UINDEX>(-1), fullMask);
    Reg::RegTensor<UINDEX> finalIdxReg;
    Reg::Select<UINDEX>(finalIdxReg, normalIdxReg, nanFinalIdxReg, hasNanMask);

    Reg::RegTensor<U> finalValReg;
    Reg::Reduce<Reg::ReduceType::MAX, U, U, Reg::MaskMergeMode::ZEROING>(
        finalValReg, maxValReg, fullMask);

    // Phase D: Handle all -inf -> index = 0
    Reg::MaskReg allNegInfMask;
    Reg::Compares<U, CMPMODE::EQ>(allNegInfMask, finalValReg, negInf, fullMask);
    Reg::RegTensor<UINDEX> zeroReg;
    Reg::Duplicate<UINDEX>(zeroReg, static_cast<UINDEX>(0));
    Reg::Select<UINDEX>(finalIdxReg, zeroReg, finalIdxReg, allNegInfMask);

    // Safety: if final idx is still -1, set to 0
    Reg::MaskReg invalidMask;
    Reg::Compares<UINDEX, CMPMODE::EQ>(invalidMask, finalIdxReg, static_cast<UINDEX>(-1), fullMask);
    Reg::Select<UINDEX>(finalIdxReg, zeroReg, finalIdxReg, invalidMask);

    // Step 6: Store results (value in compute type U, index in UINDEX)
    if constexpr (std::is_same_v<U, half>) {
        Reg::StoreAlign<U, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            resultValAddr, finalValReg, fullMask);
        Reg::StoreAlign<UINDEX, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            resultIdxAddr, finalIdxReg, fullMask);
    } else {
        Reg::StoreAlign<U, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            resultValAddr, finalValReg, fullMask);
        Reg::StoreAlign<UINDEX, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            resultIdxAddr, finalIdxReg, fullMask);
    }
}

// ============================================================================
// VF Function: IndexConvertVF
// Convert flat UB index to real input H*W index
// Supports NO_SPLIT/SPLIT_H (curKW-based decode) and SPLIT_W (curOffset-based)
// ============================================================================
template <typename UINDEX>
__simd_vf__ inline void IndexConvertNoSplitVF(
    __ubuf__ UINDEX* idxAddr,
    int32_t curKW,
    int32_t hStartPlusOff,
    int32_t wStart,
    int32_t wInDim)
{
    Reg::MaskReg fmask = Reg::CreateMask<UINDEX, Reg::MaskPattern::ALL>();
    Reg::RegTensor<UINDEX> flatIdxReg;
    if constexpr (std::is_same_v<UINDEX, int16_t>) {
        Reg::LoadAlign<UINDEX, Reg::LoadDist::DIST_BRC_B16>(flatIdxReg, idxAddr);
    } else {
        Reg::LoadAlign<UINDEX, Reg::LoadDist::DIST_BRC_B32>(flatIdxReg, idxAddr);
    }

    // Check invalid
    Reg::MaskReg invalidMask;
    Reg::Compares<UINDEX, CMPMODE::EQ>(invalidMask, flatIdxReg, static_cast<UINDEX>(-1), fmask);

    // For int16: promote to int32 for coordinate math via float
    // localH = flatIdx / curKW, localW = flatIdx % curKW
    if constexpr (std::is_same_v<UINDEX, int16_t>) {
        // Cast int16 -> int32 for coordinate math
        Reg::RegTensor<int32_t> flatI32Reg;
        Reg::Cast<int32_t, int16_t, kCastB2ToB4>(flatI32Reg, flatIdxReg, fmask);

        Reg::MaskReg fmask32 = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();

        Reg::RegTensor<float> flatFltReg;
        Reg::Cast<float, int32_t, kCastI2F>(flatFltReg, flatI32Reg, fmask32);
        float invKW = 1.0f / static_cast<float>(curKW);
        Reg::RegTensor<float> divReg;
        Reg::Muls<float, float>(divReg, flatFltReg, invKW, fmask32);
        Reg::RegTensor<int32_t> localHReg;
        Reg::Cast<int32_t, float, kCastF2I>(localHReg, divReg, fmask32);

        Reg::RegTensor<int32_t> tmpMulReg;
        Reg::Muls<int32_t, int32_t>(tmpMulReg, localHReg, curKW, fmask32);
        Reg::RegTensor<int32_t> localWReg;
        Reg::Sub<int32_t>(localWReg, flatI32Reg, tmpMulReg, fmask32);

        // realIndex = (hStartPlusOff + localH) * wInDim + (wStart + localW)
        Reg::Adds<int32_t, int32_t>(localHReg, localHReg, hStartPlusOff, fmask32);
        Reg::Muls<int32_t, int32_t>(localHReg, localHReg, wInDim, fmask32);
        Reg::Adds<int32_t, int32_t>(localWReg, localWReg, wStart, fmask32);
        Reg::Add<int32_t>(localHReg, localHReg, localWReg, fmask32);

        // Handle invalid: keep -1 as int32 then truncate
        Reg::RegTensor<int32_t> negOneI32;
        Reg::Duplicate<int32_t>(negOneI32, static_cast<int32_t>(-1));
        Reg::Select<int32_t>(localHReg, negOneI32, localHReg, invalidMask);

        // Write back as int32 (final index type is always int32 for output)
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ int32_t*>(idxAddr), localHReg, fmask32);
    } else {
        // int32 path
        Reg::RegTensor<float> flatFltReg;
        Reg::Cast<float, int32_t, kCastI2F>(flatFltReg, flatIdxReg, fmask);
        float invKW = 1.0f / static_cast<float>(curKW);
        Reg::RegTensor<float> divReg;
        Reg::Muls<float, float>(divReg, flatFltReg, invKW, fmask);
        Reg::RegTensor<int32_t> localHReg;
        Reg::Cast<int32_t, float, kCastF2I>(localHReg, divReg, fmask);

        Reg::RegTensor<int32_t> tmpMulReg;
        Reg::Muls<int32_t, int32_t>(tmpMulReg, localHReg, curKW, fmask);
        Reg::RegTensor<int32_t> localWReg;
        Reg::Sub<int32_t>(localWReg, flatIdxReg, tmpMulReg, fmask);

        Reg::Adds<int32_t, int32_t>(localHReg, localHReg, hStartPlusOff, fmask);
        Reg::Muls<int32_t, int32_t>(localHReg, localHReg, wInDim, fmask);
        Reg::Adds<int32_t, int32_t>(localWReg, localWReg, wStart, fmask);
        Reg::Add<int32_t>(localHReg, localHReg, localWReg, fmask);

        Reg::RegTensor<int32_t> negOneReg;
        Reg::Duplicate<int32_t>(negOneReg, static_cast<int32_t>(-1));
        Reg::Select<int32_t>(localHReg, negOneReg, localHReg, invalidMask);

        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            idxAddr, localHReg, fmask);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// SPLIT_W index convert: realIndex = curOffset + flatIdx
template <typename UINDEX>
__simd_vf__ inline void IndexConvertSplitWVF(
    __ubuf__ UINDEX* idxAddr,
    int32_t curOffset)
{
    Reg::MaskReg fmask = Reg::CreateMask<UINDEX, Reg::MaskPattern::ALL>();
    Reg::RegTensor<UINDEX> flatIdxReg;
    if constexpr (std::is_same_v<UINDEX, int16_t>) {
        Reg::LoadAlign<UINDEX, Reg::LoadDist::DIST_BRC_B16>(flatIdxReg, idxAddr);
    } else {
        Reg::LoadAlign<UINDEX, Reg::LoadDist::DIST_BRC_B32>(flatIdxReg, idxAddr);
    }

    Reg::MaskReg invalidMask;
    Reg::Compares<UINDEX, CMPMODE::EQ>(invalidMask, flatIdxReg, static_cast<UINDEX>(-1), fmask);

    if constexpr (std::is_same_v<UINDEX, int16_t>) {
        Reg::RegTensor<int32_t> flatI32Reg;
        Reg::Cast<int32_t, int16_t, kCastB2ToB4>(flatI32Reg, flatIdxReg, fmask);
        Reg::MaskReg fmask32 = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
        Reg::Adds<int32_t, int32_t>(flatI32Reg, flatI32Reg, curOffset, fmask32);
        Reg::RegTensor<int32_t> negOneI32;
        Reg::Duplicate<int32_t>(negOneI32, static_cast<int32_t>(-1));
        Reg::Select<int32_t>(flatI32Reg, negOneI32, flatI32Reg, invalidMask);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ int32_t*>(idxAddr), flatI32Reg, fmask32);
    } else {
        Reg::Adds<UINDEX, UINDEX>(flatIdxReg, flatIdxReg, static_cast<UINDEX>(curOffset), fmask);
        Reg::RegTensor<UINDEX> negOneReg;
        Reg::Duplicate<UINDEX>(negOneReg, static_cast<UINDEX>(-1));
        Reg::Select<UINDEX>(flatIdxReg, negOneReg, flatIdxReg, invalidMask);
        Reg::StoreAlign<UINDEX, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            idxAddr, flatIdxReg, fmask);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// ============================================================================
// VF Function: UpdateMaxAndIndexVF
// For SPLIT modes: compare current chunk result with accumulated result
// T_X: storage type for values in accumulation buffer
// T_IDX: storage type for indices in accumulation buffer
// U: compute type
// Accumulated buffer stores T_X/T_IDX; current chunk results are in U/int32
// ============================================================================
template <typename T_X, typename T_IDX, typename U>
__simd_vf__ inline void UpdateMaxAndIndexVF(
    __ubuf__ T_X* accumValAddr,
    __ubuf__ T_IDX* accumIdxAddr,
    __ubuf__ U* curValAddr,
    __ubuf__ int32_t* curIdxAddr)
{
    Reg::MaskReg fullMask = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
    Reg::MaskReg fullMask32 = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();

    // Load accumulated value (stored as T_X, convert to U for comparison)
    Reg::RegTensor<U> accumValReg;
    if constexpr (std::is_same_v<T_X, bfloat16_t>) {
        Reg::RegTensor<bfloat16_t> accumBf16Reg;
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(accumBf16Reg, accumValAddr);
        Reg::Cast<float, bfloat16_t, kCastBf16ToF32>(accumValReg, accumBf16Reg, fullMask);
    } else if constexpr (std::is_same_v<U, half>) {
        Reg::LoadAlign<U, Reg::LoadDist::DIST_BRC_B16>(
            accumValReg, reinterpret_cast<__ubuf__ U*>(accumValAddr));
    } else {
        Reg::LoadAlign<U, Reg::LoadDist::DIST_BRC_B32>(
            accumValReg, reinterpret_cast<__ubuf__ U*>(accumValAddr));
    }

    // Load accumulated index (stored as T_IDX, read as int32 -- for int64, read lower 32 bits)
    Reg::RegTensor<int32_t> accumIdxReg;
    if constexpr (std::is_same_v<T_IDX, int64_t>) {
        // For int64: load the lower 32 bits (since values fit in int32 range)
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(
            accumIdxReg, reinterpret_cast<__ubuf__ int32_t*>(accumIdxAddr));
    } else {
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(
            accumIdxReg, reinterpret_cast<__ubuf__ int32_t*>(accumIdxAddr));
    }

    // Load current chunk results (always in compute types U and int32)
    Reg::RegTensor<U> curValReg;
    if constexpr (std::is_same_v<U, half>) {
        Reg::LoadAlign<U, Reg::LoadDist::DIST_BRC_B16>(curValReg, curValAddr);
    } else {
        Reg::LoadAlign<U, Reg::LoadDist::DIST_BRC_B32>(curValReg, curValAddr);
    }

    Reg::RegTensor<int32_t> curIdxReg;
    Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(curIdxReg, curIdxAddr);

    // NaN detection on current value
    Reg::MaskReg nanMask;
    Reg::Compare<U, CMPMODE::NE>(nanMask, curValReg, curValReg, fullMask);

    // GT comparison: current > accumulated
    Reg::MaskReg gtMask;
    Reg::Compare<U, CMPMODE::GT>(gtMask, curValReg, accumValReg, fullMask);

    // Mask correction
    Reg::MaskReg updateMask;
    Reg::Xor(updateMask, gtMask, nanMask, fullMask);

    // Check if first write (accumulated index == -1)
    Reg::MaskReg firstWriteMask;
    Reg::Compares<int32_t, CMPMODE::EQ>(firstWriteMask, accumIdxReg, static_cast<int32_t>(-1), fullMask32);

    // Merge: update if (first write OR current is better)
    Reg::Or(updateMask, updateMask, firstWriteMask, fullMask);

    // Conditional update in compute types
    Reg::Select<U>(accumValReg, curValReg, accumValReg, updateMask);
    Reg::Select<int32_t>(accumIdxReg, curIdxReg, accumIdxReg, updateMask);

    // Store value back to accumulation buffer (convert U -> T_X)
    if constexpr (std::is_same_v<T_X, bfloat16_t>) {
        Reg::RegTensor<bfloat16_t> storeBf16Reg;
        Reg::Cast<bfloat16_t, float, kCastF32ToBf16>(storeBf16Reg, accumValReg, fullMask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            accumValAddr, storeBf16Reg, fullMask);
    } else if constexpr (std::is_same_v<U, half>) {
        Reg::StoreAlign<U, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            reinterpret_cast<__ubuf__ U*>(accumValAddr), accumValReg, fullMask);
    } else {
        Reg::StoreAlign<U, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ U*>(accumValAddr), accumValReg, fullMask);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Store index back (convert int32 -> T_IDX)
    if constexpr (std::is_same_v<T_IDX, int64_t>) {
        Reg::RegTensor<int64_t> idx64Reg;
        Reg::Cast<int64_t, int32_t, kCastB4ToB8>(idx64Reg, accumIdxReg, fullMask32);
        Reg::UnalignReg uReg;
        Reg::DataCopyUnAlign(accumIdxAddr, idx64Reg, uReg);
        Reg::DataCopyUnAlignPost(accumIdxAddr, uReg);
    } else {
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ int32_t*>(accumIdxAddr), accumIdxReg, fullMask32);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// ============================================================================
// VF Function: InitAccumVF
// T_X: output value storage type, T_IDX: output index storage type
// U: compute type
// Initializes accumulation slot: val=-inf, idx=-1
// ============================================================================
template <typename T_X, typename T_IDX, typename U>
__simd_vf__ inline void InitAccumVF(
    __ubuf__ T_X* valAddr,
    __ubuf__ T_IDX* idxAddr,
    U negInf)
{
    Reg::MaskReg fmask = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
    Reg::RegTensor<U> infReg;
    Reg::Duplicate<U>(infReg, negInf);

    // Store -inf value
    if constexpr (std::is_same_v<T_X, bfloat16_t>) {
        Reg::RegTensor<bfloat16_t> bf16InfReg;
        Reg::Cast<bfloat16_t, float, kCastF32ToBf16>(bf16InfReg, infReg, fmask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            valAddr, bf16InfReg, fmask);
    } else if constexpr (std::is_same_v<U, half>) {
        Reg::StoreAlign<U, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            reinterpret_cast<__ubuf__ U*>(valAddr), infReg, fmask);
    } else {
        Reg::StoreAlign<U, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ U*>(valAddr), infReg, fmask);
    }

    // Store -1 index
    Reg::MaskReg fmask32 = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> negReg;
    Reg::Duplicate<int32_t>(negReg, static_cast<int32_t>(-1));
    if constexpr (std::is_same_v<T_IDX, int64_t>) {
        Reg::RegTensor<int64_t> neg64Reg;
        Reg::Cast<int64_t, int32_t, kCastB4ToB8>(neg64Reg, negReg, fmask32);
        Reg::UnalignReg uReg;
        Reg::DataCopyUnAlign(idxAddr, neg64Reg, uReg);
        Reg::DataCopyUnAlignPost(idxAddr, uReg);
    } else {
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ int32_t*>(idxAddr), negReg, fmask32);
    }
}

// ============================================================================
// VF Function: WriteSingleResultVF
// T_X: output value storage type (float/half/bfloat16_t)
// T_IDX: output index storage type (int32_t/int64_t)
// U: compute value type (float/half) -- bf16 stores float result, Casts back to bf16
// Source buffers are always in compute types (U for val, int32_t for idx)
// ============================================================================
template <typename T_X, typename T_IDX, typename U>
__simd_vf__ inline void WriteSingleResultVF(
    __ubuf__ T_X* dstValAddr,
    __ubuf__ T_IDX* dstIdxAddr,
    __ubuf__ U* srcValAddr,
    __ubuf__ int32_t* srcIdxAddr)
{
    Reg::MaskReg fmask = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
    Reg::MaskReg fmask32 = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();

    // Load value result from scratch buffer
    Reg::RegTensor<U> valReg;
    if constexpr (std::is_same_v<U, half>) {
        Reg::LoadAlign<U, Reg::LoadDist::DIST_BRC_B16>(valReg, srcValAddr);
    } else {
        Reg::LoadAlign<U, Reg::LoadDist::DIST_BRC_B32>(valReg, srcValAddr);
    }

    // Store value: for bf16, Cast float->bf16 then store as bf16
    if constexpr (std::is_same_v<T_X, bfloat16_t>) {
        Reg::RegTensor<bfloat16_t> bf16ValReg;
        Reg::Cast<bfloat16_t, float, kCastF32ToBf16>(bf16ValReg, valReg, fmask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            dstValAddr, bf16ValReg, fmask);
    } else if constexpr (std::is_same_v<U, half>) {
        Reg::StoreAlign<U, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            reinterpret_cast<__ubuf__ U*>(dstValAddr), valReg, fmask);
    } else {
        Reg::StoreAlign<U, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ U*>(dstValAddr), valReg, fmask);
    }

    // Load index result from scratch buffer (always int32)
    Reg::RegTensor<int32_t> idxReg;
    Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_BRC_B32>(idxReg, srcIdxAddr);

    // Store index: for int64, Cast int32->int64 then write via StoreUnAlign
    if constexpr (std::is_same_v<T_IDX, int64_t>) {
        Reg::RegTensor<int64_t> idx64Reg;
        Reg::Cast<int64_t, int32_t, kCastB4ToB8>(idx64Reg, idxReg, fmask32);
        Reg::UnalignReg uReg;
        Reg::DataCopyUnAlign(dstIdxAddr, idx64Reg, uReg);
        Reg::DataCopyUnAlignPost(dstIdxAddr, uReg);
    } else {
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            reinterpret_cast<__ubuf__ int32_t*>(dstIdxAddr), idxReg, fmask32);
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// ============================================================================
// GetStorageNegInf: -inf value in storage type T_X (for UB padding)
// ============================================================================
template <typename T_X>
__aicore__ inline T_X GetStorageNegInf()
{
    if constexpr (std::is_same_v<T_X, half>) {
        uint16_t bits = NEG_INF_FP16_BITS;
        return *reinterpret_cast<T_X*>(&bits);
    } else if constexpr (std::is_same_v<T_X, bfloat16_t>) {
        uint16_t bits = NEG_INF_BF16_BITS;
        return *reinterpret_cast<T_X*>(&bits);
    } else {
        uint32_t bits = NEG_INF_FP32_BITS;
        return *reinterpret_cast<T_X*>(&bits);
    }
}

// ============================================================================
// AdaptiveMaxPool2dCompute class
// ============================================================================

template <typename T_X, typename T_IDX>
class AdaptiveMaxPool2dCompute {
public:
    using U = typename ComputeTraits<T_X>::ValueType;
    using UINDEX = typename ComputeTraits<T_X>::IndexType;
    static constexpr uint32_t ALIGN_BYTES = 32;

    __aicore__ inline AdaptiveMaxPool2dCompute() {}

    __aicore__ inline void ComputeMaxNoSplit(
        LocalTensor<T_X>& inputLocal, uint32_t dataCount,
        uint32_t curKH, uint32_t curKW,
        uint32_t gmBaseH, uint32_t gmBaseW,
        LocalTensor<T_X>& outValBuf, LocalTensor<T_IDX>& outIdxBuf,
        uint32_t outCount, uint32_t wInDim,
        TBuf<QuePosition::VECCALC>& tmpValBuf,
        TBuf<QuePosition::VECCALC>& tmpIdxBuf);

    __aicore__ inline void ComputeMaxSplitH(
        LocalTensor<T_X>& inputLocal, uint32_t dataCount,
        uint32_t chunkH, uint32_t curKW,
        uint32_t gmBaseH, uint32_t gmBaseW,
        LocalTensor<T_X>& outValBuf, LocalTensor<T_IDX>& outIdxBuf,
        uint32_t outCount, uint32_t wInDim,
        TBuf<QuePosition::VECCALC>& tmpValBuf,
        TBuf<QuePosition::VECCALC>& tmpIdxBuf);

    __aicore__ inline void ComputeMaxSplitW(
        LocalTensor<T_X>& inputLocal, uint32_t dataCount,
        uint32_t curOffset,
        LocalTensor<T_X>& outValBuf, LocalTensor<T_IDX>& outIdxBuf,
        uint32_t outCount,
        TBuf<QuePosition::VECCALC>& tmpValBuf,
        TBuf<QuePosition::VECCALC>& tmpIdxBuf);

    __aicore__ inline void InitOutputSlot(
        LocalTensor<T_X>& outValBuf, LocalTensor<T_IDX>& outIdxBuf,
        uint32_t outCount);

private:
    __aicore__ inline uint32_t AlignUpVal(uint32_t val, uint32_t align) {
        return (val + align - 1) / align * align;
    }
};

// ============================================================================
// InitOutputSlot - uses VF function
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::InitOutputSlot(
    LocalTensor<T_X>& outValBuf, LocalTensor<T_IDX>& outIdxBuf, uint32_t outCount)
{
    __ubuf__ T_X* valAddr = reinterpret_cast<__ubuf__ T_X*>(outValBuf.GetPhyAddr()) + outCount;
    __ubuf__ T_IDX* idxAddr = reinterpret_cast<__ubuf__ T_IDX*>(outIdxBuf.GetPhyAddr()) + outCount;
    U negInf = GetNegInfValue<U>();
    asc_vf_call<InitAccumVF<T_X, T_IDX, U>>(valAddr, idxAddr, negInf);
}

// ============================================================================
// ComputeMaxNoSplit
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::ComputeMaxNoSplit(
    LocalTensor<T_X>& inputLocal, uint32_t dataCount,
    uint32_t curKH, uint32_t curKW,
    uint32_t gmBaseH, uint32_t gmBaseW,
    LocalTensor<T_X>& outValBuf, LocalTensor<T_IDX>& outIdxBuf,
    uint32_t outCount, uint32_t wInDim,
    TBuf<QuePosition::VECCALC>& tmpValBuf,
    TBuf<QuePosition::VECCALC>& tmpIdxBuf)
{
    // For bf16: UB stores T_X=bf16, but alignment granularity is based on compute type U=float
    // because DIST_UNPACK_B16 loads repeatCount bf16 elements (same count as float repeat)
    uint32_t alignGranularity = ALIGN_BYTES / sizeof(T_X);
    uint32_t totalAligned = AlignUpVal(dataCount, alignGranularity);

    __ubuf__ T_X* inputAddr = reinterpret_cast<__ubuf__ T_X*>(inputLocal.GetPhyAddr());

    LocalTensor<U> tmpValLocal = tmpValBuf.template Get<U>();
    LocalTensor<UINDEX> tmpIdxLocal = tmpIdxBuf.template Get<UINDEX>();
    __ubuf__ U* tvAddr = reinterpret_cast<__ubuf__ U*>(tmpValLocal.GetPhyAddr());
    __ubuf__ UINDEX* tiAddr = reinterpret_cast<__ubuf__ UINDEX*>(tmpIdxLocal.GetPhyAddr());

    U negInf = GetNegInfValue<U>();
    T_X storageNegInf = GetStorageNegInf<T_X>();

    // Step 1: Pad tail with -inf in storage type
    uint32_t fillCount = totalAligned - dataCount;
    if (fillCount > 0) {
        asc_vf_call<PadWithNegInfVF<T_X>>(inputAddr, dataCount, fillCount, storageNegInf);
    }

    // Steps 2-4,6: ComputeMaxVF writes value + flat index to tmp buffers
    asc_vf_call<ComputeMaxVF<T_X, U, UINDEX>>(inputAddr, tvAddr, tiAddr, dataCount, totalAligned, negInf);

    // Step 5: Index coordinate conversion (always operates on UINDEX scratch)
    asc_vf_call<IndexConvertNoSplitVF<UINDEX>>(
        tiAddr, static_cast<int32_t>(curKW),
        static_cast<int32_t>(gmBaseH), static_cast<int32_t>(gmBaseW),
        static_cast<int32_t>(wInDim));

    // Write result to output buffer (handles bf16 Cast and int64 Cast)
    __ubuf__ T_X* dstValAddr = reinterpret_cast<__ubuf__ T_X*>(outValBuf.GetPhyAddr()) + outCount;
    __ubuf__ T_IDX* dstIdxAddr = reinterpret_cast<__ubuf__ T_IDX*>(outIdxBuf.GetPhyAddr()) + outCount;
    // After IndexConvert, the index is always int32 stored at tiAddr
    asc_vf_call<WriteSingleResultVF<T_X, T_IDX, U>>(
        dstValAddr, dstIdxAddr,
        tvAddr, reinterpret_cast<__ubuf__ int32_t*>(tiAddr));
}

// ============================================================================
// ComputeMaxSplitH
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::ComputeMaxSplitH(
    LocalTensor<T_X>& inputLocal, uint32_t dataCount,
    uint32_t chunkH, uint32_t curKW,
    uint32_t gmBaseH, uint32_t gmBaseW,
    LocalTensor<T_X>& outValBuf, LocalTensor<T_IDX>& outIdxBuf,
    uint32_t outCount, uint32_t wInDim,
    TBuf<QuePosition::VECCALC>& tmpValBuf,
    TBuf<QuePosition::VECCALC>& tmpIdxBuf)
{
    uint32_t alignGranularity = ALIGN_BYTES / sizeof(T_X);
    uint32_t totalAligned = AlignUpVal(dataCount, alignGranularity);

    __ubuf__ T_X* inputAddr = reinterpret_cast<__ubuf__ T_X*>(inputLocal.GetPhyAddr());

    LocalTensor<U> tmpValLocal = tmpValBuf.template Get<U>();
    LocalTensor<UINDEX> tmpIdxLocal = tmpIdxBuf.template Get<UINDEX>();
    __ubuf__ U* tvAddr = reinterpret_cast<__ubuf__ U*>(tmpValLocal.GetPhyAddr());
    __ubuf__ UINDEX* tiAddr = reinterpret_cast<__ubuf__ UINDEX*>(tmpIdxLocal.GetPhyAddr());

    U negInf = GetNegInfValue<U>();
    T_X storageNegInf = GetStorageNegInf<T_X>();

    // Step 1: Pad in storage type
    uint32_t fillCount = totalAligned - dataCount;
    if (fillCount > 0) {
        asc_vf_call<PadWithNegInfVF<T_X>>(inputAddr, dataCount, fillCount, storageNegInf);
    }

    // Steps 2-4,6: Reduction
    asc_vf_call<ComputeMaxVF<T_X, U, UINDEX>>(inputAddr, tvAddr, tiAddr, dataCount, totalAligned, negInf);

    // Step 5: Index coordinate conversion for SPLIT_H
    asc_vf_call<IndexConvertNoSplitVF<UINDEX>>(
        tiAddr, static_cast<int32_t>(curKW),
        static_cast<int32_t>(gmBaseH), static_cast<int32_t>(gmBaseW),
        static_cast<int32_t>(wInDim));

    // Merge with accumulated result (output buffer stores T_X/T_IDX)
    __ubuf__ T_X* accumValAddr = reinterpret_cast<__ubuf__ T_X*>(outValBuf.GetPhyAddr()) + outCount;
    __ubuf__ T_IDX* accumIdxAddr = reinterpret_cast<__ubuf__ T_IDX*>(outIdxBuf.GetPhyAddr()) + outCount;
    asc_vf_call<UpdateMaxAndIndexVF<T_X, T_IDX, U>>(
        accumValAddr, accumIdxAddr,
        tvAddr, reinterpret_cast<__ubuf__ int32_t*>(tiAddr));
}

// ============================================================================
// ComputeMaxSplitW
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::ComputeMaxSplitW(
    LocalTensor<T_X>& inputLocal, uint32_t dataCount,
    uint32_t curOffset,
    LocalTensor<T_X>& outValBuf, LocalTensor<T_IDX>& outIdxBuf,
    uint32_t outCount,
    TBuf<QuePosition::VECCALC>& tmpValBuf,
    TBuf<QuePosition::VECCALC>& tmpIdxBuf)
{
    uint32_t alignGranularity = ALIGN_BYTES / sizeof(T_X);
    uint32_t totalAligned = AlignUpVal(dataCount, alignGranularity);

    __ubuf__ T_X* inputAddr = reinterpret_cast<__ubuf__ T_X*>(inputLocal.GetPhyAddr());

    LocalTensor<U> tmpValLocal = tmpValBuf.template Get<U>();
    LocalTensor<UINDEX> tmpIdxLocal = tmpIdxBuf.template Get<UINDEX>();
    __ubuf__ U* tvAddr = reinterpret_cast<__ubuf__ U*>(tmpValLocal.GetPhyAddr());
    __ubuf__ UINDEX* tiAddr = reinterpret_cast<__ubuf__ UINDEX*>(tmpIdxLocal.GetPhyAddr());

    U negInf = GetNegInfValue<U>();
    T_X storageNegInf = GetStorageNegInf<T_X>();

    // Pad in storage type
    uint32_t fillCount = totalAligned - dataCount;
    if (fillCount > 0) {
        asc_vf_call<PadWithNegInfVF<T_X>>(inputAddr, dataCount, fillCount, storageNegInf);
    }

    // Reduction
    asc_vf_call<ComputeMaxVF<T_X, U, UINDEX>>(inputAddr, tvAddr, tiAddr, dataCount, totalAligned, negInf);

    // Index conversion for SPLIT_W: realIndex = curOffset + flatIdx
    asc_vf_call<IndexConvertSplitWVF<UINDEX>>(
        tiAddr, static_cast<int32_t>(curOffset));

    // Merge with accumulated result (output buffer stores T_X/T_IDX)
    __ubuf__ T_X* accumValAddr = reinterpret_cast<__ubuf__ T_X*>(outValBuf.GetPhyAddr()) + outCount;
    __ubuf__ T_IDX* accumIdxAddr = reinterpret_cast<__ubuf__ T_IDX*>(outIdxBuf.GetPhyAddr()) + outCount;
    asc_vf_call<UpdateMaxAndIndexVF<T_X, T_IDX, U>>(
        accumValAddr, accumIdxAddr,
        tvAddr, reinterpret_cast<__ubuf__ int32_t*>(tiAddr));
}

} // namespace NsAdaptiveMaxPool2d
#endif // ADAPTIVE_MAX_POOL2D_COMPUTE_H
