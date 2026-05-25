/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADAPTIVE_MAX_POOL2D_COMPUTE_H
#define ADAPTIVE_MAX_POOL2D_COMPUTE_H

#include "adaptive_max_pool2d_regbase.h"

namespace NsAdaptiveMaxPool2d {

using namespace AscendC;

// ============================================================================
// Constants
// ============================================================================
constexpr uint32_t VEC_LEN_BYTES = 256;
constexpr uint32_t FP32_REPEAT_COUNT = VEC_LEN_BYTES / sizeof(float);   // 64
constexpr uint32_t FP16_REPEAT_COUNT = VEC_LEN_BYTES / sizeof(half);    // 128

// -inf bit patterns
constexpr uint32_t MIN_FLOAT32_BITS = 0xFF800000;
constexpr uint16_t MIN_FLOAT16_BITS = 0xFC00;
constexpr uint16_t MIN_BFLOAT16_BITS = 0xFF80;

// CastTrait constants for bf16↔float VF conversion (namespace-scope for NTTP external linkage)
// bf16(2B) → float(4B): widening cast
constexpr Reg::CastTrait CAST_B2_TO_B4 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
// float(4B) → bf16(2B): narrowing cast with rounding
constexpr Reg::CastTrait CAST_B4_TO_B2 = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// ============================================================================
// VF Reduce Traits: dtype → computation type, index type, repeat count
//   float       → CompT=float,  IdxT=int32_t, REPEAT=64
//   half        → CompT=half,   IdxT=int16_t, REPEAT=128
//   bfloat16_t  → CompT=float,  IdxT=int32_t, REPEAT=64  (bf16→float Cast)
// ============================================================================
template <typename T> struct VFReduceTraits;

template <> struct VFReduceTraits<float> {
    using CompT = float;
    using IdxT = int32_t;
    static constexpr uint32_t REPEAT_COUNT = FP32_REPEAT_COUNT;
};

template <> struct VFReduceTraits<half> {
    using CompT = half;
    using IdxT = int16_t;
    static constexpr uint32_t REPEAT_COUNT = FP16_REPEAT_COUNT;
};

template <> struct VFReduceTraits<bfloat16_t> {
    using CompT = float;
    using IdxT = int32_t;
    static constexpr uint32_t REPEAT_COUNT = FP32_REPEAT_COUNT;
};

// ============================================================================
// VF dtype helpers (adapted from ascendc-regbase-reduction dtype_helpers.h)
// ============================================================================

// GetNegInf: get -inf for computation type in __simd_callee__ context
template <typename T>
__simd_callee__ inline T GetNegInf();

template <> __simd_callee__ inline float GetNegInf<float>()
{
    uint32_t bits = MIN_FLOAT32_BITS;
    return *reinterpret_cast<float*>(&bits);
}

template <> __simd_callee__ inline half GetNegInf<half>()
{
    uint16_t bits = MIN_FLOAT16_BITS;
    return *reinterpret_cast<half*>(&bits);
}

// GetDtypeMinValue: get -inf for storage type (used in pad step)
template <typename T>
__simd_callee__ inline T GetDtypeMinValue()
{
    if constexpr (std::is_same<T, half>::value) {
        uint16_t bits = MIN_FLOAT16_BITS;
        return *reinterpret_cast<T*>(&bits);
    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
        uint16_t bits = MIN_BFLOAT16_BITS;
        return *reinterpret_cast<T*>(&bits);
    } else {
        uint32_t bits = MIN_FLOAT32_BITS;
        return *reinterpret_cast<T*>(&bits);
    }
}

// LoadToReg: load from UB → RegTensor<CompT> with dtype-specific conversion
//   float  → LoadAlign directly
//   half   → LoadAlign directly
//   bf16   → LoadAlign<bf16, DIST_UNPACK_B16> + Cast<float, bf16>
template <typename T_X, typename CompT>
__simd_callee__ inline void LoadToReg(
    Reg::RegTensor<CompT>& dstReg, __ubuf__ T_X* srcAddr,
    uint16_t repeatIdx, uint32_t repeatStride, Reg::MaskReg& mask)
{
    using namespace Reg;
    if constexpr (std::is_same<T_X, bfloat16_t>::value) {
        RegTensor<bfloat16_t> bf16Reg;
        AddrReg addrOff = CreateAddrReg<bfloat16_t>(repeatIdx, repeatStride);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bf16Reg, srcAddr, addrOff);
        Cast<float, bfloat16_t, CAST_B2_TO_B4>(dstReg, bf16Reg, mask);
    } else {
        AddrReg addrOff = CreateAddrReg<T_X>(repeatIdx, repeatStride);
        LoadAlign(dstReg, srcAddr, addrOff);
    }
}

// StoreValue: write single CompT value from register to UB, converting back to T_X
//   float  → StoreAlign<float, DIST_FIRST_ELEMENT_B32>
//   half   → StoreAlign<half, DIST_FIRST_ELEMENT_B16>
//   bf16   → Cast<bf16, float, CAST_B4_TO_B2> + StoreAlign<bf16, DIST_FIRST_ELEMENT_B16>
template <typename T_X, typename CompT>
__simd_callee__ inline void StoreValue(
    __ubuf__ T_X* dstAddr, uint32_t offset,
    Reg::RegTensor<CompT>& srcReg, Reg::MaskReg& mask)
{
    using namespace Reg;
    if constexpr (std::is_same<T_X, bfloat16_t>::value) {
        RegTensor<bfloat16_t> bf16Reg;
        Cast<bfloat16_t, float, CAST_B4_TO_B2>(bf16Reg, srcReg, mask);
        StoreAlign<bfloat16_t, StoreDist::DIST_FIRST_ELEMENT_B16>(
            dstAddr + offset, bf16Reg, mask);
    } else if constexpr (std::is_same<T_X, half>::value) {
        StoreAlign<half, StoreDist::DIST_FIRST_ELEMENT_B16>(
            dstAddr + offset, srcReg, mask);
    } else {
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
            dstAddr + offset, srcReg, mask);
    }
}

// ============================================================================
// Unified VF function: RegBase max reduction for one chunk
// Templated on T_X (storage dtype). Uses VFReduceTraits to dispatch:
//   CompT = computation type, IdxT = index type, REPEAT_COUNT
// All computation uses CompT (float for fp32/bf16, half for fp16).
// ============================================================================

template <typename T_X>
__simd_vf__ inline void ComputeMaxChunkVF(
    __ubuf__ T_X* inputAddr,
    __ubuf__ T_X* outValAddr,
    __ubuf__ int32_t* outIdxAddr,
    uint32_t dataCount,
    uint32_t outOffset)
{
    using namespace Reg;
    using Traits = VFReduceTraits<T_X>;
    using CompT = typename Traits::CompT;
    using IdxT = typename Traits::IdxT;
    constexpr uint32_t REPEAT_COUNT = Traits::REPEAT_COUNT;

    MaskReg fullMask = CreateMask<CompT, MaskPattern::ALL>();
    MaskReg oneMask = CreateMask<CompT, MaskPattern::VL1>();

    uint16_t repeatTimes = (uint16_t)((dataCount + REPEAT_COUNT - 1) / REPEAT_COUNT);
    uint32_t totalNum = (uint32_t)repeatTimes * REPEAT_COUNT;
    CompT negInf = GetNegInf<CompT>();

    // Step 1: Pad tail with -inf (storage dtype)
    // Unconditional: when fillCount=0 the mask is all-zero and store is a no-op
    RegTensor<T_X> fillReg;
    Duplicate<T_X>(fillReg, GetDtypeMinValue<T_X>());
    uint32_t fillCount = totalNum - dataCount;
    MaskReg fillMask = UpdateMask<T_X>(fillCount);
    StoreAlign<T_X, StoreDist::DIST_NORM>(inputAddr + dataCount, fillReg, fillMask);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // Step 2: Init result registers (computation type + index type)
    RegTensor<CompT> maxValReg;
    RegTensor<IdxT> maxIdxReg;
    RegTensor<IdxT> counterReg;
    Duplicate<CompT>(maxValReg, negInf);
    Duplicate<IdxT>(maxIdxReg, (IdxT)-1);
    Arange<IdxT, IndexOrder::INCREASE_ORDER>(counterReg, (IdxT)0);

    // Step 3: Per-repeat reduction loop with NaN detection
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        RegTensor<CompT> dataReg;
        LoadToReg<T_X, CompT>(dataReg, inputAddr, i, REPEAT_COUNT, fullMask);

        MaskReg nanMask;
        Compare<CompT, CMPMODE::NE>(nanMask, dataReg, dataReg, fullMask);
        MaskReg gtMask;
        Compare<CompT, CMPMODE::GT>(gtMask, dataReg, maxValReg, fullMask);
        MaskReg updateMask;
        Xor(updateMask, gtMask, nanMask, fullMask);

        Select<CompT>(maxValReg, dataReg, maxValReg, updateMask);
        Select<IdxT>(maxIdxReg, counterReg, maxIdxReg, updateMask);

        Adds<IdxT, IdxT>(counterReg, counterReg, (IdxT)REPEAT_COUNT, fullMask);
    }

    // Step 4: NaN-aware final reduction (3-phase)

    // Phase A: NaN index location
    MaskReg nanMask4;
    Compare<CompT, CMPMODE::NE>(nanMask4, maxValReg, maxValReg, fullMask);
    RegTensor<IdxT> negOneReg;
    Duplicate<IdxT>(negOneReg, (IdxT)-1);
    RegTensor<IdxT> nanIdxReg;
    Select<IdxT>(nanIdxReg, maxIdxReg, negOneReg, nanMask4);
    RegTensor<IdxT> nanFinalIdxReg;
    Reduce<AscendC::Reg::ReduceType::MAX, IdxT, IdxT, MaskMergeMode::ZEROING>(
        nanFinalIdxReg, nanIdxReg, fullMask);

    // Phase B: Normal max value location
    RegTensor<CompT> negInfReg;
    Duplicate<CompT>(negInfReg, negInf);
    MaskReg notNanMask;
    Compare<CompT, CMPMODE::EQ>(notNanMask, maxValReg, maxValReg, fullMask);
    RegTensor<CompT> normalValReg;
    Select<CompT>(normalValReg, maxValReg, negInfReg, notNanMask);
    RegTensor<CompT> normalMaxReg;
    Reduce<AscendC::Reg::ReduceType::MAX, CompT, CompT, MaskMergeMode::ZEROING>(
        normalMaxReg, normalValReg, fullMask);
    RegTensor<CompT> broadcastReg;
    Duplicate<CompT>(broadcastReg, normalMaxReg, fullMask);
    MaskReg eqMask;
    Compare<CompT, CMPMODE::EQ>(eqMask, normalValReg, broadcastReg, fullMask);
    RegTensor<IdxT> maxIntReg;
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        Duplicate<IdxT>(maxIntReg, (IdxT)0x7FFFFFFF);
    } else {
        Duplicate<IdxT>(maxIntReg, (IdxT)0x7FFF);
    }
    RegTensor<IdxT> eqIdxReg;
    Select<IdxT>(eqIdxReg, maxIdxReg, maxIntReg, eqMask);
    RegTensor<IdxT> normalIdxReg;
    Reduce<AscendC::Reg::ReduceType::MIN, IdxT, IdxT, MaskMergeMode::ZEROING>(
        normalIdxReg, eqIdxReg, fullMask);

    // Phase C: Priority merge
    MaskReg hasNanMask;
    Compares<IdxT, CMPMODE::EQ>(hasNanMask, nanFinalIdxReg, (IdxT)-1, fullMask);
    RegTensor<IdxT> finalIdxReg;
    Select<IdxT>(finalIdxReg, normalIdxReg, nanFinalIdxReg, hasNanMask);
    RegTensor<CompT> finalValReg;
    Reduce<AscendC::Reg::ReduceType::MAX, CompT, CompT, MaskMergeMode::ZEROING>(
        finalValReg, maxValReg, fullMask);

    // All -inf fallback: index = 0
    MaskReg allNegInfMask;
    Compares<CompT, CMPMODE::EQ>(allNegInfMask, finalValReg, negInf, fullMask);
    RegTensor<IdxT> zeroReg;
    Duplicate<IdxT>(zeroReg, (IdxT)0);
    Select<IdxT>(finalIdxReg, zeroReg, finalIdxReg, allNegInfMask);

    // Step 5: Write results
    // Value: dtype-specific store (handles bf16 Cast, half/fp32 direct)
    (void)outIdxAddr;
    StoreValue<T_X, CompT>(outValAddr, outOffset, finalValReg, oneMask);

    // Index: fp32/bf16 write int32 to index buffer; fp16 write int16 to input scratch
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        StoreAlign<int32_t, StoreDist::DIST_FIRST_ELEMENT_B32>(
            outIdxAddr + outOffset, finalIdxReg, oneMask);
    } else {
        StoreAlign<int16_t, StoreDist::DIST_FIRST_ELEMENT_B16>(
            reinterpret_cast<__ubuf__ int16_t*>(inputAddr), finalIdxReg, oneMask);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

// ============================================================================
// Compute child class: dispatches NO_SPLIT, SPLIT_H, and SPLIT_W paths
// ============================================================================
template <typename T_X, typename T_IDX>
class AdaptiveMaxPool2dCompute : public AdaptiveMaxPool2dBase<T_X, T_IDX> {
    using Base = AdaptiveMaxPool2dBase<T_X, T_IDX>;

public:
    __aicore__ inline void Process(const AdaptiveMaxPool2dTilingDataRegBase* td);
    // NO_SPLIT path: full window in UB
    __aicore__ inline void ProcessNoSplit(
        uint32_t ncIdx, uint32_t hStart, uint32_t curKH,
        uint32_t wStart, uint32_t curKW);

    // SPLIT_H path: large window split along H axis
    __aicore__ inline void ProcessSplitH(
        uint32_t ncIdx, uint32_t hStart, uint32_t curKH,
        uint32_t wStart, uint32_t curKW);

    // SPLIT_W path: extreme window split along W within each row
    __aicore__ inline void ProcessSplitW(
        uint32_t ncIdx, uint32_t hStart, uint32_t curKH,
        uint32_t wStart, uint32_t curKW);

private:
    // Dispatch VF call based on T_X type
    __aicore__ inline void CallComputeMaxChunkVF(
        LocalTensor<T_X>& inputLocal, uint32_t dataCount, uint32_t outOffset);

    // Scalar cross-chunk merge with NaN priority
    __aicore__ inline void MergeChunkResult(
        float curVal, int32_t curRealIdx, float histVal, int32_t histIdx);

    // Read back flat index from output buffer as int32 (for merged real indices)
    __aicore__ inline int32_t ReadFlatIdx(uint32_t offset);

    // Read VF-written flat index: fp32 reads int32 from output buf, fp16 reads int16 from input scratch
    __aicore__ inline int32_t ReadVFFlatIdx(LocalTensor<T_X>& inputLocal, uint32_t outOffset);

    // Read back value from output buffer as float (for merge comparison)
    __aicore__ inline float ReadValAsFloat(uint32_t offset);

    // Write merged results back to output buffer
    __aicore__ inline void WriteMergedResult(uint32_t offset, float val, int32_t realIdx);
};

// ============================================================================
// CallComputeMaxChunkVF -- unified dispatch via ComputeMaxChunkVF<T_X>
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::CallComputeMaxChunkVF(
    LocalTensor<T_X>& inputLocal, uint32_t dataCount, uint32_t outOffset)
{
    __ubuf__ T_X* inputAddr = reinterpret_cast<__ubuf__ T_X*>(inputLocal.GetPhyAddr());
    __ubuf__ T_X* outValAddr = reinterpret_cast<__ubuf__ T_X*>(Base::outputValLocal_.GetPhyAddr());
    __ubuf__ int32_t* outIdxAddr = reinterpret_cast<__ubuf__ int32_t*>(Base::outputIdxLocal_.GetPhyAddr());

    asc_vf_call<ComputeMaxChunkVF<T_X>>(
        inputAddr, outValAddr, outIdxAddr, dataCount, outOffset);
}

// ============================================================================
// ReadFlatIdx -- read flat index back from output buffer as int32
// For both fp32 and fp16 paths, the VF writes int32_t.
// T_IDX may be int32_t or int64_t; we read from the raw buffer as int32.
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline int32_t AdaptiveMaxPool2dCompute<T_X, T_IDX>::ReadFlatIdx(uint32_t offset)
{
    if constexpr (std::is_same<T_IDX, int32_t>::value) {
        return Base::outputIdxLocal_.GetValue(offset);
    } else {
        // T_IDX is int64_t, but VF wrote int32 at the int32 slot.
        // The int32 value is at byte offset = offset * sizeof(int32_t).
        // In the int64 view, that maps to element offset/2 (if offset is even)
        // or a non-aligned position. Use reinterpret to read as int32.
        return Base::outputIdxLocal_.template ReinterpretCast<int32_t>().GetValue(offset);
    }
}

// ============================================================================
// ReadVFFlatIdx -- read the flat index written by the VF function
// FP32: VF wrote int32 to outputIdxLocal_[outOffset]
// FP16: VF wrote int16 to inputLocal[0] as scratch (avoids unsupported vcvt)
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline int32_t AdaptiveMaxPool2dCompute<T_X, T_IDX>::ReadVFFlatIdx(
    LocalTensor<T_X>& inputLocal, uint32_t outOffset)
{
    if constexpr (std::is_same<T_X, float>::value) {
        return ReadFlatIdx(outOffset);
    } else if constexpr (std::is_same<T_X, bfloat16_t>::value) {
        // BF16 VF writes int32 directly to the index buffer (same as FP32)
        return ReadFlatIdx(outOffset);
    } else {
        // FP16: VF writes int16 to input scratch area
        int16_t flat16 = inputLocal.template ReinterpretCast<int16_t>().GetValue(0);
        return static_cast<int32_t>(flat16);
    }
}

// ============================================================================
// ReadValAsFloat -- read value as float for merge comparison
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline float AdaptiveMaxPool2dCompute<T_X, T_IDX>::ReadValAsFloat(uint32_t offset)
{
    if constexpr (std::is_same<T_X, half>::value) {
        half h = Base::outputValLocal_.GetValue(offset);
        return static_cast<float>(h);
    } else if constexpr (std::is_same<T_X, bfloat16_t>::value) {
        // Read bf16 as uint16 bit pattern, then widen to float via bit manipulation
        uint16_t bf16Bits = Base::outputValLocal_.template ReinterpretCast<uint16_t>().GetValue(offset);
        uint32_t f32Bits = (uint32_t)bf16Bits << 16;
        return *reinterpret_cast<float*>(&f32Bits);
    } else {
        return static_cast<float>(Base::outputValLocal_.GetValue(offset));
    }
}

// ============================================================================
// WriteMergedResult -- write merged value/index back to output buffer
// Uses proper types for the output buffers.
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::WriteMergedResult(
    uint32_t offset, float val, int32_t realIdx)
{
    if constexpr (std::is_same<T_X, half>::value) {
        Base::outputValLocal_.SetValue(offset, static_cast<half>(val));
    } else if constexpr (std::is_same<T_X, bfloat16_t>::value) {
        // Convert float to bf16 via bit truncation (high 16 bits of fp32)
        uint32_t f32Bits = *reinterpret_cast<const uint32_t*>(&val);
        uint16_t bf16Bits = (uint16_t)(f32Bits >> 16);
        Base::outputValLocal_.template ReinterpretCast<uint16_t>().SetValue(offset, bf16Bits);
    } else {
        Base::outputValLocal_.SetValue(offset, static_cast<T_X>(val));
    }

    if constexpr (std::is_same<T_IDX, int32_t>::value) {
        Base::outputIdxLocal_.SetValue(offset, realIdx);
    } else {
        // For int64, write int32 value (will be widened at final CopyOut)
        // Store as int32 in the reinterpreted buffer
        Base::outputIdxLocal_.template ReinterpretCast<int32_t>().SetValue(offset, realIdx);
    }
}

// ============================================================================
// MergeChunkResult -- scalar cross-chunk merge with NaN priority
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::MergeChunkResult(
    float curVal, int32_t curRealIdx, float histVal, int32_t histIdx)
{
    bool curIsNan = (curVal != curVal);
    bool histIsNan = (histVal != histVal);

    float finalVal;
    int32_t finalIdx;

    if (curIsNan) {
        finalVal = curVal;
        finalIdx = curRealIdx;
    } else if (histIsNan) {
        finalVal = histVal;
        finalIdx = histIdx;
    } else if (curVal > histVal) {
        finalVal = curVal;
        finalIdx = curRealIdx;
    } else if (curVal == histVal && curRealIdx < histIdx) {
        finalVal = curVal;
        finalIdx = curRealIdx;
    } else {
        finalVal = histVal;
        finalIdx = histIdx;
    }

    WriteMergedResult(Base::outCount_, finalVal, finalIdx);
}

// ============================================================================
// Process Entry
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::Process(const AdaptiveMaxPool2dTilingDataRegBase* td)
{
    uint32_t outBatchSize = td->outBatchSize;

    for (uint64_t globalIdx = this->beginIdx_; globalIdx < this->endIdx_; globalIdx++) {
        uint64_t nc, oh, ow;
        this->DecodeOutputIdx(globalIdx, nc, oh, ow);

        uint64_t hStart, hEnd, wStart, wEnd;
        this->CalcWindowBounds(oh, ow, hStart, hEnd, wStart, wEnd);

        uint32_t curKH = hEnd - hStart;
        uint32_t curKW = wEnd - wStart;
        uint32_t ubRowElems = AlignUpElemsT<DTYPE_X>(curKW);
        uint32_t ubWindowSize = curKH * ubRowElems;

        if (ubWindowSize <= td->maxCount) {
            ProcessNoSplit(nc, hStart, curKH, wStart, curKW);
        } else if (ubRowElems <= td->maxCount) {
            ProcessSplitH(nc, hStart, curKH, wStart, curKW);
        } else {
            ProcessSplitW(nc, hStart, curKH, wStart, curKW);
        }

        this->outCount_++;

        if (this->outCount_ >= outBatchSize) {
            this->CopyOut();
        }
    }

    this->CopyOut();

    this->outputValQue_.FreeTensor(this->outputValLocal_);
    this->outputIdxQue_.FreeTensor(this->outputIdxLocal_);
}

// ============================================================================
// ProcessNoSplit
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::ProcessNoSplit(
    uint32_t ncIdx, uint32_t hStart, uint32_t curKH,
    uint32_t wStart, uint32_t curKW)
{
    Base::CopyInWindow(ncIdx, hStart, wStart, curKH, curKW);
    LocalTensor<T_X> inputLocal = Base::inputQue_.template DeQue<T_X>();

    uint32_t ubRowElems = AlignUpElemsT<T_X>(curKW);
    uint32_t dataCount = curKH * ubRowElems;

    CallComputeMaxChunkVF(inputLocal, dataCount, Base::outCount_);

    event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);

    int32_t flatIdx = ReadVFFlatIdx(inputLocal, Base::outCount_);
    int32_t realIdx = Base::FlatToRealIndex(flatIdx, ubRowElems, curKW, hStart, wStart);

    WriteMergedResult(Base::outCount_, ReadValAsFloat(Base::outCount_), realIdx);

    Base::inputQue_.FreeTensor(inputLocal);
}

// ============================================================================
// ProcessSplitH
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::ProcessSplitH(
    uint32_t ncIdx, uint32_t hStart, uint32_t curKH,
    uint32_t wStart, uint32_t curKW)
{
    uint32_t maxCount = Base::tilingData_->maxCount;
    uint32_t ubRowElems = AlignUpElemsT<T_X>(curKW);
    uint32_t rowsPerChunk = maxCount / ubRowElems;
    if (rowsPerChunk == 0) rowsPerChunk = 1;

    bool isFirstChunk = true;
    for (uint32_t hOff = 0; hOff < curKH; hOff += rowsPerChunk) {
        uint32_t chunkRows = rowsPerChunk;
        if (hOff + chunkRows > curKH) {
            chunkRows = curKH - hOff;
        }

        Base::CopyInWindow(ncIdx, hStart + hOff, wStart, chunkRows, curKW);
        LocalTensor<T_X> inputLocal = Base::inputQue_.template DeQue<T_X>();

        uint32_t dataCount = chunkRows * ubRowElems;

        if (isFirstChunk) {
            CallComputeMaxChunkVF(inputLocal, dataCount, Base::outCount_);
            event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventIDVToS);
            WaitFlag<HardEvent::V_S>(eventIDVToS);

            int32_t flatIdx = ReadVFFlatIdx(inputLocal, Base::outCount_);
            int32_t realIdx = Base::FlatToRealIndex(flatIdx, ubRowElems, curKW, hStart + hOff, wStart);
            WriteMergedResult(Base::outCount_, ReadValAsFloat(Base::outCount_), realIdx);

            isFirstChunk = false;
        } else {
            float histVal = ReadValAsFloat(Base::outCount_);
            int32_t histIdx = ReadFlatIdx(Base::outCount_);

            CallComputeMaxChunkVF(inputLocal, dataCount, Base::outCount_);
            event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventIDVToS);
            WaitFlag<HardEvent::V_S>(eventIDVToS);

            float curVal = ReadValAsFloat(Base::outCount_);
            int32_t curFlatIdx = ReadVFFlatIdx(inputLocal, Base::outCount_);
            int32_t curRealIdx = Base::FlatToRealIndex(curFlatIdx, ubRowElems, curKW, hStart + hOff, wStart);

            MergeChunkResult(curVal, curRealIdx, histVal, histIdx);
        }

        Base::inputQue_.FreeTensor(inputLocal);
    }
}

// ============================================================================
// ProcessSplitW -- extreme large window: split along W direction per row
// Each chunk covers a segment of W within a single row.
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dCompute<T_X, T_IDX>::ProcessSplitW(
    uint32_t ncIdx, uint32_t hStart, uint32_t curKH,
    uint32_t wStart, uint32_t curKW)
{
    uint32_t maxCount = Base::tilingData_->maxCount;
    uint32_t wInDim = Base::tilingData_->wInDim;

    // SPLIT_W: process one row (or partial row) at a time
    uint32_t elemsPerChunk = maxCount;  // already 32B-aligned from tiling

    bool isFirstChunk = true;

    for (uint32_t h = 0; h < curKH; ++h) {
        uint32_t curH = hStart + h;
        for (uint32_t wOff = 0; wOff < curKW; wOff += elemsPerChunk) {
            uint32_t chunkW = elemsPerChunk;
            if (wOff + chunkW > curKW) {
                chunkW = curKW - wOff;
            }

            // CopyIn: single row, chunkW elements
            Base::CopyInWindow(ncIdx, curH, wStart + wOff, 1, chunkW);
            LocalTensor<T_X> inputLocal = Base::inputQue_.template DeQue<T_X>();

            uint32_t ubRowElems = AlignUpElemsT<T_X>(chunkW);
            uint32_t dataCount = ubRowElems;

            if (isFirstChunk) {
                CallComputeMaxChunkVF(inputLocal, dataCount, Base::outCount_);
                event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
                SetFlag<HardEvent::V_S>(eventIDVToS);
                WaitFlag<HardEvent::V_S>(eventIDVToS);

                int32_t flatIdx = ReadVFFlatIdx(inputLocal, Base::outCount_);
                int32_t realIdx;
                if (flatIdx < 0 || flatIdx >= static_cast<int32_t>(chunkW)) {
                    realIdx = static_cast<int32_t>(curH * wInDim + wStart + wOff);
                } else {
                    realIdx = static_cast<int32_t>(curH * wInDim + wStart + wOff + (uint32_t)flatIdx);
                }
                WriteMergedResult(Base::outCount_, ReadValAsFloat(Base::outCount_), realIdx);

                isFirstChunk = false;
            } else {
                float histVal = ReadValAsFloat(Base::outCount_);
                int32_t histIdx = ReadFlatIdx(Base::outCount_);

                CallComputeMaxChunkVF(inputLocal, dataCount, Base::outCount_);
                event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
                SetFlag<HardEvent::V_S>(eventIDVToS);
                WaitFlag<HardEvent::V_S>(eventIDVToS);

                float curVal = ReadValAsFloat(Base::outCount_);
                int32_t curFlatIdx = ReadVFFlatIdx(inputLocal, Base::outCount_);

                int32_t curRealIdx;
                if (curFlatIdx < 0 || curFlatIdx >= static_cast<int32_t>(chunkW)) {
                    curRealIdx = static_cast<int32_t>(curH * wInDim + wStart + wOff);
                } else {
                    curRealIdx = static_cast<int32_t>(curH * wInDim + wStart + wOff + (uint32_t)curFlatIdx);
                }

                MergeChunkResult(curVal, curRealIdx, histVal, histIdx);
            }

            Base::inputQue_.FreeTensor(inputLocal);
        }
    }
}

} // namespace NsAdaptiveMaxPool2d

#endif // ADAPTIVE_MAX_POOL2D_COMPUTE_H
