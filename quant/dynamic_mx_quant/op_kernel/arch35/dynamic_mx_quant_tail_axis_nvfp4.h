/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DYNAMIC_MX_QUANT_TAIL_AXIS_NVFP4_H
#define DYNAMIC_MX_QUANT_TAIL_AXIS_NVFP4_H

#include "kernel_operator.h"
#include "dynamic_mx_quant_tilingdata.h"

namespace DynamicMxQuant {
using namespace AscendC;
namespace R = AscendC::Reg;

// Eight block16 reductions per full vector. The caller reserves one last
// vector (1..128 valid elements), so its masked operation is unconditional.
template <class T, uint16_t InfBits>
__aicore__ inline void Nvfp4Max(__ubuf__ T* x, __ubuf__ uint16_t* maxima, uint16_t fullLoops, uint32_t lastElements)
{
    __VEC_SCOPE__
    {
        R::RegTensor<T> src;
        R::RegTensor<uint16_t> bits, maxBits, absMask;
        R::Duplicate(absMask, uint16_t(0x7fff));
        R::UnalignRegForStore ureg;
        R::MaskReg finiteOrInf;
        auto inputMask = R::CreateMask<uint16_t, R::MaskPattern::ALL>();
        for (uint16_t i = 0; i < fullLoops; ++i) {
            R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE>(src, x, 128);
            R::And(bits, (R::RegTensor<uint16_t>&)src, absMask, inputMask);
            R::Compares<uint16_t, CMPMODE::LE>(finiteOrInf, bits, InfBits, inputMask);

            R::ReduceDataBlock<ReduceType::MAX>((R::RegTensor<int16_t>&)maxBits, (R::RegTensor<int16_t>&)bits,
                                                finiteOrInf);
            R::StoreUnAlign<uint16_t, R::PostLiteral::POST_MODE_UPDATE>(maxima, maxBits, ureg, 8);
        }
        const uint32_t lastBlocks = (lastElements + 15) / 16;
        inputMask = R::UpdateMask<uint16_t>(lastElements);
        R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE>(src, x, 128);
        R::And(bits, (R::RegTensor<uint16_t>&)src, absMask, inputMask);
        R::Compares<uint16_t, CMPMODE::LE>(finiteOrInf, bits, InfBits, inputMask);

        R::ReduceDataBlock<ReduceType::MAX>((R::RegTensor<int16_t>&)maxBits, (R::RegTensor<int16_t>&)bits, finiteOrInf);
        R::StoreUnAlign<uint16_t, R::PostLiteral::POST_MODE_UPDATE>(maxima, maxBits, ureg, lastBlocks);
        R::StoreUnAlignPost(maxima, ureg, 0);
    }
}

// Track a lane's column in a row without division inside the VF loop.
__simd_callee__ inline void Nvfp4AdvanceColumns(R::RegTensor<uint32_t>& column, uint32_t width, uint32_t advance)
{
    if (advance != 0) {
        R::RegTensor<uint32_t> next, wrapped;
        R::MaskReg overflow;
        auto all = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
        R::Adds(next, column, advance, all);
        R::Compares<uint32_t, CMPMODE::GE>(overflow, next, width, all);
        R::Adds(wrapped, next, uint32_t(0 - width), all);
        R::Select(column, wrapped, next, overflow);
    }
}

// Keep only public scale slots during VF2; reciprocal rows retain padded pitch.
__simd_callee__ inline void Nvfp4StoreCompactScales(__ubuf__ uint8_t*& dst, R::RegTensor<fp8_e4m3fn_t>& values,
                                                    R::RegTensor<uint32_t>& column, R::UnalignRegForStore& ureg,
                                                    R::MaskReg& valid, uint32_t rowBlocks, uint32_t outputBlocks,
                                                    uint32_t advance, uint32_t count)
{
    R::RegTensor<uint32_t> squeezed;
    R::RegTensor<uint16_t> packed16;
    R::RegTensor<uint8_t> packed8;
    R::MaskReg keep;
    R::Compares<uint32_t, CMPMODE::LT>(keep, column, outputBlocks, valid);
    R::Squeeze<uint32_t>(squeezed, (R::RegTensor<uint32_t>&)values, keep);
    R::Pack(packed16, squeezed);
    R::Pack(packed8, packed16);
    R::StoreUnAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE>(dst, packed8, ureg, count);
    Nvfp4AdvanceColumns(column, rowBlocks, advance);
}

// An empty signed MAX group produces 0x8000, a -0 marker after the Cast.
// Each FP32 lane computes one block's scale and stores one FP32 reciprocal.
// Even/odd input streams share its E2B broadcast across one block16.
template <class T, bool ZeroPadding = false, bool CompactScales = false>
__aicore__ inline void Nvfp4Scale(__ubuf__ uint16_t* maxima, __ubuf__ uint8_t* scales, __ubuf__ float* reciprocal,
                                  uint16_t fullLoops, uint32_t lastBlocks, float low, uint32_t rowBlocks,
                                  uint32_t realBlocks)
{
    const uint32_t columnStep = (ZeroPadding || CompactScales) ? 64 % rowBlocks : 0;
    const uint32_t outputBlocks = (realBlocks + 1) / 2 * 2;
    const uint32_t baseOutput = CompactScales ? 64 / rowBlocks * outputBlocks : 0;
    const uint32_t totalOutput = CompactScales ? (uint32_t(fullLoops) * 64 + lastBlocks) / rowBlocks * outputBlocks : 0;
    __VEC_SCOPE__
    {
        static constexpr R::CastTrait up{R::RegLayout::ZERO, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                         RoundMode::UNKNOWN};
        static constexpr R::CastTrait down{R::RegLayout::ZERO, R::SatMode::SAT, R::MaskMergeMode::ZEROING,
                                           RoundMode::CAST_RINT};
        R::RegTensor<T> source;
        R::RegTensor<float> amax, one, lower, used, scale, largest, back, inv;
        R::RegTensor<uint32_t> canonicalNan;
        R::RegTensor<fp8_e4m3fn_t> s8;
        R::Duplicate(one, 1.0f);
        R::Duplicate(lower, low);
        R::Duplicate(canonicalNan, uint32_t(0x7fc00000));
        R::Duplicate(largest, 448.0f);
        __ubuf__ T* maxPtr = (__ubuf__ T*)maxima;
        R::MaskReg nonZero, allNan;
        auto mask = R::CreateMask<float, R::MaskPattern::ALL>();
        auto storeMask = R::CreateMask<uint8_t, R::MaskPattern::ALL>();
        R::RegTensor<uint32_t> column, zero;
        R::MaskReg realScale;
        R::UnalignRegForStore scaleUreg;
        uint32_t position = 0;
        uint32_t written = 0;
        if constexpr (ZeroPadding || CompactScales) {
            R::Duplicate(zero, uint32_t(0));
            R::Arange((R::RegTensor<int32_t>&)column, int32_t(0));
            if (rowBlocks < 64) {
                R::RegTensor<uint32_t> width, quotient;
                R::Duplicate(width, rowBlocks);
                R::Div(quotient, column, width, mask);
                R::Mul(quotient, quotient, width, mask);
                R::Sub(column, column, quotient, mask);
            }
        }
        for (uint16_t i = 0; i < fullLoops; ++i) {
            R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE, R::LoadDist::DIST_UNPACK_B16>(source, maxPtr, 64);
            R::Cast<float, T, up>(amax, source, mask);
            R::Compares<uint32_t, CMPMODE::NE>(nonZero, (R::RegTensor<uint32_t>&)amax, uint32_t(0), mask);
            R::Compares<uint32_t, CMPMODE::EQ>(allNan, (R::RegTensor<uint32_t>&)amax, uint32_t(0x80000000), mask);
            // NVFP4 multiplies by the FP32 reciprocal of six (0x3e2aaaab).
            // Apply the maxLowBound extension before the same multiplication.
            R::Max(used, amax, lower, mask);
            R::Muls(scale, used, 0x1.555556p-3f, nonZero);
            R::Min(scale, scale, largest, mask);
            R::Select(scale, (R::RegTensor<float>&)canonicalNan, scale, allNan);
            if constexpr (ZeroPadding) {
                R::Compares<uint32_t, CMPMODE::LT>(realScale, column, realBlocks, mask);
                R::Select(scale, scale, (R::RegTensor<float>&)zero, realScale);
            }
            R::Cast<fp8_e4m3fn_t, float, down>(s8, scale, mask);
            if constexpr (CompactScales) {
                const uint32_t next = position + columnStep;
                const bool wraps = next >= rowBlocks;
                const uint32_t wrapped = wraps ? next - rowBlocks : next;
                const uint32_t before = position < outputBlocks ? position : outputBlocks;
                const uint32_t after = wrapped < outputBlocks ? wrapped : outputBlocks;
                const uint32_t count = baseOutput + (wraps ? outputBlocks : 0) + after - before;
                Nvfp4StoreCompactScales(scales, s8, column, scaleUreg, mask, rowBlocks, outputBlocks, columnStep,
                                        count);
                position = wrapped;
                written += count;
            } else {
                R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
                    scales, (R::RegTensor<uint8_t>&)s8, 64, storeMask);
                if constexpr (ZeroPadding) {
                    Nvfp4AdvanceColumns(column, rowBlocks, columnStep);
                }
            }
            R::Cast<float, fp8_e4m3fn_t, up>(back, s8, mask);
            R::Div(inv, one, back, nonZero);
            R::StoreAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_NORM>(reciprocal, inv, 64, mask);
        }
        uint32_t bytesMask = ((lastBlocks + 1) / 2 * 2) * 4;
        mask = R::UpdateMask<float>(lastBlocks);
        storeMask = R::UpdateMask<uint8_t>(bytesMask);
        R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE, R::LoadDist::DIST_UNPACK_B16>(source, maxPtr, 64);
        R::Cast<float, T, up>(amax, source, mask);
        R::Compares<uint32_t, CMPMODE::NE>(nonZero, (R::RegTensor<uint32_t>&)amax, uint32_t(0), mask);
        R::Compares<uint32_t, CMPMODE::EQ>(allNan, (R::RegTensor<uint32_t>&)amax, uint32_t(0x80000000), mask);
        // NVFP4 multiplies by the FP32 reciprocal of six (0x3e2aaaab).
        // Apply the maxLowBound extension before the same multiplication.
        R::Max(used, amax, lower, mask);
        R::Muls(scale, used, 0x1.555556p-3f, nonZero);
        R::Min(scale, scale, largest, mask);
        R::Select(scale, (R::RegTensor<float>&)canonicalNan, scale, allNan);
        if constexpr (ZeroPadding) {
            R::Compares<uint32_t, CMPMODE::LT>(realScale, column, realBlocks, mask);
            R::Select(scale, scale, (R::RegTensor<float>&)zero, realScale);
        }
        R::Cast<fp8_e4m3fn_t, float, down>(s8, scale, mask);
        if constexpr (CompactScales) {
            Nvfp4StoreCompactScales(scales, s8, column, scaleUreg, mask, rowBlocks, outputBlocks, 0,
                                    totalOutput - written);
            R::StoreUnAlignPost(scales, scaleUreg, 0);
        } else {
            R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
                scales, (R::RegTensor<uint8_t>&)s8, 64, storeMask);
        }
        R::Cast<float, fp8_e4m3fn_t, up>(back, s8, mask);
        R::Div(inv, one, back, nonZero);
        R::StoreAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_NORM>(reciprocal, inv, 64, mask);
    }
}

template <R::RegLayout Layout = R::RegLayout::ZERO>
__simd_callee__ inline void Nvfp4ToBf16(R::RegTensor<bfloat16_t>& intermediate, R::RegTensor<float>& value,
                                        R::RegTensor<float>& inv, R::MaskReg& mask)
{
    static constexpr R::CastTrait toBf16{Layout, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
    R::RegTensor<float> scaled;
    R::RegTensor<uint32_t> lowMask, stickyBit, discarded, prepared;
    R::MaskReg hasDiscarded;
    R::Duplicate(lowMask, uint32_t(0xffff));
    R::Duplicate(stickyBit, uint32_t(0x10000));
    R::Mul(scaled, value, inv, mask);
    // E2M1 values and midpoints have an even BF16 low bit. Preserve discarded
    // FP32 bits as an odd BF16 low bit to retain the side of every boundary.
    // The final E2M1 Cast still selects rint/round/floor; +/-0 and Inf are exact.
    R::And(discarded, (R::RegTensor<uint32_t>&)scaled, lowMask, mask);
    R::Compares<uint32_t, CMPMODE::NE>(hasDiscarded, discarded, uint32_t(0), mask);
    R::Or(prepared, (R::RegTensor<uint32_t>&)scaled, stickyBit, mask);
    R::Select(prepared, prepared, (R::RegTensor<uint32_t>&)scaled, hasDiscarded);
    R::Cast<bfloat16_t, float, toBf16>(intermediate, (R::RegTensor<float>&)prepared, mask);
}

// Load 128 source values once, then compute independent even/odd FP32 streams.
// Both streams use the same eight FP32 block reciprocals, each broadcast eight times.
template <class T, RoundMode Mode>
__aicore__ inline void Nvfp4Quantize(__ubuf__ T* x, __ubuf__ float* reciprocal, __ubuf__ uint8_t* packed,
                                     uint16_t fullLoops, uint32_t lastElements)
{
    __VEC_SCOPE__
    {
        static constexpr R::CastTrait even{R::RegLayout::ZERO, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                           RoundMode::UNKNOWN};
        static constexpr R::CastTrait odd{R::RegLayout::ONE, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                          RoundMode::UNKNOWN};
        static constexpr R::CastTrait toFp4{R::RegLayout::ZERO, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING, Mode};
        R::RegTensor<T> source;
        R::RegTensor<float> inv, valueEven, valueOdd;
        R::RegTensor<bfloat16_t> bfEven, bfOdd, six;
        R::Duplicate((R::RegTensor<uint16_t>&)six, uint16_t(0x40c0));
        R::MaskReg resultNan;
        R::RegTensor<fp4x2_e2m1_t> output;
        auto mask16 = R::CreateMask<uint16_t, R::MaskPattern::ALL>();
        auto mask32 = R::CreateMask<float, R::MaskPattern::ALL>();
        auto storeMask = R::CreateMask<uint8_t, R::MaskPattern::ALL>();
        for (uint16_t i = 0; i < fullLoops; ++i) {
            R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE>(source, x, 128);
            R::LoadAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::LoadDist::DIST_E2B_B32>(inv, reciprocal, 8);
            R::Cast<float, T, even>(valueEven, source, mask16);
            R::Cast<float, T, odd>(valueOdd, source, mask16);
            Nvfp4ToBf16<>(bfEven, valueEven, inv, mask32);
            Nvfp4ToBf16<R::RegLayout::ONE>(bfOdd, valueOdd, inv, mask32);
            R::Or((R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfOdd,
                  mask32);
            R::Compare<bfloat16_t, CMPMODE::NE>(resultNan, bfEven, bfEven, mask16);
            R::Select(bfEven, six, bfEven, resultNan);
            R::Cast<fp4x2_e2m1_t, bfloat16_t, toFp4>(output, bfEven, mask16);
            R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
                packed, (R::RegTensor<uint8_t>&)output, 64, storeMask);
        }
        uint32_t pairs = lastElements / 2;
        uint32_t bytesMask = lastElements * 2;
        mask16 = R::UpdateMask<uint16_t>(lastElements);
        mask32 = R::UpdateMask<float>(pairs);
        storeMask = R::UpdateMask<uint8_t>(bytesMask);
        R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE>(source, x, 128);
        R::LoadAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::LoadDist::DIST_E2B_B32>(inv, reciprocal, 8);
        R::Cast<float, T, even>(valueEven, source, mask16);
        R::Cast<float, T, odd>(valueOdd, source, mask16);
        Nvfp4ToBf16<>(bfEven, valueEven, inv, mask32);
        Nvfp4ToBf16<R::RegLayout::ONE>(bfOdd, valueOdd, inv, mask32);
        R::Or((R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfOdd, mask32);
        R::Compare<bfloat16_t, CMPMODE::NE>(resultNan, bfEven, bfEven, mask16);
        R::Select(bfEven, six, bfEven, resultNan);
        R::Cast<fp4x2_e2m1_t, bfloat16_t, toFp4>(output, bfEven, mask16);
        R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
            packed, (R::RegTensor<uint8_t>&)output, 64, storeMask);
    }
}

// One grid;32-aligned segments are dense and other input rows pad to64 elements.
template <class T>
class DynamicMxQuantTailAxisNvfp4 {
    struct Batch {
        int64_t row, column;
        uint32_t rows, columns, pitch;
    };

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale, const DynamicMxQuantNvfp4TilingData* data)
    {
        data_ = data;
        const uint32_t blocks = data->ubBlockNum;
        pipe_.InitBuffer(xQueue_, 2, blocks * 16 * sizeof(T));
        pipe_.InitBuffer(yQueue_, 2, blocks * 8);
        const uint32_t scaleSlots = data->columnTiles == 0 && (data->k / 16) % 2 != 0 ? blocks * 2 : blocks;
        pipe_.InitBuffer(scaleQueue_, 2, scaleSlots);
        pipe_.InitBuffer(maximaBuffer_, blocks * sizeof(uint16_t));
        pipe_.InitBuffer(reciprocalBuffer_, blocks * sizeof(float));
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        y_.SetGlobalBuffer(y);
        scale_.SetGlobalBuffer(scale);
    }
    template <uint64_t Mode>
    __aicore__ inline void Process()
    {
        if (data_->rows == 0 || data_->k == 0) {
            return;
        }
        if (data_->columnTiles == 0) {
            ProcessFlat<Mode>();
            return;
        }
        const int64_t core = GetBlockIdx();
        const int64_t rowTile = core / data_->columnTiles;
        const int64_t colTile = core % data_->columnTiles;
        const int64_t rowSize = data_->rows / data_->rowTiles;
        const int64_t extraRows = data_->rows % data_->rowTiles;
        const int64_t rowBegin = rowTile * rowSize + (rowTile < extraRows ? rowTile : extraRows);
        const int64_t rowEnd = rowBegin + rowSize + (rowTile < extraRows ? 1 : 0);
        const int64_t units = (data_->k - 1) / 512 + 1;
        const int64_t colSize = units / data_->columnTiles;
        const int64_t extraCols = units % data_->columnTiles;
        const int64_t firstUnit = colTile * colSize + (colTile < extraCols ? colTile : extraCols);
        const int64_t lastUnit = firstUnit + colSize + (colTile < extraCols ? 1 : 0);
        const int64_t colBegin = firstUnit * 512;
        const int64_t colEnd = colTile + 1 == data_->columnTiles ? data_->k : lastUnit * 512;
        const uint32_t capacity = data_->ubBlockNum * 16;
        for (int64_t column = colBegin; column < colEnd; column += capacity) {
            const uint32_t columns = colEnd - column < capacity ? colEnd - column : capacity;
            const uint32_t pitch = columns % 32 == 0 ? columns : (columns + 63) / 64 * 64;
            // DataCopyExtParams GM strides are uint32_t. A single-row tile
            // also covers very wide inputs whose inter-row stride cannot fit.
            const uint32_t batchRows = (data_->k - columns) > int64_t(0xffffffffU) / 2 ? 1 : capacity / pitch;
            const int64_t loopNum = (rowEnd - rowBegin - 1) / batchRows + 1;
            int64_t row = rowBegin;
            Batch current = NextBatch(row, rowEnd, column, columns, pitch, batchRows);
            CopyIn(current);
            for (int64_t i = 0; i < loopNum - 1; ++i) {
                Batch next = NextBatch(row, rowEnd, column, columns, pitch, batchRows);
                CopyIn(next);
                Compute<Mode>(current);
                CopyOut(current);
                current = next;
            }
            Compute<Mode>(current);
            CopyOut(current);
        }
    }

private:
    __aicore__ static inline void Nvfp4Block16ScaleLayout(__ubuf__ uint8_t* raw, uint32_t count, uint16_t blocks,
                                                          uint16_t stride, uint16_t rawStride, uint16_t firstColumn,
                                                          bool reverse)
    {
        __VEC_SCOPE__
        {
            R::RegTensor<uint16_t> lane, q, z, row, col, index, product, values, zero, rowWidth, rawWidth;
            R::Arange((R::RegTensor<int16_t>&)lane, int16_t(0));
            R::Duplicate(zero, uint16_t(0));
            R::Duplicate(rowWidth, stride);
            R::Duplicate(rawWidth, rawStride);
            const uint32_t windows = (count + 127) / 128;
            for (uint16_t step = 0; step < windows; ++step) {
                const uint32_t start = (reverse ? windows - step - 1 : step) * 128;
                uint32_t remaining = count - start;
                auto valid = R::UpdateMask<uint16_t>(remaining);
                R::Adds(q, lane, uint16_t(start), valid);
                R::Adds(z, q, firstColumn, valid);
                R::Div(row, z, rowWidth, valid);
                R::Mul(product, row, rowWidth, valid);
                R::Sub(col, z, product, valid);
                R::Mul(index, row, rawWidth, valid);
                R::Add(index, index, col, valid);
                R::Adds(index, index, uint16_t(0 - firstColumn), valid);
                R::MaskReg realScale;
                R::Compares<uint16_t, CMPMODE::LT>(realScale, col, blocks, valid);
                R::DataCopyGather(values, raw, index, realScale);
                R::Select(values, values, zero, realScale);
                uint32_t bytes = (count - start < 128 ? count - start : 128) * 2;
                auto storeMask = R::UpdateMask<uint8_t>(bytes);
                R::StoreAlign<uint8_t, R::StoreDist::DIST_PACK_B16>(raw + start, (R::RegTensor<uint8_t>&)values,
                                                                    storeMask);
            }
        }
    }

    struct FlatBatch {
        int64_t first;
        uint32_t blocks;
    };
    __aicore__ inline FlatBatch NextFlatBatch(int64_t& cursor, int64_t end)
    {
        const uint32_t blocks = end - cursor < data_->ubBlockNum ? end - cursor : data_->ubBlockNum;
        FlatBatch batch{cursor, blocks};
        cursor += blocks;
        return batch;
    }
    __aicore__ inline void CopyInFlat(const FlatBatch& batch)
    {
        auto x = xQueue_.AllocTensor<T>();
        DataCopyPad(x, x_[batch.first * 16], DataCopyExtParams{1, batch.blocks * 32, 0, 0, 0},
                    DataCopyPadExtParams<T>{true, 0, 0, 0});
        xQueue_.EnQue(x);
    }
    template <uint64_t Mode>
    __aicore__ inline void ComputeFlat(const FlatBatch& batch)
    {
        const uint32_t elements = batch.blocks * 16;
        Compute<Mode>(Batch{0, 0, 1, elements, elements}, batch.first);
    }
    __aicore__ inline void CopyOutFlat(const FlatBatch& batch)
    {
        auto y = yQueue_.DeQue<uint8_t>();
        auto scale = scaleQueue_.DeQue<uint8_t>();
        const int64_t rowBlocks = data_->k / 16;
        const int64_t scaleStart = batch.first / rowBlocks * data_->scaleStride + batch.first % rowBlocks;
        uint32_t scaleBytes = batch.blocks;
        if (rowBlocks % 2 != 0) {
            scaleBytes += (batch.first + batch.blocks) / rowBlocks - batch.first / rowBlocks;
        }
        DataCopyPad(y_[batch.first * 8], y, DataCopyExtParams{1, batch.blocks * 8, 0, 0, 0});
        DataCopyPad(scale_[scaleStart], scale, DataCopyExtParams{1, scaleBytes, 0, 0, 0});
        yQueue_.FreeTensor(y);
        scaleQueue_.FreeTensor(scale);
    }
    template <uint64_t Mode>
    __aicore__ inline void ProcessFlat()
    {
        const int64_t total = data_->rows * (data_->k / 16);
        const int64_t tasks = (total + 31) / 32;
        const int64_t core = GetBlockIdx();
        const int64_t perCore = tasks / data_->rowTiles;
        const int64_t extra = tasks % data_->rowTiles;
        const int64_t first = core * perCore + (core < extra ? core : extra);
        const int64_t last = first + perCore + (core < extra ? 1 : 0);
        int64_t cursor = first * 32;
        const int64_t end = last * 32 < total ? last * 32 : total;
        if (cursor >= end) {
            return;
        }
        FlatBatch current = NextFlatBatch(cursor, end);
        CopyInFlat(current);
        for (; cursor < end;) {
            FlatBatch next = NextFlatBatch(cursor, end);
            CopyInFlat(next);
            ComputeFlat<Mode>(current);
            CopyOutFlat(current);
            current = next;
        }
        ComputeFlat<Mode>(current);
        CopyOutFlat(current);
    }

    __aicore__ inline Batch NextBatch(int64_t& row, int64_t end, int64_t column, uint32_t columns, uint32_t pitch,
                                      uint32_t limit)
    {
        const uint32_t rows = end - row < limit ? end - row : limit;
        Batch batch{row, column, rows, columns, pitch};
        row += rows;
        return batch;
    }
    __aicore__ inline bool IsContiguous(const Batch& batch)
    {
        return batch.columns == data_->k && batch.pitch == batch.columns;
    }
    __aicore__ inline void CopyIn(const Batch& batch)
    {
        auto x = xQueue_.AllocTensor<T>();
        const int64_t offset = batch.row * data_->k + batch.column;
        if (IsContiguous(batch)) {
            DataCopyPad(x, x_[offset], DataCopyExtParams{1, batch.rows * batch.columns * 2, 0, 0, 0},
                        DataCopyPadExtParams<T>{true, 0, 0, 0});
        } else {
            const uint32_t padding = batch.pitch - batch.columns;
            const uint32_t aligned = padding <= 16 ? batch.pitch : (batch.columns + 15) / 16 * 16;
            union {
                uint16_t bits;
                T value;
            } nan;
            nan.bits = 0x7fff;
            // FP16/BF16 explicit right padding is limited to 16 elements.
            // A further 32B gap is pre-filled with NaN before the DMA.
            if (aligned != batch.pitch) {
                auto bits = x.template ReinterpretCast<uint16_t>();
                Duplicate<uint16_t>(bits, uint16_t(0x7fff), batch.rows * batch.pitch);
                event_t event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
                SetFlag<HardEvent::V_MTE2>(event);
                WaitFlag<HardEvent::V_MTE2>(event);
            }
            const uint32_t srcStride = batch.rows == 1 ? 0 : uint32_t((data_->k - batch.columns) * 2);
            DataCopyPad(
                x, x_[offset],
                DataCopyExtParams{uint16_t(batch.rows), batch.columns * 2, srcStride, (batch.pitch - aligned) / 16, 0},
                DataCopyPadExtParams<T>{true, 0, uint8_t(aligned - batch.columns), nan.value});
        }
        xQueue_.EnQue(x);
    }
    template <uint64_t Mode>
    __aicore__ inline void Compute(const Batch& batch, int64_t flatFirst = -1)
    {
        auto x = xQueue_.DeQue<T>();
        auto y = yQueue_.AllocTensor<uint8_t>();
        auto scale = scaleQueue_.AllocTensor<uint8_t>();
        auto maxima = maximaBuffer_.Get<uint16_t>();
        auto inv = reciprocalBuffer_.Get<float>();
        const uint32_t elements = batch.rows * batch.pitch;
        const uint32_t blocks = elements / 16;
        const uint16_t elementLoops = (elements - 1) / 128;
        const uint16_t scaleLoops = (blocks - 1) / 64;
        const uint32_t tail = elements - uint32_t(elementLoops) * 128;
        const uint32_t lastBlocks = blocks - uint32_t(scaleLoops) * 64;
        const uint32_t realBlocks = (batch.columns + 15) / 16;
        constexpr uint16_t infBits = IsSameType<T, half>::value ? 0x7c00 : 0x7f80;
        constexpr RoundMode roundMode = Mode == 0 ? RoundMode::CAST_ROUND :
                                                    (Mode == 1 ? RoundMode::CAST_FLOOR : RoundMode::CAST_RINT);
        Nvfp4Max<T, infBits>((__ubuf__ T*)x.GetPhyAddr(), (__ubuf__ uint16_t*)maxima.GetPhyAddr(), elementLoops, tail);
        if (realBlocks == batch.pitch / 16) {
            Nvfp4Scale<T, false, false>((__ubuf__ uint16_t*)maxima.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
                                        (__ubuf__ float*)inv.GetPhyAddr(), scaleLoops, lastBlocks, data_->maxLowBound,
                                        batch.pitch / 16, realBlocks);
        } else if ((realBlocks + 1) / 2 * 2 == batch.pitch / 16) {
            Nvfp4Scale<T, true, false>((__ubuf__ uint16_t*)maxima.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
                                       (__ubuf__ float*)inv.GetPhyAddr(), scaleLoops, lastBlocks, data_->maxLowBound,
                                       batch.pitch / 16, realBlocks);
        } else {
            Nvfp4Scale<T, true, true>((__ubuf__ uint16_t*)maxima.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
                                      (__ubuf__ float*)inv.GetPhyAddr(), scaleLoops, lastBlocks, data_->maxLowBound,
                                      batch.pitch / 16, realBlocks);
        }
        Nvfp4Quantize<T, roundMode>((__ubuf__ T*)x.GetPhyAddr(), (__ubuf__ float*)inv.GetPhyAddr(),
                                    (__ubuf__ uint8_t*)y.GetPhyAddr(), elementLoops, tail);
        // Layout is a V producer and must precede scaleQueue's V->MTE3 fence.
        if (data_->columnTiles == 0 && flatFirst >= 0 && (data_->k / 16) % 2 != 0) {
            const int64_t rowBlocks = data_->k / 16;
            const uint32_t scaleBytes = blocks + (flatFirst + blocks) / rowBlocks - flatFirst / rowBlocks;
            Nvfp4Block16ScaleLayout((__ubuf__ uint8_t*)scale.GetPhyAddr(), scaleBytes, uint16_t(rowBlocks),
                                    uint16_t(data_->scaleStride), uint16_t(rowBlocks), uint16_t(flatFirst % rowBlocks),
                                    true);
        }
        xQueue_.FreeTensor(x);
        yQueue_.EnQue(y);
        scaleQueue_.EnQue(scale);
    }
    __aicore__ inline void CopyOut(const Batch& batch)
    {
        auto y = yQueue_.DeQue<uint8_t>();
        auto scale = scaleQueue_.DeQue<uint8_t>();
        const int64_t yOffset = (batch.row * data_->k + batch.column) / 2;
        const int64_t scaleOffset = batch.row * data_->scaleStride + batch.column / 16;
        const uint32_t scaleBytes = ((batch.columns + 15) / 16 + 1) / 2 * 2;
        if (IsContiguous(batch)) {
            DataCopyPad(y_[yOffset], y, DataCopyExtParams{1, batch.rows * batch.columns / 2, 0, 0, 0});
            DataCopyPad(scale_[scaleOffset], scale, DataCopyExtParams{1, batch.rows * scaleBytes, 0, 0, 0});
        } else {
            const DataCopyExtParams yParams{uint16_t(batch.rows), batch.columns / 2, 0,
                                            batch.rows == 1 ? 0 : uint32_t((data_->k - batch.columns) / 2), 0};
            if (batch.pitch % 64 == 0) {
                // A 32B y row stride lets MTE3 skip the padded tail directly.
                DataCopyPad(y_[yOffset], y, yParams);
            } else {
                // This32-aligned segment has no y padding.
                DataCopyPad<uint8_t, PaddingMode::Compact>(y_[yOffset], y, yParams);
            }
            DataCopyPad<uint8_t, PaddingMode::Compact>(
                scale_[scaleOffset], scale,
                DataCopyExtParams{uint16_t(batch.rows), scaleBytes, 0,
                                  batch.rows == 1 ? 0 : uint32_t(data_->scaleStride - scaleBytes), 0});
        }
        yQueue_.FreeTensor(y);
        scaleQueue_.FreeTensor(scale);
    }
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> xQueue_;
    TQue<QuePosition::VECOUT, 2> yQueue_, scaleQueue_;
    TBuf<QuePosition::VECCALC> maximaBuffer_, reciprocalBuffer_;
    GlobalTensor<T> x_;
    GlobalTensor<uint8_t> y_, scale_;
    const DynamicMxQuantNvfp4TilingData* data_;
};
} // namespace DynamicMxQuant
#endif
