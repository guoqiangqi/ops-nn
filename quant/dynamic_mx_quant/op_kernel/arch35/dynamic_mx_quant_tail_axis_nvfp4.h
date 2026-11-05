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

// An empty signed MAX group produces 0x8000, a -0 marker after the Cast.
// Each FP32 lane computes one block's scale and stores one FP32 reciprocal.
// Even/odd input streams share its E2B broadcast across one block16.
template <class T>
__aicore__ inline void Nvfp4Scale(__ubuf__ uint16_t* maxima, __ubuf__ uint8_t* scales, __ubuf__ float* reciprocal,
                                  uint16_t fullLoops, uint32_t lastBlocks, float low)
{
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
            R::Cast<fp8_e4m3fn_t, float, down>(s8, scale, mask);
            R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
                scales, (R::RegTensor<uint8_t>&)s8, 64, storeMask);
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
        R::Cast<fp8_e4m3fn_t, float, down>(s8, scale, mask);
        R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
            scales, (R::RegTensor<uint8_t>&)s8, 64, storeMask);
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

struct Nvfp4VfParams {
    uint16_t elementLoops, scaleLoops;
    uint32_t lastElements, lastBlocks;
};
template <class Batch>
__aicore__ inline Nvfp4VfParams Nvfp4GetVfParams(const Batch& batch)
{
    Nvfp4VfParams params;
    params.elementLoops = (batch.elements - 1) / 128;
    params.lastElements = batch.elements - params.elementLoops * 128;
    params.scaleLoops = (batch.blocks - 1) / 64;
    params.lastBlocks = batch.blocks - params.scaleLoops * 64;
    return params;
}
// Shared buffers and queue lifecycle. Batch planning and scale layout remain
// in the callers; the three numerical VF bodies are unchanged.
template <class T>
class Nvfp4Pipeline {
protected:
    struct ComputeBuffers {
        LocalTensor<T> x;
        LocalTensor<uint8_t> y, scale;
    };
    __aicore__ inline void InitBuffers(GM_ADDR x, GM_ADDR y, GM_ADDR scale, uint32_t blocks, uint32_t scaleSlots)
    {
        pipe_.InitBuffer(xQueue_, BUFFER_COUNT, blocks * 16 * sizeof(T));
        pipe_.InitBuffer(yQueue_, BUFFER_COUNT, blocks * 8 * sizeof(uint8_t));
        pipe_.InitBuffer(scaleQueue_, BUFFER_COUNT, scaleSlots * sizeof(uint8_t));
        pipe_.InitBuffer(maximaBuffer_, blocks * sizeof(uint16_t));
        pipe_.InitBuffer(reciprocalBuffer_, blocks * sizeof(float));
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        y_.SetGlobalBuffer(y);
        scale_.SetGlobalBuffer(scale);
    }
    __aicore__ inline void CopyInContiguous(int64_t offset, uint32_t elements)
    {
        auto x = xQueue_.AllocTensor<T>();
        DataCopyPad(x, x_[offset], DataCopyExtParams{1, elements * 2, 0, 0, 0}, DataCopyPadExtParams<T>{true, 0, 0, 0});
        xQueue_.EnQue(x);
    }
    template <int Mode>
    __aicore__ inline ComputeBuffers ComputeValues(const Nvfp4VfParams& params, float low)
    {
        auto x = xQueue_.DeQue<T>();
        auto y = yQueue_.AllocTensor<uint8_t>();
        auto scale = scaleQueue_.AllocTensor<uint8_t>();
        auto maxima = maximaBuffer_.Get<uint16_t>();
        auto inv = reciprocalBuffer_.Get<float>();
        constexpr uint16_t infBits = IsSameType<T, half>::value ? 0x7c00 : 0x7f80;
        constexpr RoundMode roundMode = Mode == 0 ? RoundMode::CAST_ROUND :
                                                    (Mode == 1 ? RoundMode::CAST_FLOOR : RoundMode::CAST_RINT);
        Nvfp4Max<T, infBits>((__ubuf__ T*)x.GetPhyAddr(), (__ubuf__ uint16_t*)maxima.GetPhyAddr(), params.elementLoops,
                             params.lastElements);
        Nvfp4Scale<T>((__ubuf__ uint16_t*)maxima.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
                      (__ubuf__ float*)inv.GetPhyAddr(), params.scaleLoops, params.lastBlocks, low);
        Nvfp4Quantize<T, roundMode>((__ubuf__ T*)x.GetPhyAddr(), (__ubuf__ float*)inv.GetPhyAddr(),
                                    (__ubuf__ uint8_t*)y.GetPhyAddr(), params.elementLoops, params.lastElements);
        return {x, y, scale};
    }
    __aicore__ inline void CommitOutputs(ComputeBuffers& buffers)
    {
        xQueue_.FreeTensor(buffers.x);
        yQueue_.EnQue(buffers.y);
        scaleQueue_.EnQue(buffers.scale);
    }
    template <bool CompactScale>
    __aicore__ inline void CopyOut(uint16_t rows, int64_t yOffset, uint32_t yBytes, int64_t scaleOffset,
                                   uint32_t scaleBytes)
    {
        auto y = yQueue_.DeQue<uint8_t>();
        auto scale = scaleQueue_.DeQue<uint8_t>();
        DataCopyPad(y_[yOffset], y, DataCopyExtParams{rows, yBytes, 0, 0, 0});
        if constexpr (CompactScale) {
            DataCopyPad<uint8_t, PaddingMode::Compact>(scale_[scaleOffset], scale,
                                                       DataCopyExtParams{rows, scaleBytes, 0, 0, 0});
        } else {
            DataCopyPad(scale_[scaleOffset], scale, DataCopyExtParams{rows, scaleBytes, 0, 0, 0});
        }
        yQueue_.FreeTensor(y);
        scaleQueue_.FreeTensor(scale);
    }
    static constexpr int32_t BUFFER_COUNT = 2;
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_COUNT> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_COUNT> yQueue_, scaleQueue_;
    TBuf<QuePosition::VECCALC> maximaBuffer_, reciprocalBuffer_;
    GlobalTensor<T> x_;
    GlobalTensor<uint8_t> y_, scale_;
};

template <class T>
class DynamicMxQuantTailAxisNvfp4 : private Nvfp4Pipeline<T> {
    struct Batch {
        int64_t xOffset, yOffset, scaleOffset;
        uint32_t elements, blocks, scaleBytes;
    };

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale, const DynamicMxQuantNvfp4TilingData* data)
    {
        data_ = data;
        this->InitBuffers(x, y, scale, data->ubBlockNum, data->ubBlockNum);
    }
    template <uint64_t RoundModeKey>
    __aicore__ inline void Process()
    {
        ProcessBatches<RoundModeKey>();
    }

private:
    __aicore__ inline Batch NextRowBatch(int64_t& cursor, int64_t end)
    {
        int64_t tasks = end - cursor;
        if (tasks > data_->ubBlockNum / 32)
            tasks = data_->ubBlockNum / 32;
        Batch batch;
        const int64_t row = cursor / data_->tasksPerRow;
        const int64_t taskInRow = cursor % data_->tasksPerRow;
        if (tasks > data_->tasksPerRow - taskInRow)
            tasks = data_->tasksPerRow - taskInRow;
        const int64_t first = taskInRow * 32;
        int64_t elements = data_->k - first * 16;
        if (elements > tasks * 512)
            elements = tasks * 512;
        batch.xOffset = row * data_->k + first * 16;
        batch.yOffset = row * (data_->k / 2) + first * 8;
        batch.scaleOffset = row * data_->scaleStride + first;
        batch.elements = elements;
        batch.blocks = (elements + 15) / 16;
        batch.scaleBytes = (batch.blocks + 1) / 2 * 2;
        cursor += tasks;
        return batch;
    }
    __aicore__ inline void CopyIn(const Batch& batch) { this->CopyInContiguous(batch.xOffset, batch.elements); }
    template <int Mode>
    __aicore__ inline void Compute(const Nvfp4VfParams& params)
    {
        auto buffers = this->template ComputeValues<Mode>(params, data_->maxLowBound);
        this->CommitOutputs(buffers);
    }
    __aicore__ inline void CopyOut(const Batch& batch)
    {
        Nvfp4Pipeline<T>::template CopyOut<false>(1, batch.yOffset, batch.elements / 2, batch.scaleOffset,
                                                  batch.scaleBytes);
    }
    // Dense input: fixed-size batches share all VF and DMA lengths. Only
    // offsets advance in the steady loop; a partial batch is handled once.
    template <int Mode>
    __aicore__ inline void ProcessDense(int64_t startTask, int64_t endTask)
    {
        const int64_t firstBlock = startTask * 32;
        const int64_t endBlock = endTask * 32 < data_->rows * data_->blocks ? endTask * 32 :
                                                                              data_->rows * data_->blocks;
        const uint32_t capacity = data_->ubBlockNum;
        const int64_t fullBatches = (endBlock - firstBlock) / capacity;
        const uint32_t tailBlocks = (endBlock - firstBlock) % capacity;
        Batch current{firstBlock * 16, firstBlock * 8, firstBlock, capacity * 16, capacity, capacity};
        if (fullBatches == 0) {
            current.elements = tailBlocks * 16;
            current.blocks = tailBlocks;
            current.scaleBytes = (tailBlocks + 1) / 2 * 2;
            CopyIn(current);
            Compute<Mode>(Nvfp4GetVfParams(current));
            CopyOut(current);
            return;
        }
        const Nvfp4VfParams fullParams = Nvfp4GetVfParams(current);
        CopyIn(current);
        for (int64_t i = 1; i < fullBatches; ++i) {
            Batch next = current;
            next.xOffset += capacity * 16;
            next.yOffset += capacity * 8;
            next.scaleOffset += capacity;
            CopyIn(next);
            Compute<Mode>(fullParams);
            CopyOut(current);
            current = next;
        }
        if (tailBlocks != 0) {
            Batch tail{current.xOffset + capacity * 16,
                       current.yOffset + capacity * 8,
                       current.scaleOffset + capacity,
                       tailBlocks * 16,
                       tailBlocks,
                       (tailBlocks + 1) / 2 * 2};
            CopyIn(tail);
            Compute<Mode>(fullParams);
            CopyOut(current);
            Compute<Mode>(Nvfp4GetVfParams(tail));
            CopyOut(tail);
        } else {
            Compute<Mode>(fullParams);
            CopyOut(current);
        }
    }
    template <int Mode>
    __aicore__ inline void ProcessBatches()
    {
        const int64_t core = GetBlockIdx();
        const int64_t precedingExtra = core < data_->formerCoreNum ? core : data_->formerCoreNum;
        int64_t cursor = core * data_->tasksPerCore + precedingExtra;
        int64_t end = cursor + data_->tasksPerCore + (core < data_->formerCoreNum ? 1 : 0);
        if (end > data_->totalTasks)
            end = data_->totalTasks;
        if (cursor >= end)
            return;
        if (data_->isDense) {
            ProcessDense<Mode>(cursor, end);
            return;
        }
        Batch current = NextRowBatch(cursor, end);
        CopyIn(current);
        while (cursor < end) {
            Batch next = NextRowBatch(cursor, end);
            CopyIn(next);
            Compute<Mode>(Nvfp4GetVfParams(current));
            CopyOut(current);
            current = next;
        }
        Compute<Mode>(Nvfp4GetVfParams(current));
        CopyOut(current);
    }
    const DynamicMxQuantNvfp4TilingData* data_;
};

// Rearrange scale bytes for batched rows or densely tiled block16 data.
__aicore__ inline void Nvfp4Block16ScaleLayout(__ubuf__ uint8_t* raw, uint32_t count, uint16_t blocks, uint16_t stride,
                                               uint16_t rawStride, uint16_t firstColumn, bool reverse)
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
            R::StoreAlign<uint8_t, R::StoreDist::DIST_PACK_B16>(raw + start, (R::RegTensor<uint8_t>&)values, storeMask);
        }
    }
}

template <class T>
class DynamicMxQuantTailAxisNvfp4Block16 : private Nvfp4Pipeline<T> {
    using Nvfp4Pipeline<T>::pipe_;
    using Nvfp4Pipeline<T>::xQueue_;
    using Nvfp4Pipeline<T>::x_;
    struct Batch {
        int64_t xOffset, yOffset, scaleOffset;
        uint32_t elements, blocks, scaleBytes;
        uint32_t rowCount{0};
    };

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale, const DynamicMxQuantNvfp4Block16TilingData* ext)
    {
        ext_ = ext;
        data_ = &ext->legacy;
        this->InitBuffers(x, y, scale, data_->ubBlockNum, ext->scaleSlotBytes);
    }
    template <uint64_t RoundModeKey>
    __aicore__ inline void Process()
    {
        ProcessBatches<RoundModeKey>();
    }

private:
    __aicore__ inline Batch NextPaddedBatch(int64_t& cursor, int64_t end)
    {
        const uint32_t rows = end - cursor < ext_->rowsPerBatch ? end - cursor : ext_->rowsPerBatch;
        Batch batch{cursor * data_->k,
                    cursor * (data_->k / 2),
                    cursor * data_->scaleStride,
                    uint32_t(rows * ext_->rowPitch),
                    uint32_t(rows * ext_->blocksPerPaddedRow),
                    uint32_t(rows * data_->scaleStride),
                    rows};
        cursor += rows;
        return batch;
    }
    __aicore__ inline void CopyIn(const Batch& batch)
    {
        if (batch.rowCount == 0) {
            this->CopyInContiguous(batch.xOffset, batch.elements);
            return;
        }
        auto x = xQueue_.template AllocTensor<T>();
        {
            auto bits = x.template ReinterpretCast<uint16_t>();
            Duplicate<uint16_t>(bits, uint16_t(0x7fff), batch.elements);
            event_t event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(event);
            WaitFlag<HardEvent::V_MTE2>(event);
            union {
                uint16_t bits;
                T value;
            } nan;
            nan.bits = 0x7fff;
            const uint32_t alignedK = (data_->k + 15) / 16 * 16;
            DataCopyPad(x, x_[batch.xOffset],
                        DataCopyExtParams{uint16_t(batch.rowCount), uint32_t(data_->k * 2), 0,
                                          uint32_t((ext_->rowPitch - alignedK) / 16), 0},
                        DataCopyPadExtParams<T>{true, 0, uint8_t(alignedK - data_->k), nan.value});
        }
        xQueue_.EnQue(x);
    }
    template <int Mode>
    __aicore__ inline void Compute(const Nvfp4VfParams& params, const Batch& batch)
    {
        auto buffers = this->template ComputeValues<Mode>(params, data_->maxLowBound);
        auto& scale = buffers.scale;
        if (batch.rowCount != 0) {
            if (ext_->blocksPerPaddedRow != data_->scaleStride || data_->blocks != data_->scaleStride)
                Nvfp4Block16ScaleLayout((__ubuf__ uint8_t*)scale.GetPhyAddr(), batch.scaleBytes,
                                        uint16_t(data_->blocks), uint16_t(data_->scaleStride),
                                        uint16_t(ext_->blocksPerPaddedRow), 0, false);
        } else {
            Nvfp4Block16ScaleLayout((__ubuf__ uint8_t*)scale.GetPhyAddr(), batch.scaleBytes, uint16_t(data_->blocks),
                                    uint16_t(data_->scaleStride), uint16_t(data_->blocks),
                                    uint16_t((batch.xOffset / 16) % data_->blocks), true);
        }
        this->CommitOutputs(buffers);
    }
    __aicore__ inline void CopyOut(const Batch& batch)
    {
        if (batch.rowCount != 0) {
            Nvfp4Pipeline<T>::template CopyOut<true>(uint16_t(batch.rowCount), batch.yOffset, uint32_t(data_->k / 2),
                                                     batch.scaleOffset, uint32_t(data_->scaleStride));
        } else {
            Nvfp4Pipeline<T>::template CopyOut<false>(1, batch.yOffset, batch.elements / 2, batch.scaleOffset,
                                                      batch.scaleBytes);
        }
    }
    // Dense input: fixed-size batches share all VF and DMA lengths. Only
    // offsets advance in the steady loop; a partial batch is handled once.
    __aicore__ inline Batch MakeDenseBatch(int64_t first, uint32_t blocks)
    {
        const int64_t scaleStart = first / data_->blocks * data_->scaleStride + first % data_->blocks;
        const uint32_t scaleBytes = blocks + (first + blocks) / data_->blocks - first / data_->blocks;
        return Batch{first * 16, first * 8, scaleStart, blocks * 16, blocks, scaleBytes, 0};
    }
    template <int Mode>
    __aicore__ inline void ProcessDense(int64_t startTask, int64_t endTask)
    {
        int64_t first = startTask * 32;
        const int64_t total = data_->rows * data_->blocks;
        const int64_t end = endTask * 32 < total ? endTask * 32 : total;
        uint32_t count = end - first < data_->ubBlockNum ? end - first : data_->ubBlockNum;
        Batch current = MakeDenseBatch(first, count);
        first += count;
        CopyIn(current);
        while (first < end) {
            count = end - first < data_->ubBlockNum ? end - first : data_->ubBlockNum;
            Batch next = MakeDenseBatch(first, count);
            first += count;
            CopyIn(next);
            Compute<Mode>(Nvfp4GetVfParams(current), current);
            CopyOut(current);
            current = next;
        }
        Compute<Mode>(Nvfp4GetVfParams(current), current);
        CopyOut(current);
    }
    template <int Mode>
    __aicore__ inline void ProcessBatches()
    {
        const int64_t core = GetBlockIdx();
        const int64_t precedingExtra = core < data_->formerCoreNum ? core : data_->formerCoreNum;
        int64_t cursor = core * data_->tasksPerCore + precedingExtra;
        int64_t end = cursor + data_->tasksPerCore + (core < data_->formerCoreNum ? 1 : 0);
        if (end > data_->totalTasks)
            end = data_->totalTasks;
        if (cursor >= end)
            return;
        if (ext_->layoutMode == 1) {
            ProcessDense<Mode>(cursor, end);
            return;
        }
        Batch current = NextPaddedBatch(cursor, end);
        CopyIn(current);
        while (cursor < end) {
            Batch next = NextPaddedBatch(cursor, end);
            CopyIn(next);
            Compute<Mode>(Nvfp4GetVfParams(current), current);
            CopyOut(current);
            current = next;
        }
        Compute<Mode>(Nvfp4GetVfParams(current), current);
        CopyOut(current);
    }
    const DynamicMxQuantNvfp4TilingData* data_;
    const DynamicMxQuantNvfp4Block16TilingData* ext_;
};
} // namespace DynamicMxQuant
#endif
