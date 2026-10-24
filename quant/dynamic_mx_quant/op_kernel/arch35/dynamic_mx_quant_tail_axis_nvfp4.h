// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#ifndef DYNAMIC_MX_QUANT_TAIL_AXIS_NVFP4_H
#define DYNAMIC_MX_QUANT_TAIL_AXIS_NVFP4_H
#include "kernel_operator.h"
#include "dynamic_mx_quant_tilingdata.h"
namespace DynamicMxQuant {
using namespace AscendC;
namespace R = AscendC::Reg;

// Eight block16 reductions per full vector. The caller reserves one last
// vector (1..128 valid elements), so its masked operation is unconditional.
template<class T, uint16_t InfBits>
__simd_callee__ inline void Nvfp4Max(__ubuf__ T* x, __ubuf__ uint16_t* maxima,
                        uint16_t fullLoops, uint32_t lastElements)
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

        R::ReduceDataBlock<ReduceType::MAX>((R::RegTensor<int16_t>&)maxBits,
                                           (R::RegTensor<int16_t>&)bits, finiteOrInf);
        R::StoreUnAlign<uint16_t, R::PostLiteral::POST_MODE_UPDATE>(
            maxima, maxBits, ureg, 8);
    }
    const uint32_t lastBlocks = (lastElements + 15) / 16;
    inputMask = R::UpdateMask<uint16_t>(lastElements);
    R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE>(src, x, 128);
    R::And(bits, (R::RegTensor<uint16_t>&)src, absMask, inputMask);
    R::Compares<uint16_t, CMPMODE::LE>(finiteOrInf, bits, InfBits, inputMask);

    R::ReduceDataBlock<ReduceType::MAX>((R::RegTensor<int16_t>&)maxBits,
                                       (R::RegTensor<int16_t>&)bits, finiteOrInf);
    R::StoreUnAlign<uint16_t, R::PostLiteral::POST_MODE_UPDATE>(
        maxima, maxBits, ureg, lastBlocks);
    R::StoreUnAlignPost(maxima, ureg, 0);
}

// An empty signed MAX group produces 0x8000, a -0 marker after the Cast.
// Each FP32 lane computes one block's scale and stores one FP32 reciprocal.
// Even/odd input streams share its E2B broadcast across one block16.
template<class T>
__simd_callee__ inline void Nvfp4Scale(__ubuf__ uint16_t* maxima, __ubuf__ uint8_t* scales,
                          __ubuf__ float* reciprocal, uint16_t fullLoops, uint32_t lastBlocks, float low)
{
    static constexpr R::CastTrait up{R::RegLayout::ZERO, R::SatMode::UNKNOWN,
                                    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr R::CastTrait down{R::RegLayout::ZERO, R::SatMode::SAT,
                                      R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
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
        R::StoreAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_NORM>(
            reciprocal, inv, 64, mask);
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
    R::StoreAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_NORM>(
        reciprocal, inv, 64, mask);
}

template<R::RegLayout Layout = R::RegLayout::ZERO>
__simd_callee__ inline void Nvfp4ToBf16(R::RegTensor<bfloat16_t>& intermediate,
                                      R::RegTensor<float>& value, R::RegTensor<float>& inv,
                                      R::MaskReg& mask)
{
    static constexpr R::CastTrait toBf16{Layout, R::SatMode::NO_SAT,
                                       R::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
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
template<class T, RoundMode Mode>
__simd_callee__ inline void Nvfp4Quantize(__ubuf__ T* x, __ubuf__ float* reciprocal,
                             __ubuf__ uint8_t* packed, uint16_t fullLoops, uint32_t lastElements)
{
    static constexpr R::CastTrait even{R::RegLayout::ZERO, R::SatMode::UNKNOWN,
                                      R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr R::CastTrait odd{R::RegLayout::ONE, R::SatMode::UNKNOWN,
                                     R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr R::CastTrait toFp4{R::RegLayout::ZERO, R::SatMode::UNKNOWN,
                                      R::MaskMergeMode::ZEROING, Mode};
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
        R::Or((R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfEven,
              (R::RegTensor<uint32_t>&)bfOdd, mask32);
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
    R::Or((R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfEven,
          (R::RegTensor<uint32_t>&)bfOdd, mask32);
    R::Compare<bfloat16_t, CMPMODE::NE>(resultNan, bfEven, bfEven, mask16);
    R::Select(bfEven, six, bfEven, resultNan);
    R::Cast<fp4x2_e2m1_t, bfloat16_t, toFp4>(output, bfEven, mask16);
    R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
        packed, (R::RegTensor<uint8_t>&)output, 64, storeMask);
}

// Keep the three numerical passes in one VF. Scratch is still in UB;
// explicit store-to-load fences preserve the producer/consumer boundaries.
template<class T, uint16_t InfBits, RoundMode Mode>
__simd_vf__ void Nvfp4Compute(__ubuf__ T* x, __ubuf__ uint16_t* maxima,
                            __ubuf__ uint8_t* scales, __ubuf__ float* reciprocal,
                            __ubuf__ uint8_t* packed, uint16_t elementLoops,
                            uint32_t lastElements, uint16_t scaleLoops,
                            uint32_t lastBlocks, float low)
{
    Nvfp4Max<T, InfBits>(x, maxima, elementLoops, lastElements);
    R::LocalMemBar<R::MemType::VEC_STORE, R::MemType::VEC_LOAD>();
    Nvfp4Scale<T>(maxima, scales, reciprocal, scaleLoops, lastBlocks, low);
    R::LocalMemBar<R::MemType::VEC_STORE, R::MemType::VEC_LOAD>();
    Nvfp4Quantize<T, Mode>(x, reciprocal, packed, elementLoops, lastElements);
}

template<class T>
class DynamicMxQuantTailAxisNvfp4 {
    struct Batch {
        int64_t xOffset, yOffset, scaleOffset;
        uint32_t elements, blocks, scaleBytes;
    };
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale,
                               const DynamicMxQuantNvfp4TilingData* data)
    {
        data_ = data;
        const uint32_t blocks = data->ubBlockNum;
        // Separate input/output lifetimes: x[2]=64B, y[2]=16B,
        // scale[2]=2B, maxima=2B, reciprocal=4B per block.
        // V releases input before MTE3 finishes reading the packed output.
        xBuffer_ = LocalTensor<T>(TPosition::VECCALC, 0, blocks * 32);
        yBuffer_ = LocalTensor<uint8_t>(TPosition::VECCALC, blocks * 64, blocks * 16);
        scaleBuffer_ = LocalTensor<uint8_t>(TPosition::VECCALC, blocks * 80, blocks * 2);
        maxima_ = LocalTensor<uint16_t>(TPosition::VECCALC, blocks * 82, blocks);
        reciprocal_ = LocalTensor<float>(TPosition::VECCALC, blocks * 84, blocks);
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        y_.SetGlobalBuffer(y);
        scale_.SetGlobalBuffer(scale);
        // Inputs are owned by MTE2/V; packed outputs by V/MTE3.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
    template <uint64_t RoundModeKey>
    __aicore__ inline void Process()
    {
        ProcessBatches<RoundModeKey>();
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
private:
    struct VfParams {
        uint16_t elementLoops, scaleLoops;
        uint32_t lastElements, lastBlocks;
    };
    __aicore__ inline VfParams GetVfParams(const Batch& batch)
    {
        VfParams params;
        params.elementLoops = (batch.elements - 1) / 128;
        params.lastElements = batch.elements - params.elementLoops * 128;
        params.scaleLoops = (batch.blocks - 1) / 64;
        params.lastBlocks = batch.blocks - params.scaleLoops * 64;
        return params;
    }
    __aicore__ inline Batch NextRowBatch(int64_t& cursor, int64_t end)
    {
        int64_t tasks = end - cursor;
        if (tasks > data_->ubBlockNum / 32) tasks = data_->ubBlockNum / 32;
        Batch batch;
        const int64_t row = cursor / data_->tasksPerRow;
        const int64_t taskInRow = cursor % data_->tasksPerRow;
        if (tasks > data_->tasksPerRow - taskInRow) tasks = data_->tasksPerRow - taskInRow;
        const int64_t first = taskInRow * 32;
        int64_t elements = data_->k - first * 16;
        if (elements > tasks * 512) elements = tasks * 512;
        batch.xOffset = row * data_->k + first * 16;
        batch.yOffset = row * (data_->k / 2) + first * 8;
        batch.scaleOffset = row * data_->scaleStride + first;
        batch.elements = elements;
        batch.blocks = (elements + 15) / 16;
        batch.scaleBytes = (batch.blocks + 1) / 2 * 2;
        cursor += tasks;
        return batch;
    }
    __aicore__ inline void CopyIn(const Batch& batch)
    {
        const event_t slot = static_cast<event_t>(inputSlot_);
        WaitFlag<HardEvent::V_MTE2>(slot);
        auto x = xBuffer_[inputSlot_ * data_->ubBlockNum * 16];
        DataCopyPad(x, x_[batch.xOffset],
                    DataCopyExtParams{1, batch.elements * 2, 0, 0, 0},
                    DataCopyPadExtParams<T>{true, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(slot);
        inputSlot_ ^= 1;
    }
    template<int Mode>
    __aicore__ inline void Compute(const VfParams& params)
    {
        const event_t slot = static_cast<event_t>(computeSlot_);
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        auto x = xBuffer_[computeSlot_ * data_->ubBlockNum * 16];
        auto y = yBuffer_[computeSlot_ * data_->ubBlockNum * 8];
        auto scale = scaleBuffer_[computeSlot_ * data_->ubBlockNum];
        auto maxima = maxima_;
        auto inv = reciprocal_;
        // Nonempty batches always reserve one final vector, including an
        // exactly full vector. All VF bodies execute without conditional paths.
        constexpr uint16_t infBits = IsSameType<T, half>::value ? 0x7c00 : 0x7f80;
        constexpr RoundMode roundMode = Mode == 0 ? RoundMode::CAST_ROUND :
                                        (Mode == 1 ? RoundMode::CAST_FLOOR : RoundMode::CAST_RINT);
        Nvfp4Compute<T, infBits, roundMode>(
            (__ubuf__ T*)x.GetPhyAddr(), (__ubuf__ uint16_t*)maxima.GetPhyAddr(),
            (__ubuf__ uint8_t*)scale.GetPhyAddr(), (__ubuf__ float*)inv.GetPhyAddr(),
            (__ubuf__ uint8_t*)y.GetPhyAddr(), params.elementLoops, params.lastElements,
            params.scaleLoops, params.lastBlocks, data_->maxLowBound);
        // Both y and scale are produced by V and consumed by the same MTE3
        // stream, so one ready/free pair protects both output buffers.
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        computeSlot_ ^= 1;
    }
    __aicore__ inline void CopyOut(const Batch& batch)
    {
        const event_t slot = static_cast<event_t>(outputSlot_);
        WaitFlag<HardEvent::V_MTE3>(slot);
        auto y = yBuffer_[outputSlot_ * data_->ubBlockNum * 8];
        auto scale = scaleBuffer_[outputSlot_ * data_->ubBlockNum];
        DataCopyPad(y_[batch.yOffset], y, DataCopyExtParams{1, batch.elements / 2, 0, 0, 0});
        DataCopyPad(scale_[batch.scaleOffset], scale, DataCopyExtParams{1, batch.scaleBytes, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(slot);
        outputSlot_ ^= 1;
    }
    // Dense input: fixed-size batches share all VF and DMA lengths. Only
    // offsets advance in the steady loop; a partial batch is handled once.
    template<int Mode>
    __aicore__ inline void ProcessDense(int64_t startTask, int64_t endTask)
    {
        const int64_t firstBlock = startTask * 32;
        const int64_t endBlock = endTask * 32 < data_->rows * data_->blocks ?
                                 endTask * 32 : data_->rows * data_->blocks;
        const uint32_t capacity = data_->ubBlockNum;
        const int64_t fullBatches = (endBlock - firstBlock) / capacity;
        const uint32_t tailBlocks = (endBlock - firstBlock) % capacity;
        Batch current{firstBlock * 16, firstBlock * 8, firstBlock,
                      capacity * 16, capacity, capacity};
        if (fullBatches == 0) {
            current.elements = tailBlocks * 16;
            current.blocks = tailBlocks;
            current.scaleBytes = (tailBlocks + 1) / 2 * 2;
            CopyIn(current);
            Compute<Mode>(GetVfParams(current));
            CopyOut(current);
            return;
        }
        const VfParams fullParams = GetVfParams(current);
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
            Batch tail{current.xOffset + capacity * 16, current.yOffset + capacity * 8,
                       current.scaleOffset + capacity, tailBlocks * 16, tailBlocks,
                       (tailBlocks + 1) / 2 * 2};
            CopyIn(tail);
            Compute<Mode>(fullParams);
            CopyOut(current);
            Compute<Mode>(GetVfParams(tail));
            CopyOut(tail);
        } else {
            Compute<Mode>(fullParams);
            CopyOut(current);
        }
    }
    template<int Mode>
    __aicore__ inline void ProcessBatches()
    {
        const int64_t core = GetBlockIdx();
        const int64_t precedingExtra = core < data_->formerCoreNum ? core : data_->formerCoreNum;
        int64_t cursor = core * data_->tasksPerCore + precedingExtra;
        int64_t end = cursor + data_->tasksPerCore + (core < data_->formerCoreNum ? 1 : 0);
        if (end > data_->totalTasks) end = data_->totalTasks;
        if (cursor >= end) return;
        if (data_->isDense) {
            ProcessDense<Mode>(cursor, end);
            return;
        }
        Batch current = NextRowBatch(cursor, end);
        CopyIn(current);
        while (cursor < end) {
            Batch next = NextRowBatch(cursor, end);
            CopyIn(next);
            Compute<Mode>(GetVfParams(current));
            CopyOut(current);
            current = next;
        }
        Compute<Mode>(GetVfParams(current));
        CopyOut(current);
    }
    LocalTensor<T> xBuffer_;
    LocalTensor<uint8_t> yBuffer_, scaleBuffer_;
    uint32_t inputSlot_ = 0, computeSlot_ = 0, outputSlot_ = 0;
    LocalTensor<uint16_t> maxima_;
    LocalTensor<float> reciprocal_;
    GlobalTensor<T> x_;
    GlobalTensor<uint8_t> y_, scale_;
    const DynamicMxQuantNvfp4TilingData* data_;
};
} // namespace DynamicMxQuant
#endif
