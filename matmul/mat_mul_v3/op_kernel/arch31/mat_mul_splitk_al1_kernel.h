/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MAT_MUL_V3_ARCH31_SPLITK_AL1_KERNEL_H
#define MAT_MUL_V3_ARCH31_SPLITK_AL1_KERNEL_H

#include "../mat_mul_base_block.h"
#include "mat_mul_v3_l1_policy.h"

using namespace AscendC;
using namespace matmul;

template <class B_TYPE, class C_TYPE, class BIAS_TYPE, const MatmulConfig& MM_CFG = MM_CFG_MDL>
class MatmulSplitKAl1KernelArch31 {
public:
    __aicore__ inline void Init(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR workspaceGM,
                                const MatmulTilingData* tilingData, TPipe* pipe)
    {
        tilingData_ = tilingData;
        pipe_ = pipe;
        const uint64_t m = tilingData_->matmulTiling.M;
        const uint64_t n = tilingData_->matmulTiling.N;
        const uint64_t k = tilingData_->matmulTiling.Ka;
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(aGM), m * k);
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bGM), n * k);
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cGM), m * n);
        cBitsGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(cGM), m * n);
        tempGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspaceGM), m * n);
        mm_.SetSubBlockIdx(0);
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV {
            return;
        }
        if (static_cast<uint64_t>(AscendC::GetBlockIdx()) != 0U) {
            return;
        }

        const uint64_t m = tilingData_->matmulTiling.M;
        const uint64_t n = tilingData_->matmulTiling.N;
        const uint64_t k = tilingData_->matmulTiling.Ka;
        const uint64_t baseN = tilingData_->matmulTiling.baseN;
        const uint64_t baseK = tilingData_->matmulTiling.baseK;
        const uint64_t mAligned = CeilAlign(m, static_cast<uint64_t>(BLOCK_SIZE));
        const uint64_t stripK = FloorAlign(
            static_cast<uint64_t>(matmul_v3_arch31::kAl1StripBudgetBytes) / (mAligned * sizeof(half)), baseK);
        const uint64_t stripKAligned = CeilAlign(stripK, static_cast<uint64_t>(BLOCK_BYTE_SIZE / sizeof(half)));

        pipe_->InitBuffer(a1Queue_, 1, mAligned * stripKAligned * sizeof(half));
        pipe_->InitBuffer(addBuffer_, matmul_v3_arch31::kSplitKUbBytes);
        mm_.Init(&tilingData_->matmulTiling, pipe_);
        mm_.SetOrgShape(m, n, k, k, n);
        mm_.SetHF32(false, 0);
        SetAtomicNone();

        const uint64_t kLoops = (k + stripK - 1) / stripK;
        const uint64_t nLoops = (n + baseN - 1) / baseN;
        for (uint64_t kIndex = 0; kIndex < kLoops; ++kIndex) {
            const uint64_t kStart = kIndex * stripK;
            const uint64_t useK = Min(stripK, k - kStart);
            LocalTensor<half> a1 = a1Queue_.AllocTensor<half>();
            CopyA(a1, aGlobal_[kStart], m, useK, k, mAligned);
            a1Queue_.EnQue(a1);
            a1 = a1Queue_.DeQue<half>();

            for (uint64_t nIndex = 0; nIndex < nLoops; ++nIndex) {
                const uint64_t nStart = nIndex * baseN;
                const uint64_t useN = Min(baseN, n - nStart);
                mm_.SetSingleShape(m, useN, useK);
                mm_.SetTensorA(a1, false);
                mm_.SetTensorB(bGlobal_[nStart * k + kStart], true);
                if (kIndex == 0U) {
                    mm_.IterateAll(cGlobal_[nStart]);
                } else {
                    mm_.IterateAll(tempGlobal_[nStart]);
                }
            }
            a1Queue_.FreeTensor(a1);
            if (kIndex != 0U) {
                PipeBarrier<PIPE_ALL>();
                Accumulate(m * n);
                PipeBarrier<PIPE_ALL>();
            }
        }
        mm_.End();
        PipeBarrier<PIPE_ALL>();
        RepairExceptionalResults(m, n, k);
        SetAtomicNone();
        mm_.SetHF32(false, 0);
    }

private:
    using A_TYPE_A1 = MatmulType<TPosition::TSCM, CubeFormat::ND, half, false>;
    static constexpr uint64_t kAccumulationBufferCount = 2;
    static constexpr uint64_t kChunkElements = matmul_v3_arch31::kSplitKUbBytes / sizeof(half) /
                                               kAccumulationBufferCount;
    static constexpr uint64_t kRepairChunkElements = 1024;
    static constexpr uint64_t kReduceWorkOffset = 32;
    static constexpr uint64_t kSecondRepairFloatChunkOffset = 2 * kRepairChunkElements;
    static constexpr uint64_t kRepairProductOffset = 3 * kRepairChunkElements;
    static constexpr uint64_t kRepairReduceOffset = 4 * kRepairChunkElements;
    static constexpr uint16_t kFp16SignMask = 0x8000U;
    static constexpr uint16_t kFp16MagnitudeMask = 0x7FFFU;
    static constexpr uint16_t kFp16MaxFiniteBits = 0x7BFFU;
    static constexpr float kFp16MaxFiniteValue = 65504.0f;

    __aicore__ inline uint64_t CeilAlign(uint64_t value, uint64_t alignment) const
    {
        return (value + alignment - 1) / alignment * alignment;
    }
    __aicore__ inline uint64_t FloorAlign(uint64_t value, uint64_t alignment) const
    {
        return value / alignment * alignment;
    }
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const { return lhs < rhs ? lhs : rhs; }

    __aicore__ inline void CopyA(LocalTensor<half> dst, const GlobalTensor<half>& src, uint64_t m, uint64_t useK,
                                 uint64_t fullK, uint64_t mAligned)
    {
        Nd2NzParams copy;
        copy.ndNum = 1;
        copy.nValue = m;
        copy.dValue = useK;
        copy.srcNdMatrixStride = 0;
        copy.srcDValue = fullK;
        copy.dstNzC0Stride = mAligned;
        copy.dstNzNStride = 1;
        copy.dstNzMatrixStride = 0;
        DataCopy(dst, src, copy);
    }

    __aicore__ inline uint16_t FloatToHalfBits(float value) const
    {
        constexpr uint32_t kSignShiftToFp16 = 16U;
        constexpr uint32_t kFp32FractionBits = 23U;
        constexpr uint32_t kFp32ExponentMask = 0xFFU;
        constexpr uint32_t kFp32FractionMask = 0x7FFFFFU;
        constexpr uint32_t kFp32ImplicitLeadingBit = 0x800000U;
        constexpr int32_t kFp32ExponentBias = 127;
        constexpr int32_t kFp16ExponentBias = 15;
        constexpr int32_t kFp16MaxNormalExponent = 15;
        constexpr int32_t kFp16MinNormalExponent = -14;
        constexpr int32_t kFp16HalfMinSubnormalExponent = -25;
        constexpr uint32_t kFp16FractionBits = 10U;
        constexpr uint32_t kFp16InfinityBits = 0x7C00U;
        constexpr uint32_t kFp16QuietNaNBit = 0x0200U;
        constexpr uint32_t kFractionBitsDiscarded = kFp32FractionBits - kFp16FractionBits;
        constexpr uint32_t kNormalRemainderMask = (1U << kFractionBitsDiscarded) - 1U;
        constexpr uint32_t kNormalRoundingHalfway = 1U << (kFractionBitsDiscarded - 1U);

        // The L311 cube FP16 store saturates overflow and flushes subnormals.
        // Encode RNE bits explicitly after FP32 strip accumulation.
        union FloatBits {
            float f;
            uint32_t u;
        } bits{value};
        const uint16_t sign = static_cast<uint16_t>((bits.u >> kSignShiftToFp16) & kFp16SignMask);
        const uint32_t exponent = (bits.u >> kFp32FractionBits) & kFp32ExponentMask;
        const uint32_t mantissa = bits.u & kFp32FractionMask;
        if (exponent == kFp32ExponentMask) {
            return static_cast<uint16_t>(sign | kFp16InfinityBits | (mantissa == 0U ? 0U : kFp16QuietNaNBit));
        }
        const int32_t unbiased = static_cast<int32_t>(exponent) - kFp32ExponentBias;
        if (unbiased > kFp16MaxNormalExponent) {
            return static_cast<uint16_t>(sign | kFp16InfinityBits);
        }
        if (unbiased >= kFp16MinNormalExponent) {
            uint32_t encoded = static_cast<uint32_t>(unbiased + kFp16ExponentBias) << kFp16FractionBits;
            encoded |= mantissa >> kFractionBitsDiscarded;
            const uint32_t remainder = mantissa & kNormalRemainderMask;
            if (remainder > kNormalRoundingHalfway || (remainder == kNormalRoundingHalfway && (encoded & 1U) != 0U)) {
                ++encoded;
            }
            return static_cast<uint16_t>(sign | (encoded >= kFp16InfinityBits ? kFp16InfinityBits : encoded));
        }
        if (unbiased < kFp16HalfMinSubnormalExponent) {
            return sign;
        }
        const uint32_t significand = mantissa | kFp32ImplicitLeadingBit;
        const uint32_t shift = static_cast<uint32_t>(-unbiased - 1);
        uint32_t encoded = significand >> shift;
        const uint32_t remainderMask = (1U << shift) - 1U;
        const uint32_t remainder = significand & remainderMask;
        const uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway || (remainder == halfway && (encoded & 1U) != 0U)) {
            ++encoded;
        }
        return static_cast<uint16_t>(sign | encoded);
    }

    __aicore__ inline void Accumulate(uint64_t elements)
    {
        LocalTensor<half> lhs = addBuffer_.Get<half>();
        LocalTensor<half> rhs = lhs[kChunkElements];
        const event_t mte2ToV = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE2_V));
        const event_t vToMte3 = static_cast<event_t>(pipe_->FetchEventID(HardEvent::V_MTE3));
        const event_t mte3ToMte2 = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
        for (uint64_t offset = 0; offset < elements; offset += kChunkElements) {
            const uint64_t useElements = Min(kChunkElements, elements - offset);
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            DataCopy(lhs, cGlobal_[offset], useElements);
            DataCopy(rhs, tempGlobal_[offset], useElements);
            SetFlag<HardEvent::MTE2_V>(mte2ToV);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV);
            Add(lhs, lhs, rhs, useElements);
            SetFlag<HardEvent::V_MTE3>(vToMte3);
            WaitFlag<HardEvent::V_MTE3>(vToMte3);
            DataCopy(cGlobal_[offset], lhs, useElements);
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(mte2ToV);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(vToMte3);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(mte3ToMte2);
    }

    __aicore__ inline void RepairExceptionalResults(uint64_t m, uint64_t n, uint64_t k)
    {
        if (!HasExceptionalOutput(m * n)) {
            return;
        }
        for (uint64_t column = 0; column < n; ++column) {
            if (!HasNonzeroWeight(column, k)) {
                continue;
            }
            for (uint64_t row = 0; row < m; ++row) {
                const uint64_t outputOffset = row * n + column;
                const uint16_t magnitude = cBitsGlobal_.GetValue(outputOffset) & kFp16MagnitudeMask;
                if (magnitude != 0U && magnitude != kFp16MaxFiniteBits) {
                    continue;
                }
                cBitsGlobal_.SetValue(outputOffset, FloatToHalfBits(RecomputeDot(row, column, k)));
            }
        }
    }

    __aicore__ inline bool HasExceptionalOutput(uint64_t elements)
    {
        LocalTensor<half> values = addBuffer_.Get<half>();
        LocalTensor<float> floatBuffer = addBuffer_.Get<float>();
        LocalTensor<float> magnitudes = floatBuffer[kRepairChunkElements];
        LocalTensor<float> reduce = floatBuffer[kSecondRepairFloatChunkOffset];
        LocalTensor<float> work = reduce[kReduceWorkOffset];
        for (uint64_t offset = 0; offset < elements; offset += kRepairChunkElements) {
            const uint64_t count = Min(kRepairChunkElements, elements - offset);
            DataCopy(values, cGlobal_[offset], count);
            PipeBarrier<PIPE_ALL>();
            Cast(magnitudes, values, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_ALL>();
            Abs(magnitudes, magnitudes, count);
            ReduceMin<float>(reduce, magnitudes, work, count, false);
            PipeBarrier<PIPE_ALL>();
            if (reduce.GetValue(0) == 0.0f) {
                return true;
            }
            ReduceMax<float>(reduce, magnitudes, work, count, false);
            PipeBarrier<PIPE_ALL>();
            if (reduce.GetValue(0) == kFp16MaxFiniteValue) {
                return true;
            }
        }
        return false;
    }

    __aicore__ inline bool HasNonzeroWeight(uint64_t column, uint64_t k)
    {
        LocalTensor<half> halfBuffer = addBuffer_.Get<half>();
        LocalTensor<half> weightHalf = halfBuffer[kRepairChunkElements];
        LocalTensor<float> floatBuffer = addBuffer_.Get<float>();
        LocalTensor<float> weightFloat = floatBuffer[kSecondRepairFloatChunkOffset];
        LocalTensor<float> reduce = floatBuffer[kRepairReduceOffset];
        LocalTensor<float> work = reduce[kReduceWorkOffset];
        for (uint64_t offset = 0; offset < k; offset += kRepairChunkElements) {
            const uint64_t count = Min(kRepairChunkElements, k - offset);
            DataCopy(weightHalf, bGlobal_[column * k + offset], count);
            PipeBarrier<PIPE_ALL>();
            Cast(weightFloat, weightHalf, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_ALL>();
            Abs(weightFloat, weightFloat, count);
            ReduceMax<float>(reduce, weightFloat, work, count, false);
            PipeBarrier<PIPE_ALL>();
            if (reduce.GetValue(0) != 0.0f) {
                return true;
            }
        }
        return false;
    }

    __aicore__ inline float RecomputeDot(uint64_t row, uint64_t column, uint64_t k)
    {
        LocalTensor<half> halfBuffer = addBuffer_.Get<half>();
        LocalTensor<half> lhsHalf = halfBuffer;
        LocalTensor<half> rhsHalf = halfBuffer[kRepairChunkElements];
        LocalTensor<float> floatBuffer = addBuffer_.Get<float>();
        LocalTensor<float> lhsFloat = floatBuffer[kRepairChunkElements];
        LocalTensor<float> rhsFloat = floatBuffer[kSecondRepairFloatChunkOffset];
        LocalTensor<float> product = floatBuffer[kRepairProductOffset];
        LocalTensor<float> reduce = floatBuffer[kRepairReduceOffset];
        LocalTensor<float> work = reduce[kReduceWorkOffset];
        float sum = 0.0f;
        for (uint64_t offset = 0; offset < k; offset += kRepairChunkElements) {
            const uint64_t count = Min(kRepairChunkElements, k - offset);
            DataCopy(lhsHalf, aGlobal_[row * k + offset], count);
            DataCopy(rhsHalf, bGlobal_[column * k + offset], count);
            PipeBarrier<PIPE_ALL>();
            Cast(lhsFloat, lhsHalf, RoundMode::CAST_NONE, count);
            Cast(rhsFloat, rhsHalf, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_ALL>();
            Mul(product, lhsFloat, rhsFloat, count);
            PipeBarrier<PIPE_ALL>();
            ReduceSum<float>(reduce, product, work, count);
            PipeBarrier<PIPE_ALL>();
            sum += reduce.GetValue(0);
        }
        return sum;
    }

    MatmulImpl<A_TYPE_A1, B_TYPE, C_TYPE, BIAS_TYPE, MM_CFG> mm_;
    TQue<QuePosition::A1, 1> a1Queue_;
    TBuf<TPosition::VECCALC> addBuffer_;
    GlobalTensor<half> aGlobal_;
    GlobalTensor<half> bGlobal_;
    GlobalTensor<half> cGlobal_;
    GlobalTensor<uint16_t> cBitsGlobal_;
    GlobalTensor<half> tempGlobal_;
    const MatmulTilingData* tilingData_ = nullptr;
    TPipe* pipe_ = nullptr;
};

#endif
