/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef BN_TRAINING_REDUCE_TBE_H_
#define BN_TRAINING_REDUCE_TBE_H_

#include "kernel_operator.h"
#include "bn_training_reduce_tbe_tiling_data.h"

namespace NsBNTrainingReduceTbe {
using namespace AscendC;
constexpr uint32_t kLanes = 64;
constexpr Reg::CastTrait kFp32Cast{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                   RoundMode::CAST_NONE};

template <typename T>
__simd_callee__ inline void LoadFp32(Reg::RegTensor<float>& value, __ubuf__ T* source, Reg::MaskReg& mask)
{
    if constexpr (std::is_same_v<T, float>) {
        Reg::LoadAlign(value, source);
    } else {
        Reg::RegTensor<T> input;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, source);
        Reg::Cast<float, T, kFp32Cast>(value, input, mask);
    }
}

__simd_vf__ inline void Clear(__ubuf__ float* output, uint32_t count)
{
    Reg::RegTensor<float> zero;
    Reg::Duplicate(zero, 0.0F);
    const uint16_t repeats = (count + kLanes - 1) / kLanes;
    for (uint16_t i = 0; i < repeats; ++i) {
        auto mask = Reg::UpdateMask<float>(count);
        Reg::StoreAlign(output + i * kLanes, zero, mask);
    }
}

// TBE's unknown-shape RA template keeps each channel's accumulator live
// across UB iterations. In particular, UB tiles are NOT reduced separately.
template <typename T>
__simd_vf__ inline void ReduceRa(__ubuf__ T* input, __ubuf__ float* output, uint16_t rows, uint32_t stride,
                                 uint32_t channels)
{
    auto mask = Reg::UpdateMask<float>(channels);
    Reg::RegTensor<float> sum, squareSum, value, square;
    Reg::LoadAlign(sum, output);
    Reg::LoadAlign(squareSum, output + kLanes);
    for (uint16_t r = 0; r < rows; ++r) {
        LoadFp32(value, input + r * stride, mask);
        Reg::Mul(square, value, value, mask);
        Reg::Add(sum, sum, value, mask);
        Reg::Add(squareSum, squareSum, square, mask);
    }
    Reg::StoreAlign(output, sum, mask);
    Reg::StoreAlign(output + kLanes, squareSum, mask);
}

// HybridCut first folds corresponding elements of successive UB tiles.
// Keep the square accumulation separate from the sum (no fused multiply-add).
template <typename T>
__simd_vf__ inline void Fold(__ubuf__ T* input, __ubuf__ float* sum, __ubuf__ float* squareSum, uint16_t rows,
                             uint32_t inputStride, uint32_t outputStride, uint32_t columns)
{
    const uint16_t repeats = (columns + kLanes - 1) / kLanes;
    for (uint16_t r = 0; r < rows; ++r) {
        uint32_t remaining = columns;
        for (uint16_t v = 0; v < repeats; ++v) {
            auto mask = Reg::UpdateMask<float>(remaining);
            Reg::RegTensor<float> value, square, acc, squareAcc;
            LoadFp32(value, input + r * inputStride + v * kLanes, mask);
            Reg::Mul(square, value, value, mask);
            const uint32_t offset = r * outputStride + v * kLanes;
            Reg::LoadAlign(acc, sum + offset);
            Reg::LoadAlign(squareAcc, squareSum + offset);
            Reg::Add(acc, acc, value, mask);
            Reg::Add(squareAcc, squareAcc, square, mask);
            Reg::StoreAlign(sum + offset, acc, mask);
            Reg::StoreAlign(squareSum + offset, squareAcc, mask);
        }
    }
}

__simd_vf__ inline void ReduceFoldedRa(__ubuf__ float* sum, __ubuf__ float* squareSum, __ubuf__ float* output,
                                       uint16_t rows, uint32_t stride, uint32_t channels)
{
    auto mask = Reg::UpdateMask<float>(channels);
    Reg::RegTensor<float> acc, squareAcc, value;
    Reg::Duplicate(acc, 0.0F);
    Reg::Duplicate(squareAcc, 0.0F);
    for (uint16_t r = 0; r < rows; ++r) {
        Reg::LoadAlign(value, sum + r * stride);
        Reg::Add(acc, acc, value, mask);
        Reg::LoadAlign(value, squareSum + r * stride);
        Reg::Add(squareAcc, squareAcc, value, mask);
    }
    Reg::StoreAlign(output, acc, mask);
    Reg::StoreAlign(output + kLanes, squareAcc, mask);
}

// Mirrors the 950 TBE vector_reduce_sum lowering: full 64-lane repeats
// accumulate lane-wise over [outer R, inner R/64], then vcadd. The remaining
// inner-R lanes have a separate outer-R accumulator and a second vcadd.
template <typename T, bool folded>
__simd_vf__ inline void ReduceRar(__ubuf__ T* input, __ubuf__ float* foldedSquare, __ubuf__ float* output,
                                  uint16_t rows, uint32_t stride, uint32_t columns)
{
    Reg::RegTensor<float> sum, squareSum, value, square, scalar, acc, squareAcc;
    Reg::Duplicate(sum, 0.0F);
    Reg::Duplicate(squareSum, 0.0F);
    auto full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto one = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    const uint16_t repeats = columns / kLanes;
    for (uint16_t r = 0; r < rows; ++r) {
        for (uint16_t v = 0; v < repeats; ++v) {
            const uint32_t offset = r * stride + v * kLanes;
            LoadFp32(value, input + offset, full);
            if constexpr (folded) {
                Reg::LoadAlign(square, foldedSquare + offset);
            } else {
                Reg::Mul(square, value, value, full);
            }
            Reg::Add(sum, sum, value, full);
            Reg::Add(squareSum, squareSum, square, full);
        }
    }
    Reg::LoadAlign(acc, output);
    Reg::LoadAlign(squareAcc, output + kLanes);
    Reg::ReduceSum(scalar, sum, full);
    Reg::Add(acc, scalar, acc, one);
    Reg::ReduceSum(scalar, squareSum, full);
    Reg::Add(squareAcc, scalar, squareAcc, one);
    Reg::Duplicate(sum, 0.0F);
    Reg::Duplicate(squareSum, 0.0F);
    uint32_t tail = columns % kLanes;
    auto tailMask = Reg::UpdateMask<float>(tail);
    for (uint16_t r = 0; r < rows; ++r) {
        const uint32_t offset = r * stride + repeats * kLanes;
        LoadFp32(value, input + offset, tailMask);
        if constexpr (folded) {
            Reg::LoadAlign(square, foldedSquare + offset);
        } else {
            Reg::Mul(square, value, value, tailMask);
        }
        Reg::Add(sum, sum, value, tailMask);
        Reg::Add(squareSum, squareSum, square, tailMask);
    }
    Reg::ReduceSum(scalar, sum, tailMask);
    Reg::Add(acc, scalar, acc, one);
    Reg::ReduceSum(scalar, squareSum, tailMask);
    Reg::Add(squareAcc, scalar, squareAcc, one);
    Reg::StoreAlign(output, acc, one);
    Reg::StoreAlign(output + kLanes, squareAcc, one);
}

__simd_vf__ inline void MergePair(__ubuf__ float* sum, __ubuf__ float* squareSum, __ubuf__ float* output)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::RegTensor<float> value, acc;
    Reg::LoadAlign(value, sum);
    Reg::LoadAlign(acc, output);
    Reg::Add(acc, acc, value, mask);
    Reg::StoreAlign(output, acc, mask);
    Reg::LoadAlign(value, squareSum);
    Reg::LoadAlign(acc, output + kLanes);
    Reg::Add(acc, acc, value, mask);
    Reg::StoreAlign(output + kLanes, acc, mask);
}

template <typename T, bool deterministic>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum, GM_ADDR workspace,
                                const BNTrainingReduceTbeTilingData* tiling)
    {
        td_ = *tiling;
        n_ = td_.shape[0];
        c_ = td_.shape[1];
        s_ = td_.rank == 3 ? td_.shape[2] : 1;
        id_ = GetBlockIdx();
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        sum_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sum));
        squareSum_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(squareSum));
        if constexpr (deterministic) {
            ws_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        }
        if (td_.schedule != 0) {
            if constexpr (!deterministic) {
                // InitOutput borrows UB, so it must precede InitBuffer.
                if (id_ == 0) {
                    InitOutput<float>(sum_, c_, 0.0F);
                    InitOutput<float>(squareSum_, c_, 0.0F);
                }
                SyncAll();
            }
        }
        const uint32_t bytes = (td_.bufferElements + kLanes) * sizeof(float);
        pipe_.InitBuffer(input_, 1, bytes);
        pipe_.InitBuffer(output_, 2 * kLanes * sizeof(float));
        if (td_.schedule == 2) {
            pipe_.InitBuffer(foldSum_, bytes);
            pipe_.InitBuffer(foldSquare_, bytes);
        }
    }

    __aicore__ inline void Process()
    {
        if (td_.schedule == 2) {
            ProcessHybrid();
        } else {
            int64_t cBegin = 0, cEnd = c_, nBegin = 0, nEnd = n_, sBegin = 0, sEnd = s_;
            if (td_.schedule == 0) {
                cBegin = id_ * td_.blockFactor;
                cEnd = Min(c_, cBegin + td_.blockFactor);
            } else if (td_.blockAxis == 0) {
                nBegin = id_ * td_.blockFactor;
                nEnd = Min(n_, nBegin + td_.blockFactor);
            } else {
                const int64_t parts = DivUp(s_, td_.blockFactor);
                nBegin = id_ / parts;
                nEnd = nBegin + 1;
                sBegin = (id_ % parts) * td_.blockFactor;
                sEnd = Min(s_, sBegin + td_.blockFactor);
            }
            if (td_.rank == 2) {
                ProcessRa(cBegin, cEnd, nBegin, nEnd);
            } else {
                ProcessRar(cBegin, cEnd, nBegin, nEnd, sBegin, sEnd);
            }
        }
        if constexpr (deterministic) {
            if (td_.schedule != 0) {
                SyncAll();
                MergeGroups();
            }
        }
    }

private:
    __aicore__ static inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    __aicore__ static inline int64_t DivUp(int64_t a, int64_t b) { return (a - 1) / b + 1; }
    __aicore__ static inline uint32_t Align(int64_t count, int64_t alignment)
    {
        return DivUp(count, alignment) * alignment;
    }
    template <HardEvent event>
    __aicore__ inline void Fence()
    {
        event_t e = static_cast<event_t>(pipe_.FetchEventID(event));
        SetFlag<event>(e);
        WaitFlag<event>(e);
    }
    __aicore__ inline __ubuf__ float* Output()
    {
        return reinterpret_cast<__ubuf__ float*>(output_.Get<float>().GetPhyAddr());
    }
    __aicore__ inline void ClearOutput() { asc_vf_call<Clear>(Output(), 2 * kLanes); }

    __aicore__ inline LocalTensor<T> Read(int64_t n, int64_t channel, int64_t spatial, uint32_t rows, uint32_t columns)
    {
        auto local = input_.AllocTensor<T>();
        const int64_t offset = td_.rank == 2 ? n * c_ + channel : (n * c_ + channel) * s_ + spatial;
        const int64_t rowStride = td_.rank == 2 ? c_ : c_ * s_;
        const uint32_t ubStride = Align(columns, 32 / sizeof(T));
        DataCopyExtParams params = {};
        params.blockLen = columns * sizeof(T);
        params.blockCount = 1;
        DataCopyPadExtParams<T> pad = {true, 0, static_cast<uint8_t>(ubStride - columns), static_cast<T>(0)};
        // Scalar GM offsets also cover strides exceeding the DMA stride field.
        for (uint32_t r = 0; r < rows; ++r) {
            DataCopyPad(local[r * ubStride], x_[offset + r * rowStride], params, pad);
        }
        input_.EnQue(local);
        return input_.DeQue<T>();
    }

    __aicore__ inline void Write(int64_t channel, uint32_t count, bool final = false)
    {
        auto out = output_.Get<float>();
        DataCopyExtParams params = {};
        params.blockCount = 1;
        params.blockLen = count * sizeof(float);
        Fence<HardEvent::V_MTE3>();
        if constexpr (deterministic) {
            if (td_.schedule != 0 && !final) {
                DataCopyPad(ws_[id_ * c_ + channel], out, params);
                DataCopyPad(ws_[(td_.blockDim + id_) * c_ + channel], out[kLanes], params);
                Fence<HardEvent::MTE3_V>();
                return;
            }
        } else {
            if (td_.schedule != 0) {
                SetAtomicAdd<float>();
            }
        }
        DataCopyPad(sum_[channel], out, params);
        DataCopyPad(squareSum_[channel], out[kLanes], params);
        SetAtomicNone();
        Fence<HardEvent::MTE3_V>();
    }

    __aicore__ inline void ProcessRa(int64_t cBegin, int64_t cEnd, int64_t nBegin, int64_t nEnd)
    {
        const int64_t channelStep = td_.ubAxis == 1 ? Min(kLanes, td_.ubFactor) : kLanes;
        const int64_t rowStep = td_.ubAxis == 0 ? td_.ubFactor : 1;
        for (int64_t c = cBegin; c < cEnd; c += channelStep) {
            const uint32_t columns = Min(channelStep, cEnd - c);
            ClearOutput();
            for (int64_t n = nBegin; n < nEnd; n += rowStep) {
                const uint16_t rows = Min(rowStep, nEnd - n);
                auto in = Read(n, c, 0, rows, columns);
                asc_vf_call<ReduceRa<T>>(reinterpret_cast<__ubuf__ T*>(in.GetPhyAddr()), Output(), rows,
                                         Align(columns, 32 / sizeof(T)), columns);
                input_.FreeTensor(in);
            }
            Write(c, columns);
        }
    }

    __aicore__ inline void ProcessRar(int64_t cBegin, int64_t cEnd, int64_t nBegin, int64_t nEnd, int64_t sBegin,
                                      int64_t sEnd)
    {
        const int64_t rowStep = td_.ubAxis == 0 ? td_.ubFactor : (td_.ubAxis == 1 ? nEnd - nBegin : 1);
        const int64_t spatialStep = td_.ubAxis == 2 ? td_.ubFactor : sEnd - sBegin;
        for (int64_t c = cBegin; c < cEnd; ++c) {
            ClearOutput();
            for (int64_t n = nBegin; n < nEnd; n += rowStep) {
                const uint16_t rows = Min(rowStep, nEnd - n);
                for (int64_t s = sBegin; s < sEnd; s += spatialStep) {
                    const uint32_t columns = Min(spatialStep, sEnd - s);
                    auto in = Read(n, c, s, rows, columns);
                    asc_vf_call<ReduceRar<T, false>>(reinterpret_cast<__ubuf__ T*>(in.GetPhyAddr()), Output(), Output(),
                                                     rows, Align(columns, 32 / sizeof(T)), columns);
                    input_.FreeTensor(in);
                }
            }
            Write(c, 1);
        }
    }

    __aicore__ inline void HybridBounds(int64_t block, int64_t& aBegin, int64_t& aEnd, int64_t& rBegin,
                                        int64_t& rEnd) const
    {
        const int64_t aTiles = td_.ubAxis == 1 ? DivUp(c_, td_.ubFactor) : 1;
        const int64_t rTiles = td_.ubAxis == 0 ? DivUp(n_, td_.ubFactor) : n_;
        const int64_t rBlocks = DivUp(rTiles, td_.blockRFactor);
        aBegin = (block / rBlocks) * td_.blockAFactor;
        aEnd = Min(aTiles, aBegin + td_.blockAFactor);
        rBegin = (block % rBlocks) * td_.blockRFactor;
        rEnd = Min(rTiles, rBegin + td_.blockRFactor);
    }

    __aicore__ inline void ProcessHybrid()
    {
        int64_t aBegin, aEnd, rBegin, rEnd;
        HybridBounds(id_, aBegin, aEnd, rBegin, rEnd);
        auto sum = reinterpret_cast<__ubuf__ float*>(foldSum_.Get<float>().GetPhyAddr());
        auto square = reinterpret_cast<__ubuf__ float*>(foldSquare_.Get<float>().GetPhyAddr());
        const int64_t rowFactor = td_.ubAxis == 0 ? td_.ubFactor : 1;
        const uint16_t maxRows = Min(rowFactor, n_ - rBegin * rowFactor);
        for (int64_t a = aBegin; a < aEnd; ++a) {
            const int64_t cBegin = td_.ubAxis == 1 ? a * td_.ubFactor : 0;
            const int64_t cEnd = td_.ubAxis == 1 ? Min(c_, cBegin + td_.ubFactor) : c_;
            const int64_t cStep = td_.rank == 2 ? kLanes : 1;
            for (int64_t c = cBegin; c < cEnd; c += cStep) {
                const uint32_t columns = td_.rank == 2 ? Min(cStep, cEnd - c) : s_;
                const uint32_t stride = Align(columns, 8);
                asc_vf_call<Clear>(sum, maxRows * stride);
                asc_vf_call<Clear>(square, maxRows * stride);
                for (int64_t r = rBegin; r < rEnd; ++r) {
                    const uint16_t rows = Min(rowFactor, n_ - r * rowFactor);
                    auto in = Read(r * rowFactor, c, 0, rows, columns);
                    asc_vf_call<Fold<T>>(reinterpret_cast<__ubuf__ T*>(in.GetPhyAddr()), sum, square, rows,
                                         Align(columns, 32 / sizeof(T)), stride, columns);
                    input_.FreeTensor(in);
                }
                ClearOutput();
                if (td_.rank == 2) {
                    asc_vf_call<ReduceFoldedRa>(sum, square, Output(), maxRows, stride, columns);
                    Write(c, columns);
                } else {
                    asc_vf_call<ReduceRar<float, true>>(sum, square, Output(), maxRows, stride, columns);
                    Write(c, 1);
                }
            }
        }
    }

    __aicore__ inline bool OwnsChannel(int64_t block, int64_t channel) const
    {
        if (td_.schedule == 1) {
            return true;
        }
        int64_t aBegin, aEnd, rBegin, rEnd;
        HybridBounds(block, aBegin, aEnd, rBegin, rEnd);
        const int64_t tile = td_.ubAxis == 1 ? channel / td_.ubFactor : 0;
        return tile >= aBegin && tile < aEnd;
    }

    __aicore__ inline void MergeGroups()
    {
        for (int64_t c = id_; c < c_; c += td_.blockDim) {
            ClearOutput();
            for (int32_t block = 0; block < td_.blockDim; ++block) {
                if (!OwnsChannel(block, c)) {
                    continue;
                }
                auto local = input_.AllocTensor<float>();
                DataCopyExtParams params = {1, sizeof(float), 0, 0, 0};
                DataCopyPadExtParams<float> pad = {true, 0, 7, 0.0F};
                DataCopyPad(local, ws_[block * c_ + c], params, pad);
                DataCopyPad(local[8], ws_[(td_.blockDim + block) * c_ + c], params, pad);
                input_.EnQue(local);
                auto in = input_.DeQue<float>();
                auto ptr = reinterpret_cast<__ubuf__ float*>(in.GetPhyAddr());
                asc_vf_call<MergePair>(ptr, ptr + 8, Output());
                input_.FreeTensor(in);
            }
            Write(c, 1, true);
        }
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> input_;
    TBuf<QuePosition::VECCALC> output_, foldSum_, foldSquare_;
    GlobalTensor<T> x_;
    GlobalTensor<float> sum_, squareSum_, ws_;
    BNTrainingReduceTbeTilingData td_ = {};
    int64_t n_ = 0, c_ = 0, s_ = 0, id_ = 0;
};

} // namespace NsBNTrainingReduceTbe
#endif
