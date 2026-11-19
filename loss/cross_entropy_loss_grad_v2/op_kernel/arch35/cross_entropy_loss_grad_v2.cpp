/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "cross_entropy_loss_grad_v2_tiling_key.h"
#if __has_include("../../cross_entropy_loss/arch35/cross_entropy_loss_tiling_data.h")
#include "../../cross_entropy_loss/arch35/cross_entropy_loss_tiling_data.h"
#else
#include "../../../cross_entropy_loss/op_kernel/arch35/cross_entropy_loss_tiling_data.h"
#endif

namespace CrossEntropyLossGradV2 {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr R::CastTrait UP = {R::RegLayout::ZERO, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait DOWN = {R::RegLayout::ZERO, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T, bool Nan>
__simd_vf__ inline void Fill(__ubuf__ T* output, uint32_t count)
{
    R::RegTensor<float> value;
    R::RegTensor<T> packed;
    uint32_t remaining = count;
    for (uint16_t i = 0; i < (count + 63) / 64; ++i) {
        auto mask = R::UpdateMask<float>(remaining);
        R::Duplicate(value, Nan ? __builtin_nanf("") : 0.0f, mask);
        if constexpr (sizeof(T) == sizeof(float)) {
            R::StoreAlign(output + i * 64, value, mask);
        } else {
            R::Cast<T, float, DOWN>(packed, value, mask);
            R::StoreAlign<T, R::StoreDist::DIST_PACK_B32>(output + i * 64, packed, mask);
        }
    }
}

template <typename T, uint32_t Length = 0>
__simd_vf__ inline void Compute(__ubuf__ T* input, __ubuf__ T* output, __ubuf__ float* meta, uint32_t count,
                                int32_t column, int32_t label)
{
    R::RegTensor<float> value, normalizer, upstream, indicator, zero, one;
    R::RegTensor<int32_t> index;
    R::RegTensor<T> packed;
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    {
        R::LoadAlign(value, meta);
        R::Duplicate(normalizer, value, all);
    }
    R::LoadAlign(value, meta + 8);
    R::Duplicate(upstream, value, all);
    R::Duplicate(zero, 0.0f, all);
    R::Duplicate(one, 1.0f, all);
    uint32_t remaining = count;
    const uint16_t loops = Length == 0 ? (count + 63) / 64 : Length / 64;
#pragma unroll 8
    for (uint16_t i = 0; i < loops; ++i) {
        auto mask = all;
        if constexpr (Length == 0) {
            mask = R::UpdateMask<float>(remaining);
        }
        if constexpr (sizeof(T) == sizeof(float)) {
            R::LoadAlign(value, input + i * 64);
        } else {
            R::LoadAlign<T, R::LoadDist::DIST_UNPACK_B16>(packed, input + i * 64);
            R::Cast<float, T, UP>(value, packed, mask);
        }
        {
            R::Sub(value, value, normalizer, mask);
        }
        R::Exp(value, value, mask);
        R::Arange(index, column + static_cast<int32_t>(i) * 64);
        R::MaskReg selected;
        R::Compares<int32_t, CMPMODE::EQ>(selected, index, label, mask);
        R::Select(indicator, one, zero, selected);
        R::Sub(value, value, indicator, mask);
        R::Mul(value, value, upstream, mask);
        if constexpr (sizeof(T) == sizeof(float)) {
            R::StoreAlign(output + i * 64, value, mask);
        } else {
            R::Cast<T, float, DOWN>(packed, value, mask);
            R::StoreAlign<T, R::StoreDist::DIST_PACK_B32>(output + i * 64, packed, mask);
        }
    }
}

template <typename T, typename Id>
__aicore__ inline void Run(GM_ADDR input, GM_ADDR target, GM_ADDR gradLoss, GM_ADDR lse, GM_ADDR output,
                           const CrossEntropyLossRegBaseTilingData& t)
{
    GlobalTensor<T> x, dx;
    GlobalTensor<Id> labels;
    GlobalTensor<float> upstream, normalizer;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));
    dx.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
    labels.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(target));
    upstream.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradLoss));
    {
        normalizer.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse));
    }
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inQueue;
    TQue<TPosition::VECOUT, 2> outQueue;
    TBuf<TPosition::VECCALC> metaBuf, labelBuf;
    pipe.InitBuffer(inQueue, 2, t.cOnceNum * sizeof(T));
    pipe.InitBuffer(outQueue, 2, t.cOnceNum * sizeof(T));
    pipe.InitBuffer(metaBuf, 64);
    pipe.InitBuffer(labelBuf, 32);
    auto meta = metaBuf.Get<float>();
    auto labelLocal = labelBuf.Get<Id>();
    const uint64_t rows = t.realCoreNum * t.frontCoreNSize + t.frontCoreNum;
    for (uint64_t row = GetBlockIdx(); row < rows; row += t.realCoreNum) {
        DataCopyPad(labelLocal, labels[row], DataCopyExtParams{1, sizeof(Id), 0, 0, 0},
                    DataCopyPadExtParams<Id>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const int64_t label = static_cast<int64_t>(labelLocal.GetValue(0));
        const bool ignored = label == t.ignoreIndex;
        const bool valid = label >= 0 && label < t.C;
        {
            DataCopyPad(meta, normalizer[row], DataCopyExtParams{1, sizeof(float), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        DataCopyPad(meta[8], upstream[row], DataCopyExtParams{1, sizeof(float), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const uint32_t parts = (t.C + t.cOnceNum - 1) / t.cOnceNum;
        auto first = inQueue.AllocTensor<T>();
        const uint32_t firstCount = t.C < t.cOnceNum ? t.C : t.cOnceNum;
        DataCopyPad(first, x[row * t.C], DataCopyExtParams{1, firstCount * sizeof(T), 0, 0, 0},
                    DataCopyPadExtParams<T>{false, 0, 0, 0});
        inQueue.EnQue(first);
        for (uint32_t part = 0; part < parts; ++part) {
            const uint32_t column = part * t.cOnceNum;
            const uint32_t count = t.C - column < t.cOnceNum ? t.C - column : t.cOnceNum;
            const uint64_t offset = row * t.C + column;
            // Queue the next tile before vector work, overlapping DMA with computation.
            if (part + 1 < parts) {
                const uint32_t nextColumn = column + t.cOnceNum;
                const uint32_t nextCount = t.C - nextColumn < t.cOnceNum ? t.C - nextColumn : t.cOnceNum;
                auto next = inQueue.AllocTensor<T>();
                DataCopyPad(next, x[row * t.C + nextColumn], DataCopyExtParams{1, nextCount * sizeof(T), 0, 0, 0},
                            DataCopyPadExtParams<T>{false, 0, 0, 0});
                inQueue.EnQue(next);
            }
            auto in = inQueue.DeQue<T>();
            auto out = outQueue.AllocTensor<T>();
#define CE_V2_COMPUTE(LENGTH)                                                                            \
    asc_vf_call<Compute<T, LENGTH>>(                                                                     \
        reinterpret_cast<__ubuf__ T*>(in.GetPhyAddr()), reinterpret_cast<__ubuf__ T*>(out.GetPhyAddr()), \
        reinterpret_cast<__ubuf__ float*>(meta.GetPhyAddr()), count, column, static_cast<int32_t>(label))
            if (ignored) {
                asc_vf_call<Fill<T, false>>(reinterpret_cast<__ubuf__ T*>(out.GetPhyAddr()), count);
            } else if (!valid) {
                asc_vf_call<Fill<T, true>>(reinterpret_cast<__ubuf__ T*>(out.GetPhyAddr()), count);
            } else if (count == 16384) {
                CE_V2_COMPUTE(16384);
            } else if (count == 8192) {
                CE_V2_COMPUTE(8192);
            } else if (count == 4096) {
                CE_V2_COMPUTE(4096);
            } else {
                CE_V2_COMPUTE(0);
            }
#undef CE_V2_COMPUTE
            outQueue.EnQue(out);
            out = outQueue.DeQue<T>();
            DataCopyPad(dx[offset], out, DataCopyExtParams{1, count * sizeof(T), 0, 0, 0});
            outQueue.FreeTensor(out);
            inQueue.FreeTensor(in);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    }
}
} // namespace CrossEntropyLossGradV2

template <uint64_t schedule>
__global__ __aicore__ void cross_entropy_loss_grad_v2(GM_ADDR input, GM_ADDR target, GM_ADDR grad_loss, GM_ADDR lse,
                                                      GM_ADDR x_grad, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    REGISTER_TILING_DEFAULT(CrossEntropyLossRegBaseTilingData);
    GET_TILING_DATA_WITH_STRUCT(CrossEntropyLossRegBaseTilingData, data, tiling);
    CrossEntropyLossGradV2::Run<DTYPE_INPUT, DTYPE_TARGET>(input, target, grad_loss, lse, x_grad, data);
}
