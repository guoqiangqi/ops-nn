/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
#include "fused_gate_matmul_sigmoid_mul_kernel_tiling_key.h"
#include "fused_gate_matmul_sigmoid_mul_tiling_data.h"
#include "blaze/epilogue/tile/arch35/sigmoid.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"

namespace FGM {
namespace Detail {

using namespace AscendC;
using Blaze::Gemm::CeilAlign;
using Blaze::Gemm::CeilDiv;
using Blaze::Gemm::Min;
namespace Sync = Blaze::Gemm::Sync;

constexpr uint32_t BF16_BLOCK_ELEMENTS = UB_BLOCK_BYTES / BF16_BYTES;
constexpr uint16_t GATE_READY_FLAG = 0;
constexpr uint16_t SLOT_FREE_FLAG = 2;

constexpr Reg::CastTrait CAST_BF16_TO_FP32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                              RoundMode::UNKNOWN};
constexpr Reg::CastTrait CAST_FP32_TO_BF16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                              RoundMode::CAST_RINT};

template <bool ZeroReduction>
__simd_vf__ inline void MultiplyHeads(__ubuf__ bfloat16_t* input, __ubuf__ bfloat16_t* output,
                                      __ubuf__ bfloat16_t* gate, uint32_t headCount, uint32_t width,
                                      uint32_t ubHeadStride)
{
    constexpr uint32_t FP32_LANES = asc_get_vf_len() / sizeof(float);
    const auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint32_t head = 0; head < headCount; ++head) {
        Reg::RegTensor<float> gateFp32;
        if constexpr (ZeroReduction) {
            Reg::Duplicate(gateFp32, 0.5f, all);
        } else {
            Reg::RegTensor<bfloat16_t> gateBf16;
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(gateBf16, gate + head);
            Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32>(gateFp32, gateBf16, all);
        }

        uint32_t remaining = width;
        for (uint32_t lane = 0; lane < width; lane += FP32_LANES) {
            const auto mask = Reg::UpdateMask<float>(remaining);
            const uint32_t offset = head * ubHeadStride + lane;
            Reg::RegTensor<bfloat16_t> values, rounded;
            Reg::RegTensor<float> valuesFp32;
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(values, input + offset);
            Reg::Cast<float, bfloat16_t, CAST_BF16_TO_FP32>(valuesFp32, values, mask);
            Reg::Mul(valuesFp32, valuesFp32, gateFp32, mask);
            Reg::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(rounded, valuesFp32, mask);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(output + offset, rounded, mask);
        }
    }
}

template <uint32_t CvStages>
class BlockEpilogueFusedGateMatmulSigmoidMul {
public:
    __aicore__ inline void Init(GM_ADDR attention, GM_ADDR y, const FusedGateMatmulSigmoidMulParams& params,
                                uint32_t baseM)
    {
        attentionGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(attention));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
        if (params.k != 0) {
            const uint32_t gateElements = CeilAlign(CeilDiv(baseM * params.n, AIV_PER_AIC), FP32_VECTOR_ELEMENTS);
            pipe_.InitBuffer(logitsQueue_, 1, gateElements * sizeof(float));
            pipe_.InitBuffer(gateBuffer_, gateElements * sizeof(bfloat16_t));
        }
        // Reserve space for the final register load on a partial vector.
        constexpr uint32_t CHUNK_BYTES = (UB_ATTENTION_CHUNK + FP32_VECTOR_ELEMENTS) * sizeof(bfloat16_t);
        pipe_.InitBuffer(inputQueue_, CvStages, CHUNK_BYTES);
        pipe_.InitBuffer(outputQueue_, CvStages, CHUNK_BYTES);
    }

    __aicore__ inline void operator()(GlobalTensor<float>& workspace, uint64_t firstHead, uint32_t headCount,
                                      uint32_t d, uint16_t slot, bool reuse, bool zeroReduction)
    {
        const uint32_t headsPerSubBlock = CeilDiv(headCount, AIV_PER_AIC);
        const uint32_t subHead = GetSubBlockIdx() * headsPerSubBlock;
        const uint32_t localHeads = Min(headCount - subHead, headsPerSubBlock);
        if (zeroReduction) {
            if (localHeads != 0) {
                ProcessHeads<true>(firstHead + subHead, localHeads, d, nullptr);
            }
            return;
        }

        // Both sub-blocks consume the ready flag, including a sub-block with no heads.
        Sync::WaitForCube<Sync::SYNC_MODE_INTRA, PIPE_MTE2>(GATE_READY_FLAG + slot);
        if (localHeads != 0) {
            auto logits = logitsQueue_.template AllocTensor<float>();
            const DataCopyExtParams copy{1, localHeads * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(logits, workspace[subHead], copy, pad);
            logitsQueue_.EnQue(logits);
        }
        if (reuse) {
            // The AIC may overwrite this slot once the MTE2 read on each AIV has finished.
            Sync::NotifyCube<Sync::SYNC_MODE_INTRA, PIPE_MTE2>(SLOT_FREE_FLAG + slot);
        }
        if (localHeads != 0) {
            auto logits = logitsQueue_.template DeQue<float>();
            auto gate = gateBuffer_.template Get<bfloat16_t>();
            auto gateAddr = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
            ComputeSigmoid(logits, gateAddr, localHeads);
            logitsQueue_.FreeTensor(logits);
            PipeBarrier<PIPE_V>();
            ProcessHeads<false>(firstHead + subHead, localHeads, d, gateAddr);
        }
    }

private:
    struct AttentionChunk {
        uint32_t firstHead;
        uint32_t headCount;
        uint32_t firstChannel;
        uint32_t width;
    };

    __aicore__ inline static void ComputeSigmoid(const LocalTensor<float>& logits, __ubuf__ bfloat16_t* gate,
                                                 uint32_t count)
    {
        const int64_t stride = CeilAlign(count, FP32_VECTOR_ELEMENTS);
        auto logitsUb = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub>(reinterpret_cast<__ubuf__ float*>(logits.GetPhyAddr())),
            Blaze::Gemm::MakeNDExtLayout<float>(1L, count, stride));
        auto gateUb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub>(gate),
                                           Blaze::Gemm::MakeNDExtLayout<bfloat16_t>(1L, count, stride));
        Blaze::Epilogue::Tile::Sigmoid::Run(logitsUb, gateUb);
    }

    __aicore__ inline static AttentionChunk NextChunk(uint32_t& head, uint32_t& channel, uint32_t count, uint32_t d)
    {
        const uint32_t width = Min(d - channel, UB_ATTENTION_CHUNK);
        const uint32_t heads = d <= UB_ATTENTION_CHUNK ?
                                   Min(count - head, UB_ATTENTION_CHUNK / CeilAlign(d, BF16_BLOCK_ELEMENTS)) :
                                   1U;
        const AttentionChunk chunk{head, heads, channel, width};
        channel += width;
        if (channel == d) {
            channel = 0;
            head += heads;
        }
        return chunk;
    }

    __aicore__ inline static DataCopyExtParams GetCopyParams(const AttentionChunk& chunk)
    {
        return {static_cast<uint16_t>(chunk.headCount), chunk.width * BF16_BYTES, 0, 0, 0};
    }

    __aicore__ inline void CopyIn(const AttentionChunk& chunk, uint64_t firstHead, uint32_t d)
    {
        auto input = inputQueue_.template AllocTensor<bfloat16_t>();
        const DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
        const uint64_t offset = (firstHead + chunk.firstHead) * d + chunk.firstChannel;
        DataCopyPad(input, attentionGm_[offset], GetCopyParams(chunk), pad);
        inputQueue_.EnQue(input);
    }

    template <bool ZeroReduction>
    __aicore__ inline void ComputeAndStore(const AttentionChunk& chunk, uint64_t firstHead, uint32_t d,
                                           __ubuf__ bfloat16_t* gate)
    {
        auto input = inputQueue_.template DeQue<bfloat16_t>();
        auto output = outputQueue_.template AllocTensor<bfloat16_t>();
        if constexpr (!ZeroReduction) {
            gate += chunk.firstHead;
        }
        asc_vf_call<MultiplyHeads<ZeroReduction>>(reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ bfloat16_t*>(output.GetPhyAddr()), gate,
                                                  chunk.headCount, chunk.width,
                                                  CeilAlign(chunk.width, BF16_BLOCK_ELEMENTS));
        inputQueue_.FreeTensor(input);
        outputQueue_.EnQue(output);
        output = outputQueue_.template DeQue<bfloat16_t>();
        const uint64_t offset = (firstHead + chunk.firstHead) * d + chunk.firstChannel;
        DataCopyPad(yGm_[offset], output, GetCopyParams(chunk));
        outputQueue_.FreeTensor(output);
    }

    template <bool ZeroReduction>
    __aicore__ inline void ProcessHeads(uint64_t firstHead, uint32_t count, uint32_t d, __ubuf__ bfloat16_t* gate)
    {
        uint32_t head = 0;
        uint32_t channel = 0;
        auto chunk = NextChunk(head, channel, count, d);
        CopyIn(chunk, firstHead, d);
        while (head < count) {
            const auto next = NextChunk(head, channel, count, d);
            if constexpr (CvStages == FGM_DOUBLE_STAGE) {
                CopyIn(next, firstHead, d);
            }
            ComputeAndStore<ZeroReduction>(chunk, firstHead, d, gate);
            if constexpr (CvStages == FGM_SINGLE_STAGE) {
                CopyIn(next, firstHead, d);
            }
            chunk = next;
        }
        ComputeAndStore<ZeroReduction>(chunk, firstHead, d, gate);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> logitsQueue_;
    TBuf<QuePosition::VECCALC> gateBuffer_;
    TQue<QuePosition::VECIN, CvStages> inputQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    GlobalTensor<bfloat16_t> attentionGm_;
    GlobalTensor<bfloat16_t> yGm_;
};

} // namespace Detail
} // namespace FGM
