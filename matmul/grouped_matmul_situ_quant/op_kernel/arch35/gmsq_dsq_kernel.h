/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file gmsq_dsq_kernel.h
 * \brief Stage-2 of grouped_matmul_situ_quant: Situ activation + per-row dynamic INT8 quantization.
 *
 * Ported from vllm-ascend csrc/moe/dequant_situ_quant (DequantSituQuantK3Kernel<bfloat16_t>,
 * tiling key DSQ_BF16_DYNAMIC). This is the "swiglu -> Situ" activation replacement requested
 * by the fusion: the activation sequence is the K3 BF16 Situ formula
 *     y = beta * tanh(g/beta) * sigmoid(g) * linearBeta * tanh(u/linearBeta)
 * with per-row symmetric quantization y_int8 = rint(y / (absmax/127)).
 *
 * Porting changes vs. the K3 source:
 *   1. BF16-only: the INT32 (W4A8) branch, expert routing, weightScale/activationScale/bias and
 *      groupIndex inputs are all removed; the input is the stage-1 GMM output in the workspace.
 *   2. Both Tanh calls are out-of-place (AscendC::Tanh forbids src/dst overlap on dav_3510);
 *      tmpBuf is widened to 4*H floats to host the tanh source/destination copies.
 *   3. The DynamicQuant reduction sequence is kept identical to the K3 source, including its
 *      second WholeReduceMax. Do not simplify this sequence based only on host-side arithmetic:
 *      the device reduction primitive's intermediate layout is part of the numerical contract.
 *   4. The kernel runs only on AIV of the mixed launch; the caller guards with ASCEND_IS_AIV.
 */
#pragma once

#include "kernel_operator.h"
#include "grouped_matmul_situ_quant_tiling_data.h"

namespace GMSQ {

constexpr int64_t GMSQ_MASK_FP32 = 256 / sizeof(float); // 64 fp32 elements per repeat
constexpr int64_t GMSQ_MASK_BLK_STRIDE = 8;             // 8 blocks x 32B = 256B = 1 repeat
constexpr float GMSQ_DYNAMIC_QUANT_FACTOR = 1.0f / 127.0f;

class GmsqSituQuantKernel {
public:
    __aicore__ inline explicit GmsqSituQuantKernel(AscendC::TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale, const GroupedMatmulSituQuantTilingData *tilingData)
    {
        tilingData_ = tilingData;
        const GmsqDsqTiling &dsq = tilingData->dsq;
        blockIdx_ = AscendC::GetBlockIdx();
        rowLen_ = static_cast<int64_t>(dsq.rowLen);
        inputWidth_ = static_cast<int64_t>(dsq.inputWidth);
        outputWidth_ = static_cast<int64_t>(dsq.outputWidth);
        usedCoreNum_ = static_cast<int64_t>(dsq.usedCoreNum);
        activateLeft_ = dsq.activateLeft;
        beta_ = dsq.beta;
        linearBeta_ = dsq.linearBeta;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x), rowLen_ * inputWidth_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(y), rowLen_ * outputWidth_);
        scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale), rowLen_);

        const int64_t inputBytes = inputWidth_ * static_cast<int64_t>(sizeof(bfloat16_t));
        const int64_t outputBytes = outputWidth_ * static_cast<int64_t>(sizeof(int8_t)) + 32;
        pipe_->InitBuffer(xQueue_, 1, inputBytes);
        pipe_->InitBuffer(dequantBuf_, inputWidth_ * static_cast<int64_t>(sizeof(float)));
        pipe_->InitBuffer(outQueue_, 1, outputBytes);
        // 4*H floats: [0:H] tanh src, [H:2H] tanh dst / sigmoid result,
        // [2H:3H] sigmoid intermediate, [3H:4H] ones.
        pipe_->InitBuffer(tmpBuf_, inputWidth_ * 2 * static_cast<int64_t>(sizeof(float)));
    }

    __aicore__ inline void Process()
    {
        if (usedCoreNum_ <= 0 || blockIdx_ >= usedCoreNum_) {
            return;
        }
        ProcessGroup(0, rowLen_);
    }

private:
    __aicore__ inline void ProcessGroup(int64_t groupOffset, int64_t groupRows)
    {
        const int64_t rowsPerCore = (groupRows + usedCoreNum_ - 1) / usedCoreNum_;
        const int64_t localGroupOffset = blockIdx_ * rowsPerCore;
        if (localGroupOffset >= groupRows) {
            return;
        }
        const int64_t localRows =
            groupRows - localGroupOffset < rowsPerCore ? groupRows - localGroupOffset : rowsPerCore;
        const int64_t firstRow = groupOffset + localGroupOffset;

        for (int64_t localRow = 0; localRow < localRows; ++localRow) {
            const int64_t rowIdx = firstRow + localRow;
            CopyInRow(rowIdx);
            ComputeRow();
            CopyOutRow(rowIdx);
        }
    }

    __aicore__ inline void CopyInRow(int64_t rowIdx)
    {
        const uint32_t inputBytes = static_cast<uint32_t>(inputWidth_ * sizeof(bfloat16_t));
        AscendC::DataCopyExtParams params{1, inputBytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};
        auto xLocal = xQueue_.AllocTensor<bfloat16_t>();
        AscendC::DataCopyPad(xLocal, xGm_[rowIdx * inputWidth_], params, padParams);
        xQueue_.EnQue(xLocal);
    }

    __aicore__ inline void ComputeRow()
    {
        auto xLocal = xQueue_.DeQue<bfloat16_t>();
        auto xLocalF32 = dequantBuf_.Get<float>();
        AscendC::Cast(xLocalF32, xLocal, AscendC::RoundMode::CAST_NONE, inputWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        xQueue_.FreeTensor(xLocal);

        auto temp = tmpBuf_.Get<float>();
        const int64_t gateOffset = (activateLeft_ == 1U) ? 0 : outputWidth_;
        const int64_t upOffset = (activateLeft_ == 1U) ? outputWidth_ : 0;
        auto gate = xLocalF32[gateOffset];
        auto up = xLocalF32[upOffset];
        auto t0 = temp;                 // [0:H]  tanh source
        auto t1 = temp[outputWidth_];   // [H:2H] tanh dst / sigmoid result
        auto s2 = temp[2 * outputWidth_]; // [2H:3H] sigmoid intermediate
        auto s3 = temp[3 * outputWidth_]; // [3H:4H] ones

        // ---- gate branch: gate = beta * tanh(g / beta) * sigmoid(g) ----
        AscendC::Adds(s2, gate, 0.0f, outputWidth_);       // s2 = g (backup for sigmoid)
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(t0, gate, 1.0f / beta_, outputWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Tanh(t1, t0, outputWidth_);               // out-of-place Tanh (dav_3510)
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(gate, t1, beta_, outputWidth_);      // gate = beta * tanh(g / beta)
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(s2, s2, -1.0f, outputWidth_);        // s2 = -g
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(s2, s2, outputWidth_);                // s2 = exp(-g)
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(s2, s2, 1.0f, outputWidth_);         // s2 = 1 + exp(-g)
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate<float>(s3, 1.0f, outputWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(t1, s3, s2, outputWidth_);            // t1 = sigmoid(g)
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(gate, gate, t1, outputWidth_);        // gate = situ_a
        AscendC::PipeBarrier<PIPE_V>();

        // ---- up branch: up = linearBeta * tanh(u / linearBeta) ----
        if (linearBeta_ > 0.0f) {
            AscendC::Muls(t0, up, 1.0f / linearBeta_, outputWidth_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Tanh(t1, t0, outputWidth_);           // out-of-place Tanh (dav_3510)
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(up, t1, linearBeta_, outputWidth_);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Mul(up, gate, up, outputWidth_);          // up = y (final Situ output)
        AscendC::PipeBarrier<PIPE_V>();

        DynamicQuant(up, temp);
    }

    __aicore__ inline void DynamicQuant(AscendC::LocalTensor<float> &situ, AscendC::LocalTensor<float> &temp)
    {
        AscendC::Abs(temp, situ, outputWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        ComputeReduceMax(temp);
        AscendC::PipeBarrier<PIPE_V>();
        // Keep the K3 baseline's second-stage reduction exactly.  The previous
        // port treated it as redundant, but packed-INT4 and pre-expanded-INT8
        // both showed the same precision failures, isolating the shared Situ
        // path rather than weight expansion.  On device, the intermediate
        // layout produced by ComputeReduceMax must not be inferred from the
        // scalar-looking C++ API alone.
        AscendC::WholeReduceMax(temp, temp, GMSQ_MASK_FP32, 1, GMSQ_MASK_BLK_STRIDE, 1,
                                GMSQ_MASK_BLK_STRIDE, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_V>();

        auto eventVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(eventVToS);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(eventVToS);
        float scaleValue = temp.GetValue(0) * GMSQ_DYNAMIC_QUANT_FACTOR; // absmax / 127
        if (scaleValue <= 0.0f) {
            scaleValue = 1.0f; // all-zero row guard
        }
        AscendC::Muls(situ, situ, 1.0f / scaleValue, outputWidth_);
        AscendC::PipeBarrier<PIPE_V>();

        auto outLocal = outQueue_.AllocTensor<float>();
        auto yLocal = outLocal.ReinterpretCast<int8_t>();
        // Scale is packed after the int8 data, aligned to the float boundary.
        const int64_t scaleIdx = (outputWidth_ + static_cast<int64_t>(sizeof(float)) - 1) / sizeof(float);
        auto scaleLocal = outLocal[scaleIdx];
        AscendC::Duplicate<float>(scaleLocal, scaleValue, 1);
        AscendC::PipeBarrier<PIPE_V>();
        CastFloatToInt8(situ, temp, yLocal);
        outQueue_.EnQue<float>(outLocal);
    }

    __aicore__ inline void ComputeReduceMax(const AscendC::LocalTensor<float> &temp)
    {
        const uint32_t vectorCycles = static_cast<uint32_t>(outputWidth_ / GMSQ_MASK_FP32);
        const uint32_t remainder = static_cast<uint32_t>(outputWidth_ % GMSQ_MASK_FP32);

        if (vectorCycles > 1) {
            AscendC::BinaryRepeatParams repeatParams;
            repeatParams.dstBlkStride = 1;
            repeatParams.src0BlkStride = 1;
            repeatParams.src1BlkStride = 1;
            repeatParams.dstRepStride = 0;               // all repeats fold into temp[0:64]
            repeatParams.src0RepStride = GMSQ_MASK_BLK_STRIDE;
            repeatParams.src1RepStride = 0;
            AscendC::Max(temp, temp[GMSQ_MASK_FP32], temp, GMSQ_MASK_FP32, static_cast<uint8_t>(vectorCycles - 1),
                         repeatParams);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (remainder > 0 && vectorCycles > 0) {
            AscendC::Max(temp, temp[vectorCycles * GMSQ_MASK_FP32], temp, remainder, 1, {1, 1, 1, 0, 8, 0});
            AscendC::PipeBarrier<PIPE_V>();
        }
        const uint32_t mask = vectorCycles > 0 ? GMSQ_MASK_FP32 : outputWidth_;
        AscendC::WholeReduceMax(temp, temp, mask, 1, GMSQ_MASK_BLK_STRIDE, 1, GMSQ_MASK_BLK_STRIDE,
                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    }

    // Three-hop cast chain: F32 --RINT--> I32 --ROUND(deqScale=1.0)--> F16 --TRUNC--> I8.
    __aicore__ inline void CastFloatToInt8(const AscendC::LocalTensor<float> &src, AscendC::LocalTensor<float> &temp,
                                           AscendC::LocalTensor<int8_t> &dst)
    {
        auto tempInt32 = temp[outputWidth_].ReinterpretCast<int32_t>();
        AscendC::Cast(tempInt32, src, AscendC::RoundMode::CAST_RINT, outputWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetDeqScale(static_cast<half>(1.0f));

        auto tempHalf = temp.ReinterpretCast<half>();
        AscendC::Cast(tempHalf, tempInt32, AscendC::RoundMode::CAST_ROUND, outputWidth_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dst, tempHalf, AscendC::RoundMode::CAST_TRUNC, outputWidth_);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOutRow(int64_t rowIdx)
    {
        auto outLocal = outQueue_.DeQue<float>();
        auto yLocal = outLocal.ReinterpretCast<int8_t>();
        const int64_t scaleIdx = (outputWidth_ + static_cast<int64_t>(sizeof(float)) - 1) / sizeof(float);
        auto scaleLocal = outLocal[scaleIdx];

        AscendC::DataCopyExtParams yParams{1, static_cast<uint32_t>(outputWidth_ * sizeof(int8_t)), 0, 0, 0};
        AscendC::DataCopyPad(yGm_[rowIdx * outputWidth_], yLocal, yParams);
        AscendC::DataCopyExtParams scaleParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(scaleGm_[rowIdx], scaleLocal, scaleParams);
        outQueue_.FreeTensor(outLocal);
    }

    AscendC::TPipe *pipe_ = nullptr;
    const GroupedMatmulSituQuantTilingData *tilingData_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t rowLen_ = 0;
    int64_t inputWidth_ = 0;
    int64_t outputWidth_ = 0;
    int64_t usedCoreNum_ = 0;
    uint32_t activateLeft_ = 1;
    float beta_ = 4.0f;
    float linearBeta_ = 25.0f;

    AscendC::GlobalTensor<bfloat16_t> xGm_;
    AscendC::GlobalTensor<int8_t> yGm_;
    AscendC::GlobalTensor<float> scaleGm_;

    AscendC::TQue<AscendC::QuePosition::VECIN, 1> xQueue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dequantBuf_;
};

} // namespace GMSQ
