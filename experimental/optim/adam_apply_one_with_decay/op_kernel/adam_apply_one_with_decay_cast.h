/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adam_apply_one_with_decay_cast.h
 * \brief AdamApplyOneWithDecay half/bfloat16 cast compute kernel
 * Cast TIn->float -> compute -> Cast float->TIn
 *
 * Formula:
 *   output0 = input0^2 * mul3_x + input1 * mul2_x
 *   output1 = input2 * mul0_x + input0 * mul1_x
 *   output2 = input3 - ((output1 / sqrt(output0) + add2_y) + input3 * mul4_x) * input4
 */
#ifndef ADAM_APPLY_ONE_WITH_DECAY_CAST_H
#define ADAM_APPLY_ONE_WITH_DECAY_CAST_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adam_apply_one_with_decay_tiling_data.h"

namespace NsAdamApplyOneWithDecay {

using namespace AscendC;

template <typename TIn>
class AdamApplyOneWithDecayCastKernel {
    static_assert(std::is_same_v<TIn, half> || std::is_same_v<TIn, bfloat16_t>,
                  "CastKernel only supports half and bfloat16_t");

public:
    __aicore__ inline AdamApplyOneWithDecayCastKernel() {};

    __aicore__ inline void Init(GM_ADDR input0, GM_ADDR input1, GM_ADDR input2, GM_ADDR input3,
                                GM_ADDR input4, GM_ADDR mul0_x, GM_ADDR mul1_x, GM_ADDR mul2_x,
                                GM_ADDR mul3_x, GM_ADDR mul4_x, GM_ADDR add2_y,
                                GM_ADDR output0, GM_ADDR output1, GM_ADDR output2,
                                const AdamApplyOneWithDecayTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    // Input/Output queues store TIn (half/bf16)
    TQue<QuePosition::VECIN, 2> input0Queue;
    TQue<QuePosition::VECIN, 2> input1Queue;
    TQue<QuePosition::VECIN, 2> input2Queue;
    TQue<QuePosition::VECIN, 2> input3Queue;
    TQue<QuePosition::VECOUT, 2> output0Queue;
    TQue<QuePosition::VECOUT, 2> output1Queue;
    TQue<QuePosition::VECOUT, 2> output2Queue;
    // Temp buffers store TIn for most computations (not converted to float)
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;
    TBuf<QuePosition::VECCALC> tmpBuf3;
    // Float buffer only for sqrt computation (only cast when needed)
    TBuf<QuePosition::VECCALC> sqrtBuf;
    GlobalTensor<TIn> input0GM, input1GM, input2GM, input3GM;
    GlobalTensor<TIn> output0GM, output1GM, output2GM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int32_t bufferNum_ = 1;
    float scalar_input4_ = 0;
    float scalar_mul0_x_ = 0;
    float scalar_mul1_x_ = 0;
    float scalar_mul2_x_ = 0;
    float scalar_mul3_x_ = 0;
    float scalar_mul4_x_ = 0;
    float scalar_add2_y_ = 0;
};

template <typename TIn>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn>::Init(
    GM_ADDR input0, GM_ADDR input1, GM_ADDR input2, GM_ADDR input3,
    GM_ADDR input4, GM_ADDR mul0_x, GM_ADDR mul1_x, GM_ADDR mul2_x,
    GM_ADDR mul3_x, GM_ADDR mul4_x, GM_ADDR add2_y,
    GM_ADDR output0, GM_ADDR output1, GM_ADDR output2,
    const AdamApplyOneWithDecayTilingData* tilingData)
{
    bufferNum_ = tilingData->useDoubleBuffer ? 2 : 1;
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * blockIdx;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    int64_t offset = tilingData->blockFactor * blockIdx;
    input0GM.SetGlobalBuffer((__gm__ TIn*)input0 + offset, blockLength_);
    input1GM.SetGlobalBuffer((__gm__ TIn*)input1 + offset, blockLength_);
    input2GM.SetGlobalBuffer((__gm__ TIn*)input2 + offset, blockLength_);
    input3GM.SetGlobalBuffer((__gm__ TIn*)input3 + offset, blockLength_);
    output0GM.SetGlobalBuffer((__gm__ TIn*)output0 + offset, blockLength_);
    output1GM.SetGlobalBuffer((__gm__ TIn*)output1 + offset, blockLength_);
    output2GM.SetGlobalBuffer((__gm__ TIn*)output2 + offset, blockLength_);

    // Read scalar values from tiling data (already converted to float on host side)
    scalar_input4_ = tilingData->scalar_input4;
    scalar_mul0_x_ = tilingData->scalar_mul0_x;
    scalar_mul1_x_ = tilingData->scalar_mul1_x;
    scalar_mul2_x_ = tilingData->scalar_mul2_x;
    scalar_mul3_x_ = tilingData->scalar_mul3_x;
    scalar_mul4_x_ = tilingData->scalar_mul4_x;
    scalar_add2_y_ = tilingData->scalar_add2_y;

    // TIn-sized queues
    pipe.InitBuffer(input0Queue, bufferNum_, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(input1Queue, bufferNum_, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(input2Queue, bufferNum_, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(input3Queue, bufferNum_, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(output0Queue, bufferNum_, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(output1Queue, bufferNum_, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(output2Queue, bufferNum_, ubLength_ * sizeof(TIn));
    // TIn-sized temp buffers for most computations
    pipe.InitBuffer(tmpBuf0, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(tmpBuf3, ubLength_ * sizeof(TIn));
    // Float buffer only for sqrt computation
    pipe.InitBuffer(sqrtBuf, ubLength_ * sizeof(float));
}

template <typename TIn>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(TIn));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::LocalTensor<TIn> in0Local = input0Queue.template AllocTensor<TIn>();
    AscendC::DataCopyPad(in0Local, input0GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input0Queue.EnQue(in0Local);

    AscendC::LocalTensor<TIn> in1Local = input1Queue.template AllocTensor<TIn>();
    AscendC::DataCopyPad(in1Local, input1GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input1Queue.EnQue(in1Local);

    AscendC::LocalTensor<TIn> in2Local = input2Queue.template AllocTensor<TIn>();
    AscendC::DataCopyPad(in2Local, input2GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input2Queue.EnQue(in2Local);

    AscendC::LocalTensor<TIn> in3Local = input3Queue.template AllocTensor<TIn>();
    AscendC::DataCopyPad(in3Local, input3GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input3Queue.EnQue(in3Local);
}

template <typename TIn>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<TIn> in0 = input0Queue.template DeQue<TIn>();
    AscendC::LocalTensor<TIn> in1 = input1Queue.template DeQue<TIn>();
    AscendC::LocalTensor<TIn> in2 = input2Queue.template DeQue<TIn>();
    AscendC::LocalTensor<TIn> in3 = input3Queue.template DeQue<TIn>();

    AscendC::LocalTensor<TIn> out0 = output0Queue.template AllocTensor<TIn>();
    AscendC::LocalTensor<TIn> out1 = output1Queue.template AllocTensor<TIn>();
    AscendC::LocalTensor<TIn> out2 = output2Queue.template AllocTensor<TIn>();

    // TIn temp buffers for most computations (stay in half/bf16 precision)
    AscendC::LocalTensor<TIn> tmp0 = tmpBuf0.Get<TIn>();
    AscendC::LocalTensor<TIn> tmp1 = tmpBuf1.Get<TIn>();
    AscendC::LocalTensor<TIn> tmp2 = tmpBuf2.Get<TIn>();
    AscendC::LocalTensor<TIn> tmp3 = tmpBuf3.Get<TIn>();
    // Float buffer only for sqrt computation
    AscendC::LocalTensor<float> sqrtTmp = sqrtBuf.Get<float>();

    // output0 = input0^2 * mul3_x + input1 * mul2_x (computed in TIn precision)
    AscendC::Mul(tmp0, in0, in0, currentNum);              // tmp0 = input0^2
    AscendC::Muls(tmp0, tmp0, scalar_mul3_x_, currentNum); // tmp0 = input0^2 * mul3_x
    AscendC::Muls(tmp1, in1, scalar_mul2_x_, currentNum);  // tmp1 = input1 * mul2_x
    AscendC::Add(out0, tmp0, tmp1, currentNum);            // output0 = tmp0 + tmp1

    // output1 = input2 * mul0_x + input0 * mul1_x (computed in TIn precision)
    AscendC::Muls(tmp0, in2, scalar_mul0_x_, currentNum);  // tmp0 = input2 * mul0_x
    AscendC::Muls(tmp1, in0, scalar_mul1_x_, currentNum);  // tmp1 = input0 * mul1_x
    AscendC::Add(out1, tmp0, tmp1, currentNum);            // output1 = tmp0 + tmp1

    // output2 = input3 - ((output1 / sqrt(output0) + add2_y) + input3 * mul4_x) * input4
    // Need to cast output0 to float for sqrt computation only
    AscendC::LocalTensor<float> fOut0 = reinterpret_cast<AscendC::LocalTensor<float>&>(tmp0);  // reuse tmp0 as float
    AscendC::Cast(fOut0, out0, RoundMode::CAST_NONE, currentNum);  // Cast output0 to float for sqrt
    AscendC::Sqrt(sqrtTmp, fOut0, currentNum);                      // sqrtTmp = sqrt(output0) in fp32
    AscendC::LocalTensor<float> fOut1 = reinterpret_cast<AscendC::LocalTensor<float>&>(tmp2);  // reuse tmp2 as float
    AscendC::Cast(fOut1, out1, RoundMode::CAST_NONE, currentNum);  // Cast output1 to float for division
    AscendC::Adds(sqrtTmp, sqrtTmp, scalar_add2_y_, currentNum);    // sqrtTmp = sqrt(output0) + add2_y
    AscendC::Div(sqrtTmp, fOut1, sqrtTmp, currentNum);              // sqrtTmp = output1 / (sqrt(output0) + add2_y)
    AscendC::Muls(tmp3, in3, scalar_mul4_x_, currentNum);          // tmp3 = input3 * mul4_x (in TIn)
    // Cast sqrtTmp back to TIn for remaining computation
    AscendC::LocalTensor<TIn> sqrtResult = reinterpret_cast<AscendC::LocalTensor<TIn>&>(tmp1);  // reuse tmp1
    AscendC::Cast(sqrtResult, sqrtTmp, RoundMode::CAST_ROUND, currentNum);  // Cast back to TIn
    AscendC::Add(tmp1, sqrtResult, tmp3, currentNum);                       // tmp1 = sqrt_result + input3 * mul4_x
    AscendC::Muls(tmp1, tmp1, scalar_input4_, currentNum);                  // tmp1 = tmp1 * input4
    AscendC::Sub(out2, in3, tmp1, currentNum);                              // output2 = input3 - tmp1

    output0Queue.template EnQue<TIn>(out0);
    output1Queue.template EnQue<TIn>(out1);
    output2Queue.template EnQue<TIn>(out2);
    input0Queue.FreeTensor(in0);
    input1Queue.FreeTensor(in1);
    input2Queue.FreeTensor(in2);
    input3Queue.FreeTensor(in3);
}

template <typename TIn>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(TIn));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::LocalTensor<TIn> out0 = output0Queue.template DeQue<TIn>();
    AscendC::DataCopyPad(output0GM[progress * ubLength_], out0, copyParams);
    output0Queue.FreeTensor(out0);

    AscendC::LocalTensor<TIn> out1 = output1Queue.template DeQue<TIn>();
    AscendC::DataCopyPad(output1GM[progress * ubLength_], out1, copyParams);
    output1Queue.FreeTensor(out1);

    AscendC::LocalTensor<TIn> out2 = output2Queue.template DeQue<TIn>();
    AscendC::DataCopyPad(output2GM[progress * ubLength_], out2, copyParams);
    output2Queue.FreeTensor(out2);
}

template <typename TIn>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAdamApplyOneWithDecay

#endif // ADAM_APPLY_ONE_WITH_DECAY_CAST_H
