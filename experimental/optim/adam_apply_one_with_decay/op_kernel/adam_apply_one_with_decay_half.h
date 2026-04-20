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
 * \file adam_apply_one_with_decay_half.h
 * \brief AdamApplyOneWithDecay half TBE-style compute kernel
 * Most operations in half precision, only cast to float32 for sqrt
 *
 * Formula:
 *   output0 = input0^2 * mul3_x + input1 * mul2_x
 *   output1 = input2 * mul0_x + input0 * mul1_x
 *   output2 = input3 - (output1 / (sqrt(output0) + add2_y) + input3 * mul4_x) * input4
 *
 * TBE-style flow:
 *   - Compute output0, output1 in half precision
 *   - Cast output0 to float for sqrt
 *   - Cast sqrt result back to half
 *   - Continue computation in half precision
 */
#ifndef ADAM_APPLY_ONE_WITH_DECAY_HALF_H
#define ADAM_APPLY_ONE_WITH_DECAY_HALF_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adam_apply_one_with_decay_tiling_data.h"

namespace NsAdamApplyOneWithDecay {

using namespace AscendC;

class AdamApplyOneWithDecayHalfKernel {
public:
    __aicore__ inline AdamApplyOneWithDecayHalfKernel() {};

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
    // Input/Output queues store half
    TQue<QuePosition::VECIN, 2> input0HalfQueue;
    TQue<QuePosition::VECIN, 2> input1HalfQueue;
    TQue<QuePosition::VECIN, 2> input2HalfQueue;
    TQue<QuePosition::VECIN, 2> input3HalfQueue;
    TQue<QuePosition::VECOUT, 2> output0HalfQueue;
    TQue<QuePosition::VECOUT, 2> output1HalfQueue;
    TQue<QuePosition::VECOUT, 2> output2HalfQueue;
    // Half temp buffers for most operations
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;
    // Float buffer only for sqrt computation
    TBuf<QuePosition::VECCALC> sqrtBuf;
    GlobalTensor<half> input0GM, input1GM, input2GM, input3GM;
    GlobalTensor<half> output0GM, output1GM, output2GM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int32_t bufferNum_ = 1;
    half scalar_input4_ = 0;
    half scalar_mul0_x_ = 0;
    half scalar_mul1_x_ = 0;
    half scalar_mul2_x_ = 0;
    half scalar_mul3_x_ = 0;
    half scalar_mul4_x_ = 0;
    half scalar_add2_y_ = 0;
};

__aicore__ inline void AdamApplyOneWithDecayHalfKernel::Init(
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
    input0GM.SetGlobalBuffer((__gm__ half*)input0 + offset, blockLength_);
    input1GM.SetGlobalBuffer((__gm__ half*)input1 + offset, blockLength_);
    input2GM.SetGlobalBuffer((__gm__ half*)input2 + offset, blockLength_);
    input3GM.SetGlobalBuffer((__gm__ half*)input3 + offset, blockLength_);
    output0GM.SetGlobalBuffer((__gm__ half*)output0 + offset, blockLength_);
    output1GM.SetGlobalBuffer((__gm__ half*)output1 + offset, blockLength_);
    output2GM.SetGlobalBuffer((__gm__ half*)output2 + offset, blockLength_);

    // Read scalar values directly from GM using GlobalTensor.GetValue()
    GlobalTensor<half> scalarInput4GM, scalarMul0_xGM, scalarMul1_xGM;
    GlobalTensor<half> scalarMul2_xGM, scalarMul3_xGM, scalarMul4_xGM, scalarAdd2_yGM;
    scalarInput4GM.SetGlobalBuffer((__gm__ half*)input4, 1);
    scalarMul0_xGM.SetGlobalBuffer((__gm__ half*)mul0_x, 1);
    scalarMul1_xGM.SetGlobalBuffer((__gm__ half*)mul1_x, 1);
    scalarMul2_xGM.SetGlobalBuffer((__gm__ half*)mul2_x, 1);
    scalarMul3_xGM.SetGlobalBuffer((__gm__ half*)mul3_x, 1);
    scalarMul4_xGM.SetGlobalBuffer((__gm__ half*)mul4_x, 1);
    scalarAdd2_yGM.SetGlobalBuffer((__gm__ half*)add2_y, 1);

    // Get scalar values in half precision
    scalar_input4_ = scalarInput4GM.GetValue(0);
    scalar_mul0_x_ = scalarMul0_xGM.GetValue(0);
    scalar_mul1_x_ = scalarMul1_xGM.GetValue(0);
    scalar_mul2_x_ = scalarMul2_xGM.GetValue(0);
    scalar_mul3_x_ = scalarMul3_xGM.GetValue(0);
    scalar_mul4_x_ = scalarMul4_xGM.GetValue(0);
    scalar_add2_y_ = scalarAdd2_yGM.GetValue(0);

    // Half-sized queues
    pipe.InitBuffer(input0HalfQueue, bufferNum_, ubLength_ * sizeof(half));
    pipe.InitBuffer(input1HalfQueue, bufferNum_, ubLength_ * sizeof(half));
    pipe.InitBuffer(input2HalfQueue, bufferNum_, ubLength_ * sizeof(half));
    pipe.InitBuffer(input3HalfQueue, bufferNum_, ubLength_ * sizeof(half));
    pipe.InitBuffer(output0HalfQueue, bufferNum_, ubLength_ * sizeof(half));
    pipe.InitBuffer(output1HalfQueue, bufferNum_, ubLength_ * sizeof(half));
    pipe.InitBuffer(output2HalfQueue, bufferNum_, ubLength_ * sizeof(half));
    // Half temp buffers for TBE-style computation
    pipe.InitBuffer(tmpBuf0, ubLength_ * sizeof(half));
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(half));
    pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(half));
    // Float buffer for sqrt computation
    pipe.InitBuffer(sqrtBuf, ubLength_ * sizeof(float));
}

__aicore__ inline void AdamApplyOneWithDecayHalfKernel::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(half));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::LocalTensor<half> in0Local = input0HalfQueue.template AllocTensor<half>();
    AscendC::DataCopyPad(in0Local, input0GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input0HalfQueue.EnQue(in0Local);

    AscendC::LocalTensor<half> in1Local = input1HalfQueue.template AllocTensor<half>();
    AscendC::DataCopyPad(in1Local, input1GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input1HalfQueue.EnQue(in1Local);

    AscendC::LocalTensor<half> in2Local = input2HalfQueue.template AllocTensor<half>();
    AscendC::DataCopyPad(in2Local, input2GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input2HalfQueue.EnQue(in2Local);

    AscendC::LocalTensor<half> in3Local = input3HalfQueue.template AllocTensor<half>();
    AscendC::DataCopyPad(in3Local, input3GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input3HalfQueue.EnQue(in3Local);
}

__aicore__ inline void AdamApplyOneWithDecayHalfKernel::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<half> inHalf0 = input0HalfQueue.template DeQue<half>();
    AscendC::LocalTensor<half> inHalf1 = input1HalfQueue.template DeQue<half>();
    AscendC::LocalTensor<half> inHalf2 = input2HalfQueue.template DeQue<half>();
    AscendC::LocalTensor<half> inHalf3 = input3HalfQueue.template DeQue<half>();

    AscendC::LocalTensor<half> outHalf0 = output0HalfQueue.template AllocTensor<half>();
    AscendC::LocalTensor<half> outHalf1 = output1HalfQueue.template AllocTensor<half>();
    AscendC::LocalTensor<half> outHalf2 = output2HalfQueue.template AllocTensor<half>();

    // TBE-style: compute in half, only cast to float for sqrt
    AscendC::LocalTensor<half> tmp0 = tmpBuf0.Get<half>();
    AscendC::LocalTensor<half> tmp1 = tmpBuf1.Get<half>();
    AscendC::LocalTensor<half> tmp2 = tmpBuf2.Get<half>();
    AscendC::LocalTensor<float> sqrtBufFloat = sqrtBuf.Get<float>();

    // output0 = input0^2 * mul3_x + input1 * mul2_x (in half precision)
    AscendC::Mul(tmp0, inHalf0, inHalf0, currentNum);
    AscendC::Muls(tmp0, tmp0, scalar_mul3_x_, currentNum);
    AscendC::Muls(tmp1, inHalf1, scalar_mul2_x_, currentNum);
    AscendC::Add(outHalf0, tmp0, tmp1, currentNum);

    // output1 = input2 * mul0_x + input0 * mul1_x (in half precision)
    AscendC::Muls(tmp0, inHalf2, scalar_mul0_x_, currentNum);
    AscendC::Muls(tmp1, inHalf0, scalar_mul1_x_, currentNum);
    AscendC::Add(outHalf1, tmp0, tmp1, currentNum);

    // output2 = input3 - (output1 / (sqrt(output0) + add2_y) + input3 * mul4_x) * input4
    // Cast outHalf0 to float for sqrt, then cast back to half
    AscendC::Cast(sqrtBufFloat, outHalf0, RoundMode::CAST_NONE, currentNum);
    AscendC::Sqrt(sqrtBufFloat, sqrtBufFloat, currentNum);
    AscendC::Cast(tmp0, sqrtBufFloat, RoundMode::CAST_ROUND, currentNum);
    AscendC::Adds(tmp0, tmp0, scalar_add2_y_, currentNum);
    AscendC::Div(tmp1, outHalf1, tmp0, currentNum);
    AscendC::Muls(tmp2, inHalf3, scalar_mul4_x_, currentNum);
    AscendC::Add(tmp1, tmp1, tmp2, currentNum);
    AscendC::Muls(tmp1, tmp1, scalar_input4_, currentNum);
    AscendC::Sub(outHalf2, inHalf3, tmp1, currentNum);

    output0HalfQueue.template EnQue<half>(outHalf0);
    output1HalfQueue.template EnQue<half>(outHalf1);
    output2HalfQueue.template EnQue<half>(outHalf2);
    input0HalfQueue.FreeTensor(inHalf0);
    input1HalfQueue.FreeTensor(inHalf1);
    input2HalfQueue.FreeTensor(inHalf2);
    input3HalfQueue.FreeTensor(inHalf3);
}

__aicore__ inline void AdamApplyOneWithDecayHalfKernel::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(half));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::LocalTensor<half> outHalf0 = output0HalfQueue.template DeQue<half>();
    AscendC::DataCopyPad(output0GM[progress * ubLength_], outHalf0, copyParams);
    output0HalfQueue.FreeTensor(outHalf0);

    AscendC::LocalTensor<half> outHalf1 = output1HalfQueue.template DeQue<half>();
    AscendC::DataCopyPad(output1GM[progress * ubLength_], outHalf1, copyParams);
    output1HalfQueue.FreeTensor(outHalf1);

    AscendC::LocalTensor<half> outHalf2 = output2HalfQueue.template DeQue<half>();
    AscendC::DataCopyPad(output2GM[progress * ubLength_], outHalf2, copyParams);
    output2HalfQueue.FreeTensor(outHalf2);
}

__aicore__ inline void AdamApplyOneWithDecayHalfKernel::Process()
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

#endif // ADAM_APPLY_ONE_WITH_DECAY_HALF_H
