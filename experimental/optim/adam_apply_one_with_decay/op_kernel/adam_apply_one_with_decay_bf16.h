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
 * \file adam_apply_one_with_decay_bf16.h
 * \brief AdamApplyOneWithDecay bfloat16 compute kernel
 * Cast bf16->float -> compute -> Cast float->bf16
 * Note: Due to API limitations (Muls/Adds don't support bf16), all computations are done in float precision
 *
 * Formula:
 *   output0 = input0^2 * mul3_x + input1 * mul2_x
 *   output1 = input2 * mul0_x + input0 * mul1_x
 *   output2 = input3 - (output1 / (sqrt(output0) + add2_y) + input3 * mul4_x) * input4
 */
#ifndef ADAM_APPLY_ONE_WITH_DECAY_BF16_H
#define ADAM_APPLY_ONE_WITH_DECAY_BF16_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adam_apply_one_with_decay_tiling_data.h"

namespace NsAdamApplyOneWithDecay {

using namespace AscendC;

class AdamApplyOneWithDecayBf16Kernel {
public:
    __aicore__ inline AdamApplyOneWithDecayBf16Kernel() {};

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
    // Input/Output queues store bf16
    TQue<QuePosition::VECIN, 2> input0Bf16Queue;
    TQue<QuePosition::VECIN, 2> input1Bf16Queue;
    TQue<QuePosition::VECIN, 2> input2Bf16Queue;
    TQue<QuePosition::VECIN, 2> input3Bf16Queue;
    TQue<QuePosition::VECOUT, 2> output0Bf16Queue;
    TQue<QuePosition::VECOUT, 2> output1Bf16Queue;
    TQue<QuePosition::VECOUT, 2> output2Bf16Queue;
    // Float temp buffers for computation (API doesn't support bf16 for Muls/Adds)
    TBuf<QuePosition::VECCALC> floatInput0;
    TBuf<QuePosition::VECCALC> floatInput1;
    TBuf<QuePosition::VECCALC> floatInput2;
    TBuf<QuePosition::VECCALC> floatInput3;
    TBuf<QuePosition::VECCALC> floatOut0;
    TBuf<QuePosition::VECCALC> floatOut1;
    TBuf<QuePosition::VECCALC> floatOut2;
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;
    GlobalTensor<bfloat16_t> input0GM, input1GM, input2GM, input3GM;
    GlobalTensor<bfloat16_t> output0GM, output1GM, output2GM;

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

__aicore__ inline void AdamApplyOneWithDecayBf16Kernel::Init(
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
    input0GM.SetGlobalBuffer((__gm__ bfloat16_t*)input0 + offset, blockLength_);
    input1GM.SetGlobalBuffer((__gm__ bfloat16_t*)input1 + offset, blockLength_);
    input2GM.SetGlobalBuffer((__gm__ bfloat16_t*)input2 + offset, blockLength_);
    input3GM.SetGlobalBuffer((__gm__ bfloat16_t*)input3 + offset, blockLength_);
    output0GM.SetGlobalBuffer((__gm__ bfloat16_t*)output0 + offset, blockLength_);
    output1GM.SetGlobalBuffer((__gm__ bfloat16_t*)output1 + offset, blockLength_);
    output2GM.SetGlobalBuffer((__gm__ bfloat16_t*)output2 + offset, blockLength_);

    // Read scalar values directly from GM using GlobalTensor.GetValue()
    // Note: Read as bf16 and convert to float for computation
    GlobalTensor<bfloat16_t> scalarInput4GM, scalarMul0_xGM, scalarMul1_xGM;
    GlobalTensor<bfloat16_t> scalarMul2_xGM, scalarMul3_xGM, scalarMul4_xGM, scalarAdd2_yGM;
    scalarInput4GM.SetGlobalBuffer((__gm__ bfloat16_t*)input4, 1);
    scalarMul0_xGM.SetGlobalBuffer((__gm__ bfloat16_t*)mul0_x, 1);
    scalarMul1_xGM.SetGlobalBuffer((__gm__ bfloat16_t*)mul1_x, 1);
    scalarMul2_xGM.SetGlobalBuffer((__gm__ bfloat16_t*)mul2_x, 1);
    scalarMul3_xGM.SetGlobalBuffer((__gm__ bfloat16_t*)mul3_x, 1);
    scalarMul4_xGM.SetGlobalBuffer((__gm__ bfloat16_t*)mul4_x, 1);
    scalarAdd2_yGM.SetGlobalBuffer((__gm__ bfloat16_t*)add2_y, 1);

    // Convert bf16 scalar values to float for computation
    scalar_input4_ = AscendC::ToFloat(scalarInput4GM.GetValue(0));
    scalar_mul0_x_ = AscendC::ToFloat(scalarMul0_xGM.GetValue(0));
    scalar_mul1_x_ = AscendC::ToFloat(scalarMul1_xGM.GetValue(0));
    scalar_mul2_x_ = AscendC::ToFloat(scalarMul2_xGM.GetValue(0));
    scalar_mul3_x_ = AscendC::ToFloat(scalarMul3_xGM.GetValue(0));
    scalar_mul4_x_ = AscendC::ToFloat(scalarMul4_xGM.GetValue(0));
    scalar_add2_y_ = AscendC::ToFloat(scalarAdd2_yGM.GetValue(0));

    // bf16-sized queues
    pipe.InitBuffer(input0Bf16Queue, bufferNum_, ubLength_ * sizeof(bfloat16_t));
    pipe.InitBuffer(input1Bf16Queue, bufferNum_, ubLength_ * sizeof(bfloat16_t));
    pipe.InitBuffer(input2Bf16Queue, bufferNum_, ubLength_ * sizeof(bfloat16_t));
    pipe.InitBuffer(input3Bf16Queue, bufferNum_, ubLength_ * sizeof(bfloat16_t));
    pipe.InitBuffer(output0Bf16Queue, bufferNum_, ubLength_ * sizeof(bfloat16_t));
    pipe.InitBuffer(output1Bf16Queue, bufferNum_, ubLength_ * sizeof(bfloat16_t));
    pipe.InitBuffer(output2Bf16Queue, bufferNum_, ubLength_ * sizeof(bfloat16_t));
    // Float temp buffers for computation (API doesn't support bf16)\

    pipe.InitBuffer(floatInput0, ubLength_ * sizeof(float));
    pipe.InitBuffer(floatInput1, ubLength_ * sizeof(float));
    pipe.InitBuffer(floatInput2, ubLength_ * sizeof(float));
    pipe.InitBuffer(floatInput3, ubLength_ * sizeof(float));
    pipe.InitBuffer(floatOut0, ubLength_ * sizeof(float));
    pipe.InitBuffer(floatOut1, ubLength_ * sizeof(float));
    pipe.InitBuffer(floatOut2, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf0, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(float));
}

__aicore__ inline void AdamApplyOneWithDecayBf16Kernel::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(bfloat16_t));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::LocalTensor<bfloat16_t> in0Local = input0Bf16Queue.template AllocTensor<bfloat16_t>();
    AscendC::DataCopyPad(in0Local, input0GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input0Bf16Queue.EnQue(in0Local);

    AscendC::LocalTensor<bfloat16_t> in1Local = input1Bf16Queue.template AllocTensor<bfloat16_t>();
    AscendC::DataCopyPad(in1Local, input1GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input1Bf16Queue.EnQue(in1Local);

    AscendC::LocalTensor<bfloat16_t> in2Local = input2Bf16Queue.template AllocTensor<bfloat16_t>();
    AscendC::DataCopyPad(in2Local, input2GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input2Bf16Queue.EnQue(in2Local);

    AscendC::LocalTensor<bfloat16_t> in3Local = input3Bf16Queue.template AllocTensor<bfloat16_t>();
    AscendC::DataCopyPad(in3Local, input3GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input3Bf16Queue.EnQue(in3Local);
}

__aicore__ inline void AdamApplyOneWithDecayBf16Kernel::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<bfloat16_t> inBf0 = input0Bf16Queue.template DeQue<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> inBf1 = input1Bf16Queue.template DeQue<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> inBf2 = input2Bf16Queue.template DeQue<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> inBf3 = input3Bf16Queue.template DeQue<bfloat16_t>();

    AscendC::LocalTensor<bfloat16_t> outBf0 = output0Bf16Queue.template AllocTensor<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> outBf1 = output1Bf16Queue.template AllocTensor<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> outBf2 = output2Bf16Queue.template AllocTensor<bfloat16_t>();

    // Cast bf16 to float for all operations (API doesn't support bf16 for Muls/Adds)
    AscendC::LocalTensor<float> floatInputLocal0 = floatInput0.Get<float>();
    AscendC::LocalTensor<float> floatInputLocal1 = floatInput1.Get<float>();
    AscendC::LocalTensor<float> floatInputLocal2 = floatInput2.Get<float>();
    AscendC::LocalTensor<float> floatInputLocal3 = floatInput3.Get<float>();
    AscendC::LocalTensor<float> floatOutLocal0 = floatOut0.Get<float>();
    AscendC::LocalTensor<float> floatOutLocal1 = floatOut1.Get<float>();
    AscendC::LocalTensor<float> floatOutLocal2 = floatOut2.Get<float>();
    AscendC::LocalTensor<float> tmp0 = tmpBuf0.Get<float>();
    AscendC::LocalTensor<float> tmp1 = tmpBuf1.Get<float>();
    AscendC::LocalTensor<float> tmp2 = tmpBuf2.Get<float>();

    // Cast inputs to float
    AscendC::Cast(floatInputLocal0, inBf0, RoundMode::CAST_NONE, currentNum);
    AscendC::Cast(floatInputLocal1, inBf1, RoundMode::CAST_NONE, currentNum);
    AscendC::Cast(floatInputLocal2, inBf2, RoundMode::CAST_NONE, currentNum);
    AscendC::Cast(floatInputLocal3, inBf3, RoundMode::CAST_NONE, currentNum);

    // output0 = input0^2 * mul3_x + input1 * mul2_x (in float)
    AscendC::Mul(tmp0, floatInputLocal0, floatInputLocal0, currentNum);
    AscendC::Muls(tmp0, tmp0, scalar_mul3_x_, currentNum);
    AscendC::Muls(tmp1, floatInputLocal1, scalar_mul2_x_, currentNum);
    AscendC::Add(floatOutLocal0, tmp0, tmp1, currentNum);

    // output1 = input2 * mul0_x + input0 * mul1_x (in float)
    AscendC::Muls(tmp0, floatInputLocal2, scalar_mul0_x_, currentNum);
    AscendC::Muls(tmp1, floatInputLocal0, scalar_mul1_x_, currentNum);
    AscendC::Add(floatOutLocal1, tmp0, tmp1, currentNum);

    // output2 = input3 - (output1 / (sqrt(output0) + add2_y) + input3 * mul4_x) * input4
    AscendC::Sqrt(tmp0, floatOutLocal0, currentNum);
    AscendC::Adds(tmp0, tmp0, scalar_add2_y_, currentNum);
    AscendC::Div(tmp1, floatOutLocal1, tmp0, currentNum);
    AscendC::Muls(tmp2, floatInputLocal3, scalar_mul4_x_, currentNum);
    AscendC::Add(tmp1, tmp1, tmp2, currentNum);
    AscendC::Muls(tmp1, tmp1, scalar_input4_, currentNum);
    // Use tmp0Float as temporary for result (tmp0Float is free after output0 computation)
    AscendC::Sub(floatOutLocal2, floatInputLocal3, tmp1, currentNum);

    // Cast outputs back to bf16
    AscendC::Cast(outBf0, floatOutLocal0, RoundMode::CAST_ROUND, currentNum);
    AscendC::Cast(outBf1, floatOutLocal1, RoundMode::CAST_ROUND, currentNum);
    AscendC::Cast(outBf2, floatOutLocal2, RoundMode::CAST_ROUND, currentNum);

    output0Bf16Queue.template EnQue<bfloat16_t>(outBf0);
    output1Bf16Queue.template EnQue<bfloat16_t>(outBf1);
    output2Bf16Queue.template EnQue<bfloat16_t>(outBf2);
    input0Bf16Queue.FreeTensor(inBf0);
    input1Bf16Queue.FreeTensor(inBf1);
    input2Bf16Queue.FreeTensor(inBf2);
    input3Bf16Queue.FreeTensor(inBf3);
}

__aicore__ inline void AdamApplyOneWithDecayBf16Kernel::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(bfloat16_t));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::LocalTensor<bfloat16_t> outBf0 = output0Bf16Queue.template DeQue<bfloat16_t>();
    AscendC::DataCopyPad(output0GM[progress * ubLength_], outBf0, copyParams);
    output0Bf16Queue.FreeTensor(outBf0);

    AscendC::LocalTensor<bfloat16_t> outBf1 = output1Bf16Queue.template DeQue<bfloat16_t>();
    AscendC::DataCopyPad(output1GM[progress * ubLength_], outBf1, copyParams);
    output1Bf16Queue.FreeTensor(outBf1);

    AscendC::LocalTensor<bfloat16_t> outBf2 = output2Bf16Queue.template DeQue<bfloat16_t>();
    AscendC::DataCopyPad(output2GM[progress * ubLength_], outBf2, copyParams);
    output2Bf16Queue.FreeTensor(outBf2);
}

__aicore__ inline void AdamApplyOneWithDecayBf16Kernel::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t loop = 0; loop < loopCount; loop++) {
        int64_t currentNum = (loop == (loopCount - 1)) ? (blockLength_ - ubLength_ * loop) : ubLength_;
        CopyIn(loop, currentNum);
        Compute(currentNum);
        CopyOut(loop, currentNum);
    }
}

} // namespace NsAdamApplyOneWithDecay

#endif // ADAM_APPLY_ONE_WITH_DECAY_BF16_H
