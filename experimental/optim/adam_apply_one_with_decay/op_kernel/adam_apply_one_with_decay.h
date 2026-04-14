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
 * \file adam_apply_one_with_decay.h
 * \brief AdamApplyOneWithDecay kernel class definition
 *
 * Formula:
 *   output0 = input0^2 * mul3_x + input1 * mul2_x
 *   output1 = input2 * mul0_x + input0 * mul1_x
 *   output2 = input3 - ((output1 / sqrt(output0) + add2_y) + input3 * mul4_x) * input4
 *
 * input0-input3: broadcast tensors, input4/mul0_x-mul4_x/add2_y: scalar tensors (shape [1])
 *
 * Two kernel classes:
 *   - AdamApplyOneWithDecayKernel<float, BUFFER_MODE>: for float (direct compute)
 *   - AdamApplyOneWithDecayCastKernel<TIn, BUFFER_MODE>: for half/bfloat16 (Cast->float->compute->Cast->TIn)
 */
#ifndef ADAM_APPLY_ONE_WITH_DECAY_H
#define ADAM_APPLY_ONE_WITH_DECAY_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adam_apply_one_with_decay_tiling_data.h"
#include "adam_apply_one_with_decay_tiling_key.h"

namespace NsAdamApplyOneWithDecay {

using namespace AscendC;

// ============================================================================
// AdamApplyOneWithDecayKernel: float direct compute path
// ============================================================================
template <typename T, int BUFFER_MODE>
class AdamApplyOneWithDecayKernel {
    static_assert(std::is_same_v<T, float>, "Direct kernel only supports float; use CastKernel for half/bf16");
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline AdamApplyOneWithDecayKernel() {};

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
    TQue<QuePosition::VECIN, BUFFER_NUM> input0Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> input1Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> input2Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> input3Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> output0Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> output1Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> output2Queue;
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;
    TBuf<QuePosition::VECCALC> tmpBuf3;

    GlobalTensor<T> input0GM, input1GM, input2GM, input3GM;
    GlobalTensor<T> input4GM, mul0XGM, mul1XGM, mul2XGM, mul3XGM, mul4XGM, add2YGM;
    GlobalTensor<T> output0GM, output1GM, output2GM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    T scalar_input4_ = 0;
    T scalar_mul0_x_ = 0;
    T scalar_mul1_x_ = 0;
    T scalar_mul2_x_ = 0;
    T scalar_mul3_x_ = 0;
    T scalar_mul4_x_ = 0;
    T scalar_add2_y_ = 0;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayKernel<T, BUFFER_MODE>::Init(
    GM_ADDR input0, GM_ADDR input1, GM_ADDR input2, GM_ADDR input3,
    GM_ADDR input4, GM_ADDR mul0_x, GM_ADDR mul1_x, GM_ADDR mul2_x,
    GM_ADDR mul3_x, GM_ADDR mul4_x, GM_ADDR add2_y,
    GM_ADDR output0, GM_ADDR output1, GM_ADDR output2,
    const AdamApplyOneWithDecayTilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * blockIdx;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    int64_t offset = tilingData->blockFactor * blockIdx;
    input0GM.SetGlobalBuffer((__gm__ T*)input0 + offset, blockLength_);
    input1GM.SetGlobalBuffer((__gm__ T*)input1 + offset, blockLength_);
    input2GM.SetGlobalBuffer((__gm__ T*)input2 + offset, blockLength_);
    input3GM.SetGlobalBuffer((__gm__ T*)input3 + offset, blockLength_);
    output0GM.SetGlobalBuffer((__gm__ T*)output0 + offset, blockLength_);
    output1GM.SetGlobalBuffer((__gm__ T*)output1 + offset, blockLength_);
    output2GM.SetGlobalBuffer((__gm__ T*)output2 + offset, blockLength_);

    // Scalar inputs: read the single element from global memory
    input4GM.SetGlobalBuffer((__gm__ T*)input4, 1);
    mul0XGM.SetGlobalBuffer((__gm__ T*)mul0_x, 1);
    mul1XGM.SetGlobalBuffer((__gm__ T*)mul1_x, 1);
    mul2XGM.SetGlobalBuffer((__gm__ T*)mul2_x, 1);
    mul3XGM.SetGlobalBuffer((__gm__ T*)mul3_x, 1);
    mul4XGM.SetGlobalBuffer((__gm__ T*)mul4_x, 1);
    add2YGM.SetGlobalBuffer((__gm__ T*)add2_y, 1);

    // Read scalar values once during Init
    // Use a small local tensor to read 1 element from GM
    LocalTensor<T> scalarTmp;
    // Note: We use GetValue to read single scalars from GM
    scalar_input4_ = input4GM.GetValue(0);
    scalar_mul0_x_ = mul0XGM.GetValue(0);
    scalar_mul1_x_ = mul1XGM.GetValue(0);
    scalar_mul2_x_ = mul2XGM.GetValue(0);
    scalar_mul3_x_ = mul3XGM.GetValue(0);
    scalar_mul4_x_ = mul4XGM.GetValue(0);
    scalar_add2_y_ = add2YGM.GetValue(0);

    pipe.InitBuffer(input0Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(input1Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(input2Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(input3Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(output0Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(output1Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(output2Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf0, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf3, ubLength_ * sizeof(T));
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayKernel<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::LocalTensor<T> in0Local = input0Queue.template AllocTensor<T>();
    AscendC::DataCopyPad(in0Local, input0GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input0Queue.EnQue(in0Local);

    AscendC::LocalTensor<T> in1Local = input1Queue.template AllocTensor<T>();
    AscendC::DataCopyPad(in1Local, input1GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input1Queue.EnQue(in1Local);

    AscendC::LocalTensor<T> in2Local = input2Queue.template AllocTensor<T>();
    AscendC::DataCopyPad(in2Local, input2GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input2Queue.EnQue(in2Local);

    AscendC::LocalTensor<T> in3Local = input3Queue.template AllocTensor<T>();
    AscendC::DataCopyPad(in3Local, input3GM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    input3Queue.EnQue(in3Local);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayKernel<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> in0 = input0Queue.template DeQue<T>();
    AscendC::LocalTensor<T> in1 = input1Queue.template DeQue<T>();
    AscendC::LocalTensor<T> in2 = input2Queue.template DeQue<T>();
    AscendC::LocalTensor<T> in3 = input3Queue.template DeQue<T>();

    AscendC::LocalTensor<T> out0 = output0Queue.template AllocTensor<T>();
    AscendC::LocalTensor<T> out1 = output1Queue.template AllocTensor<T>();
    AscendC::LocalTensor<T> out2 = output2Queue.template AllocTensor<T>();

    AscendC::LocalTensor<T> tmp0 = tmpBuf0.Get<T>();
    AscendC::LocalTensor<T> tmp1 = tmpBuf1.Get<T>();
    AscendC::LocalTensor<T> tmp2 = tmpBuf2.Get<T>();
    AscendC::LocalTensor<T> tmp3 = tmpBuf3.Get<T>();

    // output0 = input0^2 * mul3_x + input1 * mul2_x
    AscendC::Mul(tmp0, in0, in0, currentNum);           // tmp0 = input0^2
    AscendC::Muls(tmp0, tmp0, scalar_mul3_x_, currentNum); // tmp0 = input0^2 * mul3_x
    AscendC::Muls(tmp1, in1, scalar_mul2_x_, currentNum);  // tmp1 = input1 * mul2_x
    AscendC::Add(out0, tmp0, tmp1, currentNum);            // output0 = tmp0 + tmp1

    // output1 = input2 * mul0_x + input0 * mul1_x
    AscendC::Muls(tmp0, in2, scalar_mul0_x_, currentNum);  // tmp0 = input2 * mul0_x
    AscendC::Muls(tmp1, in0, scalar_mul1_x_, currentNum);  // tmp1 = input0 * mul1_x
    AscendC::Add(out1, tmp0, tmp1, currentNum);            // output1 = tmp0 + tmp1

    // output2 = input3 - ((output1 / sqrt(output0) + add2_y) + input3 * mul4_x) * input4
    AscendC::Sqrt(tmp0, out0, currentNum);                 // tmp0 = sqrt(output0)
    AscendC::Adds(tmp0, tmp0, scalar_add2_y_, currentNum); // tmp0 = sqrt(output0) + add2_y
    AscendC::Div(tmp1, out1, tmp0, currentNum);            // tmp1 = output1 / tmp0
    AscendC::Muls(tmp2, in3, scalar_mul4_x_, currentNum);  // tmp2 = input3 * mul4_x
    AscendC::Add(tmp1, tmp1, tmp2, currentNum);            // tmp1 = tmp1 + tmp2
    AscendC::Muls(tmp1, tmp1, scalar_input4_, currentNum); // tmp1 = tmp1 * input4
    AscendC::Sub(out2, in3, tmp1, currentNum);             // output2 = input3 - tmp1

    output0Queue.template EnQue<T>(out0);
    output1Queue.template EnQue<T>(out1);
    output2Queue.template EnQue<T>(out2);
    input0Queue.FreeTensor(in0);
    input1Queue.FreeTensor(in1);
    input2Queue.FreeTensor(in2);
    input3Queue.FreeTensor(in3);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayKernel<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::LocalTensor<T> out0 = output0Queue.template DeQue<T>();
    AscendC::DataCopyPad(output0GM[progress * ubLength_], out0, copyParams);
    output0Queue.FreeTensor(out0);

    AscendC::LocalTensor<T> out1 = output1Queue.template DeQue<T>();
    AscendC::DataCopyPad(output1GM[progress * ubLength_], out1, copyParams);
    output1Queue.FreeTensor(out1);

    AscendC::LocalTensor<T> out2 = output2Queue.template DeQue<T>();
    AscendC::DataCopyPad(output2GM[progress * ubLength_], out2, copyParams);
    output2Queue.FreeTensor(out2);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayKernel<T, BUFFER_MODE>::Process()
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

// ============================================================================
// AdamApplyOneWithDecayCastKernel: half / bfloat16 Cast compute path
// Cast TIn->float -> compute -> Cast float->TIn
// ============================================================================
template <typename TIn, int BUFFER_MODE>
class AdamApplyOneWithDecayCastKernel {
    static_assert(std::is_same_v<TIn, half> || std::is_same_v<TIn, bfloat16_t>,
                  "CastKernel only supports half and bfloat16_t");
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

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
    // Input queues store TIn (half/bf16)
    TQue<QuePosition::VECIN, BUFFER_NUM> input0Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> input1Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> input2Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> input3Queue;
    // Output queues store TIn (half/bf16)
    TQue<QuePosition::VECOUT, BUFFER_NUM> output0Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> output1Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> output2Queue;
    // Temp buffers store float for computation
    TBuf<QuePosition::VECCALC> castIn0Buf;
    TBuf<QuePosition::VECCALC> castIn1Buf;
    TBuf<QuePosition::VECCALC> castIn2Buf;
    TBuf<QuePosition::VECCALC> castIn3Buf;
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;
    TBuf<QuePosition::VECCALC> tmpBuf3;
    TBuf<QuePosition::VECCALC> calcOut0Buf;
    TBuf<QuePosition::VECCALC> calcOut1Buf;
    TBuf<QuePosition::VECCALC> calcOut2Buf;
    TBuf<QuePosition::VECCALC> scalarInBuf;
    TBuf<QuePosition::VECCALC> scalarFloatBuf;

    GlobalTensor<TIn> input0GM, input1GM, input2GM, input3GM;
    GlobalTensor<TIn> input4GM, mul0XGM, mul1XGM, mul2XGM, mul3XGM, mul4XGM, add2YGM;
    GlobalTensor<TIn> output0GM, output1GM, output2GM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float scalar_input4_ = 0;
    float scalar_mul0_x_ = 0;
    float scalar_mul1_x_ = 0;
    float scalar_mul2_x_ = 0;
    float scalar_mul3_x_ = 0;
    float scalar_mul4_x_ = 0;
    float scalar_add2_y_ = 0;
};

template <typename TIn, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn, BUFFER_MODE>::Init(
    GM_ADDR input0, GM_ADDR input1, GM_ADDR input2, GM_ADDR input3,
    GM_ADDR input4, GM_ADDR mul0_x, GM_ADDR mul1_x, GM_ADDR mul2_x,
    GM_ADDR mul3_x, GM_ADDR mul4_x, GM_ADDR add2_y,
    GM_ADDR output0, GM_ADDR output1, GM_ADDR output2,
    const AdamApplyOneWithDecayTilingData* tilingData)
{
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

    // Scalar inputs
    input4GM.SetGlobalBuffer((__gm__ TIn*)input4, 1);
    mul0XGM.SetGlobalBuffer((__gm__ TIn*)mul0_x, 1);
    mul1XGM.SetGlobalBuffer((__gm__ TIn*)mul1_x, 1);
    mul2XGM.SetGlobalBuffer((__gm__ TIn*)mul2_x, 1);
    mul3XGM.SetGlobalBuffer((__gm__ TIn*)mul3_x, 1);
    mul4XGM.SetGlobalBuffer((__gm__ TIn*)mul4_x, 1);
    add2YGM.SetGlobalBuffer((__gm__ TIn*)add2_y, 1);

    // Read scalar values using DataCopy + Cast to float
    pipe.InitBuffer(scalarInBuf, sizeof(TIn));
    pipe.InitBuffer(scalarFloatBuf, sizeof(float));

    AscendC::DataCopyParams scalarCopyParams = {1, static_cast<uint16_t>(sizeof(TIn)), 0, 0};
    LocalTensor<TIn> tinLocal = scalarInBuf.Get<TIn>();
    LocalTensor<float> fLocal = scalarFloatBuf.Get<float>();

    AscendC::DataCopyPad(tinLocal, input4GM, scalarCopyParams, {false, 0, 0, 0});
    AscendC::Cast(fLocal, tinLocal, RoundMode::CAST_NONE, 1);
    AscendC::PipeBarrier<PIPE_V>();
    scalar_input4_ = fLocal.GetValue(0);

    AscendC::DataCopyPad(tinLocal, mul0XGM, scalarCopyParams, {false, 0, 0, 0});
    AscendC::Cast(fLocal, tinLocal, RoundMode::CAST_NONE, 1);
    AscendC::PipeBarrier<PIPE_V>();
    scalar_mul0_x_ = fLocal.GetValue(0);

    AscendC::DataCopyPad(tinLocal, mul1XGM, scalarCopyParams, {false, 0, 0, 0});
    AscendC::Cast(fLocal, tinLocal, RoundMode::CAST_NONE, 1);
    AscendC::PipeBarrier<PIPE_V>();
    scalar_mul1_x_ = fLocal.GetValue(0);

    AscendC::DataCopyPad(tinLocal, mul2XGM, scalarCopyParams, {false, 0, 0, 0});
    AscendC::Cast(fLocal, tinLocal, RoundMode::CAST_NONE, 1);
    AscendC::PipeBarrier<PIPE_V>();
    scalar_mul2_x_ = fLocal.GetValue(0);

    AscendC::DataCopyPad(tinLocal, mul3XGM, scalarCopyParams, {false, 0, 0, 0});
    AscendC::Cast(fLocal, tinLocal, RoundMode::CAST_NONE, 1);
    AscendC::PipeBarrier<PIPE_V>();
    scalar_mul3_x_ = fLocal.GetValue(0);

    AscendC::DataCopyPad(tinLocal, mul4XGM, scalarCopyParams, {false, 0, 0, 0});
    AscendC::Cast(fLocal, tinLocal, RoundMode::CAST_NONE, 1);
    AscendC::PipeBarrier<PIPE_V>();
    scalar_mul4_x_ = fLocal.GetValue(0);

    AscendC::DataCopyPad(tinLocal, add2YGM, scalarCopyParams, {false, 0, 0, 0});
    AscendC::Cast(fLocal, tinLocal, RoundMode::CAST_NONE, 1);
    AscendC::PipeBarrier<PIPE_V>();
    scalar_add2_y_ = fLocal.GetValue(0);

    // TIn-sized queues
    pipe.InitBuffer(input0Queue, BUFFER_NUM, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(input1Queue, BUFFER_NUM, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(input2Queue, BUFFER_NUM, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(input3Queue, BUFFER_NUM, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(output0Queue, BUFFER_NUM, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(output1Queue, BUFFER_NUM, ubLength_ * sizeof(TIn));
    pipe.InitBuffer(output2Queue, BUFFER_NUM, ubLength_ * sizeof(TIn));
    // float-sized temp buffers
    pipe.InitBuffer(castIn0Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(castIn1Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(castIn2Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(castIn3Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf0, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf3, ubLength_ * sizeof(float));
    pipe.InitBuffer(calcOut0Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(calcOut1Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(calcOut2Buf, ubLength_ * sizeof(float));
}

template <typename TIn, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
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

template <typename TIn, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn, BUFFER_MODE>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<TIn> in0 = input0Queue.template DeQue<TIn>();
    AscendC::LocalTensor<TIn> in1 = input1Queue.template DeQue<TIn>();
    AscendC::LocalTensor<TIn> in2 = input2Queue.template DeQue<TIn>();
    AscendC::LocalTensor<TIn> in3 = input3Queue.template DeQue<TIn>();

    AscendC::LocalTensor<TIn> out0 = output0Queue.template AllocTensor<TIn>();
    AscendC::LocalTensor<TIn> out1 = output1Queue.template AllocTensor<TIn>();
    AscendC::LocalTensor<TIn> out2 = output2Queue.template AllocTensor<TIn>();

    // Float temp buffers
    AscendC::LocalTensor<float> fIn0 = castIn0Buf.Get<float>();
    AscendC::LocalTensor<float> fIn1 = castIn1Buf.Get<float>();
    AscendC::LocalTensor<float> fIn2 = castIn2Buf.Get<float>();
    AscendC::LocalTensor<float> fIn3 = castIn3Buf.Get<float>();
    AscendC::LocalTensor<float> tmp0 = tmpBuf0.Get<float>();
    AscendC::LocalTensor<float> tmp1 = tmpBuf1.Get<float>();
    AscendC::LocalTensor<float> tmp2 = tmpBuf2.Get<float>();
    AscendC::LocalTensor<float> tmp3 = tmpBuf3.Get<float>();
    AscendC::LocalTensor<float> fOut0 = calcOut0Buf.Get<float>();
    AscendC::LocalTensor<float> fOut1 = calcOut1Buf.Get<float>();
    AscendC::LocalTensor<float> fOut2 = calcOut2Buf.Get<float>();

    // Cast inputs to float
    AscendC::Cast(fIn0, in0, RoundMode::CAST_NONE, currentNum);
    AscendC::Cast(fIn1, in1, RoundMode::CAST_NONE, currentNum);
    AscendC::Cast(fIn2, in2, RoundMode::CAST_NONE, currentNum);
    AscendC::Cast(fIn3, in3, RoundMode::CAST_NONE, currentNum);

    // output0 = input0^2 * mul3_x + input1 * mul2_x
    AscendC::Mul(tmp0, fIn0, fIn0, currentNum);
    AscendC::Muls(tmp0, tmp0, scalar_mul3_x_, currentNum);
    AscendC::Muls(tmp1, fIn1, scalar_mul2_x_, currentNum);
    AscendC::Add(fOut0, tmp0, tmp1, currentNum);

    // output1 = input2 * mul0_x + input0 * mul1_x
    AscendC::Muls(tmp0, fIn2, scalar_mul0_x_, currentNum);
    AscendC::Muls(tmp1, fIn0, scalar_mul1_x_, currentNum);
    AscendC::Add(fOut1, tmp0, tmp1, currentNum);

    // output2 = input3 - ((output1 / sqrt(output0) + add2_y) + input3 * mul4_x) * input4
    AscendC::Sqrt(tmp0, fOut0, currentNum);
    AscendC::Adds(tmp0, tmp0, scalar_add2_y_, currentNum);
    AscendC::Div(tmp1, fOut1, tmp0, currentNum);
    AscendC::Muls(tmp2, fIn3, scalar_mul4_x_, currentNum);
    AscendC::Add(tmp1, tmp1, tmp2, currentNum);
    AscendC::Muls(tmp1, tmp1, scalar_input4_, currentNum);
    AscendC::Sub(fOut2, fIn3, tmp1, currentNum);

    // Cast back to TIn
    AscendC::Cast(out0, fOut0, RoundMode::CAST_ROUND, currentNum);
    AscendC::Cast(out1, fOut1, RoundMode::CAST_ROUND, currentNum);
    AscendC::Cast(out2, fOut2, RoundMode::CAST_ROUND, currentNum);

    output0Queue.template EnQue<TIn>(out0);
    output1Queue.template EnQue<TIn>(out1);
    output2Queue.template EnQue<TIn>(out2);
    input0Queue.FreeTensor(in0);
    input1Queue.FreeTensor(in1);
    input2Queue.FreeTensor(in2);
    input3Queue.FreeTensor(in3);
}

template <typename TIn, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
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

template <typename TIn, int BUFFER_MODE>
__aicore__ inline void AdamApplyOneWithDecayCastKernel<TIn, BUFFER_MODE>::Process()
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

#endif // ADAM_APPLY_ONE_WITH_DECAY_H
