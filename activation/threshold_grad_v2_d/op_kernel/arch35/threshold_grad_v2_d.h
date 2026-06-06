/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file threshold_grad_v2_d.h
 * \brief KernelThresholdGradV2D implementation (iteration 3: NaN handling + precise UB tiling)
 *
 * dtype routing (CompareScalar/Select only support half/float on A2/A3):
 *   float16  : direct CompareScalar(half) + Select(half)  + NaN mask
 *   float32  : direct CompareScalar(float) + Select(float) + NaN mask
 *   bfloat16 : Cast(bf16->f32) -> compare/select in f32 -> Cast(f32->bf16) + NaN mask
 *   int32    : Cast(i32->f32) -> compare/select in f32 -> Cast(f32->i32, TRUNC)
 *   int8     : Cast(i8->half->f32) -> compare/select in f32 -> Cast(f32->half->i8, TRUNC)
 *   uint8    : Cast(u8->half->f32) -> compare/select in f32 -> Cast(f32->half->u8, TRUNC)
 *
 * NaN-in-self handling (float types only):
 *   Hardware Compare unit does not follow IEEE 754 NaN semantics on Ascend:
 *   - NaN > threshold returns true (should be false)
 *   - NaN == NaN returns true (should be false)
 *   To fix this, use the AscendC advanced API IsNan (adv_api/math/is_nan.h)
 *   which correctly detects NaN at the register level:
 *   1. IsNan(isnanResult, self, count) -> typed result (1.0=NaN, 0.0=not NaN)
 *   2. CompareScalar(nanBitmask, isnanResult, 0.5, LT, count) -> bit=1 where NOT NaN
 *   3. AND(thresholdMask, nanBitmask) -> finalMask
 *   This ensures NaN positions are masked out and output 0.
 *   Integer types cannot have NaN, so they skip this step.
 */
#ifndef THRESHOLD_GRAD_V2_D_H
#define THRESHOLD_GRAD_V2_D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/math/is_nan.h"
#include "threshold_grad_v2_d_tiling_data.h"
#include "threshold_grad_v2_d_tiling_key.h"

namespace NsThresholdGradV2D {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_INPUT_GRADIENT>
class KernelThresholdGradV2D {
public:
    __aicore__ inline KernelThresholdGradV2D(){};

    __aicore__ inline void Init(GM_ADDR input_gradient, GM_ADDR input_feature, GM_ADDR output_backprops,
        uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum,
        uint64_t bigTailDataNum, uint64_t tailBlockNum, uint64_t featureBroadcast, uint64_t gradBroadcast,
        float threshold, const uint64_t* outDim, const uint64_t* selfStride);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueG, inQueueF;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueout;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpQueueMask;
    // nanMaskBuf: NaN detection bitmask (uint8_t) for float types - bit=1 means NOT NaN
    AscendC::TBuf<AscendC::TPosition::VECCALC> nanMaskBuf;
    // isnanResultBuf: IsNan API output (typed: half for half, float for float/bf16) - 1.0=NaN, 0.0=not
    AscendC::TBuf<AscendC::TPosition::VECCALC> isnanResultBuf;
    // tmpBufFloat: intermediate float buffer for Cast paths (bfloat16/int32/int8/uint8)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufFloat;
    // tmpBufHalf: intermediate half buffer for two-level Cast paths (int8/uint8)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufHalf;

    AscendC::GlobalTensor<TYPE_INPUT_GRADIENT> input_gradientGm, input_featureGm, output_backpropsGm;
    uint64_t coreDataNum = 0;
    uint64_t tileNum = 0;
    uint64_t tileDataNum = 0;
    uint64_t tailDataNum = 0;
    uint64_t processDataNum = 0;
    uint64_t featureBroadcast = 0;  // 1: 单元素广播; 2: 多轴 stride gather
    uint64_t gradBroadcast = 0;     // 1: grad 单元素广播到输出
    float thresholdValue = 0.0f;
    uint64_t coreOffset = 0;        // 本核首元素的全局线性下标 (用于多轴广播坐标分解)
    uint64_t outDimArr[8] = {1,1,1,1,1,1,1,1};
    uint64_t selfStrideArr[8] = {0,0,0,0,0,0,0,0};
};

template <typename TYPE_INPUT_GRADIENT>
__aicore__ inline void KernelThresholdGradV2D<TYPE_INPUT_GRADIENT>::Init(
    GM_ADDR input_gradient, GM_ADDR input_feature, GM_ADDR output_backprops,
    uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum,
    uint64_t bigTailDataNum, uint64_t tailBlockNum, uint64_t featureBroadcast, uint64_t gradBroadcast,
    float threshold, const uint64_t* outDim, const uint64_t* selfStride)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = bigCoreDataNum * coreId;
    this->tileDataNum = tileDataNum;
    this->featureBroadcast = featureBroadcast;
    this->gradBroadcast = gradBroadcast;
    this->thresholdValue = threshold;
    for (int i = 0; i < 8; i++) { this->outDimArr[i] = outDim[i]; this->selfStrideArr[i] = selfStride[i]; }
    if (coreId < tailBlockNum) {
        this->coreDataNum = bigCoreDataNum;
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
    } else {
        this->coreDataNum = smallCoreDataNum;
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
    }
    this->coreOffset = globalBufferIndex;
    if (this->gradBroadcast == 1) {
        input_gradientGm.SetGlobalBuffer((__gm__ TYPE_INPUT_GRADIENT *)input_gradient, 1);
    } else {
        input_gradientGm.SetGlobalBuffer((__gm__ TYPE_INPUT_GRADIENT *)input_gradient + globalBufferIndex, this->coreDataNum);
    }
    // 单元素广播全局只 1 元素; 多轴广播按 stride gather, 绑定整个 self; 否则同 offset
    if (this->featureBroadcast == 1) {
        input_featureGm.SetGlobalBuffer((__gm__ TYPE_INPUT_GRADIENT *)input_feature, 1);
    } else if (this->featureBroadcast == 2) {
        input_featureGm.SetGlobalBuffer((__gm__ TYPE_INPUT_GRADIENT *)input_feature);
    } else {
        input_featureGm.SetGlobalBuffer((__gm__ TYPE_INPUT_GRADIENT *)input_feature + globalBufferIndex, this->coreDataNum);
    }
    output_backpropsGm.SetGlobalBuffer((__gm__ TYPE_INPUT_GRADIENT *)output_backprops + globalBufferIndex, this->coreDataNum);

    pipe.InitBuffer(inQueueG, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_INPUT_GRADIENT));
    pipe.InitBuffer(inQueueF, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_INPUT_GRADIENT));
    pipe.InitBuffer(outQueueout, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_INPUT_GRADIENT));
    pipe.InitBuffer(tmpQueueMask, this->tileDataNum * sizeof(uint8_t));

    // Allocate NaN detection buffers for floating-point types
    // (integer types cannot have NaN, so they skip this)
    if constexpr (std::is_same_v<TYPE_INPUT_GRADIENT, half> ||
                  std::is_same_v<TYPE_INPUT_GRADIENT, float> ||
                  std::is_same_v<TYPE_INPUT_GRADIENT, bfloat16_t>) {
        // nanMaskBuf: uint8_t bitmask (bit=1 where NOT NaN)
        pipe.InitBuffer(nanMaskBuf, this->tileDataNum * sizeof(uint8_t));
        // isnanResultBuf: IsNan API output - typed result (1.0=NaN, 0.0=not)
        if constexpr (std::is_same_v<TYPE_INPUT_GRADIENT, half>) {
            pipe.InitBuffer(isnanResultBuf, this->tileDataNum * sizeof(half));
        } else {
            // float and bfloat16 (bf16 is Cast'd to float before IsNan)
            pipe.InitBuffer(isnanResultBuf, this->tileDataNum * sizeof(float));
        }
    }

    // Allocate intermediate Cast buffers based on dtype
    // bfloat16/int32/int8/uint8 all need a float intermediate buffer
    if constexpr (std::is_same_v<TYPE_INPUT_GRADIENT, bfloat16_t> ||
                  std::is_same_v<TYPE_INPUT_GRADIENT, int32_t> ||
                  std::is_same_v<TYPE_INPUT_GRADIENT, int8_t> ||
                  std::is_same_v<TYPE_INPUT_GRADIENT, uint8_t>) {
        pipe.InitBuffer(tmpBufFloat, this->tileDataNum * sizeof(float));
    }
    // int8/uint8 additionally need a half intermediate buffer for two-level Cast
    if constexpr (std::is_same_v<TYPE_INPUT_GRADIENT, int8_t> ||
                  std::is_same_v<TYPE_INPUT_GRADIENT, uint8_t>) {
        pipe.InitBuffer(tmpBufHalf, this->tileDataNum * sizeof(half));
    }
}

template <typename TYPE_INPUT_GRADIENT>
__aicore__ inline void KernelThresholdGradV2D<TYPE_INPUT_GRADIENT>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<TYPE_INPUT_GRADIENT> gLocal = inQueueG.AllocTensor<TYPE_INPUT_GRADIENT>();
    AscendC::LocalTensor<TYPE_INPUT_GRADIENT> fLocal = inQueueF.AllocTensor<TYPE_INPUT_GRADIENT>();
    // grad/output 始终按 N 切分；feature 单元素广播时只读 [0] 并填充整个 tile，避免越界
    if (this->gradBroadcast == 1) {
        AscendC::DataCopyExtParams gcp{1, static_cast<uint32_t>(sizeof(TYPE_INPUT_GRADIENT)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<TYPE_INPUT_GRADIENT> gpad{false, 0, 0, 0};
        AscendC::DataCopyPad(gLocal, input_gradientGm[0], gcp, gpad);
    } else {
        AscendC::DataCopy(gLocal, input_gradientGm[progress * this->tileDataNum], this->processDataNum);
    }
    if (this->featureBroadcast == 1) {
        // 仅读取 feature[0] 单元素，不越界；DataCopyPad 处理非 32B 对齐
        AscendC::DataCopyExtParams cpParams{1, static_cast<uint32_t>(sizeof(TYPE_INPUT_GRADIENT)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<TYPE_INPUT_GRADIENT> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(fLocal, input_featureGm[0], cpParams, padParams);
    } else if (this->featureBroadcast == 2) {
        // 多轴广播：逐元素将全局线性下标分解为坐标, 用 self stride 计算源 offset, gather 到 fLocal
        uint64_t base = this->coreOffset + static_cast<uint64_t>(progress) * this->tileDataNum;
        for (uint64_t j = 0; j < this->processDataNum; j++) {
            uint64_t lin = base + j;
            uint64_t soff = 0;
            for (int d = 7; d >= 0; d--) {
                uint64_t coord = lin % this->outDimArr[d];
                lin /= this->outDimArr[d];
                soff += coord * this->selfStrideArr[d];
            }
            fLocal.SetValue(j, input_featureGm.GetValue(soff));
        }
    } else {
        AscendC::DataCopy(fLocal, input_featureGm[progress * this->tileDataNum], this->processDataNum);
    }
    inQueueG.EnQue(gLocal);
    inQueueF.EnQue(fLocal);
}

template <typename TYPE_INPUT_GRADIENT>
__aicore__ inline void KernelThresholdGradV2D<TYPE_INPUT_GRADIENT>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<TYPE_INPUT_GRADIENT> outLocal = outQueueout.DeQue<TYPE_INPUT_GRADIENT>();
    AscendC::DataCopy(output_backpropsGm[progress * this->tileDataNum], outLocal, this->processDataNum);
    outQueueout.FreeTensor(outLocal);
}

template <typename TYPE_INPUT_GRADIENT>
__aicore__ inline void KernelThresholdGradV2D<TYPE_INPUT_GRADIENT>::Compute(int32_t progress)
{
    AscendC::LocalTensor<TYPE_INPUT_GRADIENT> gLocal = inQueueG.DeQue<TYPE_INPUT_GRADIENT>();
    AscendC::LocalTensor<TYPE_INPUT_GRADIENT> fLocal = inQueueF.DeQue<TYPE_INPUT_GRADIENT>();
    AscendC::LocalTensor<TYPE_INPUT_GRADIENT> outLocal = outQueueout.AllocTensor<TYPE_INPUT_GRADIENT>();
    AscendC::LocalTensor<uint8_t> maskLocal = tmpQueueMask.Get<uint8_t>();

    // feature 广播：将 [0] 单元素填满整个 tile，后续比较/select 按逐元素执行
    if (this->featureBroadcast == 1) {
        AscendC::Duplicate(fLocal, fLocal.GetValue(0), this->processDataNum);
    }
    // grad 单元素广播：将 grad[0] 填满整个 tile
    if (this->gradBroadcast == 1) {
        AscendC::Duplicate(gLocal, gLocal.GetValue(0), this->processDataNum);
    }

    // torch.threshold_backward 语义: out = (self > threshold) ? grad : 0
    //   NaN 透传: self=NaN 时 NaN<=thr 为假 → 走 grad 分支 (与 PyTorch 一致), 故用 LE 取反, 不再屏蔽 NaN
    // ---- Branch 1: float16 (direct, LE-inverted so NaN passes grad through) ----
    // torch 透传 NaN: out = self<=thr ? 0 : grad。硬件 GT(NaN)=0 会把 NaN 误置0，故用 LE 后取反，
    // 使 NaN(LE=0→NOT=1) 落入 grad 分支。nanMask 复用为反掩码缓冲。
    if constexpr (std::is_same_v<TYPE_INPUT_GRADIENT, half>) {
        AscendC::LocalTensor<uint8_t> invMask = nanMaskBuf.Get<uint8_t>();
        AscendC::CompareScalar(maskLocal, fLocal, static_cast<half>(this->thresholdValue),
            AscendC::CMPMODE::LE, this->processDataNum);
        AscendC::Not(invMask, maskLocal, this->processDataNum / 8);
        AscendC::Select(outLocal, invMask, gLocal, static_cast<half>(0.0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    }
    // ---- Branch 2: float32 ----
    else if constexpr (std::is_same_v<TYPE_INPUT_GRADIENT, float>) {
        AscendC::LocalTensor<uint8_t> invMask = nanMaskBuf.Get<uint8_t>();
        AscendC::CompareScalar(maskLocal, fLocal, this->thresholdValue,
            AscendC::CMPMODE::LE, this->processDataNum);
        AscendC::Not(invMask, maskLocal, this->processDataNum / 8);
        AscendC::Select(outLocal, invMask, gLocal, 0.0f,
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    }
    // ---- Branch 3: bfloat16 ----
    else if constexpr (std::is_same_v<TYPE_INPUT_GRADIENT, bfloat16_t>) {
        AscendC::LocalTensor<float> tmpFloat = tmpBufFloat.Get<float>();
        AscendC::LocalTensor<uint8_t> invMask = nanMaskBuf.Get<uint8_t>();
        AscendC::Cast(tmpFloat, fLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::CompareScalar(maskLocal, tmpFloat, this->thresholdValue,
            AscendC::CMPMODE::LE, this->processDataNum);
        AscendC::Not(invMask, maskLocal, this->processDataNum / 8);
        AscendC::Cast(tmpFloat, gLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Select(tmpFloat, invMask, tmpFloat, 0.0f,
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
        AscendC::Cast(outLocal, tmpFloat, AscendC::RoundMode::CAST_RINT, this->processDataNum);
    }
    // ---- Branch 4: int32 (compare in float, but select grad as int32 directly) ----
    // Casting grad int32->float->int32 corrupts values near INT32_MAX/MIN (24-bit mantissa),
    // so we keep grad in int32 and select int32 directly. Only feature is cast for comparison.
    else if constexpr (std::is_same_v<TYPE_INPUT_GRADIENT, int32_t>) {
        AscendC::LocalTensor<float> tmpFloat = tmpBufFloat.Get<float>();

        // Cast input_feature int32 -> float for comparison
        AscendC::Cast(tmpFloat, fLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::CompareScalar(maskLocal, tmpFloat, this->thresholdValue,
            AscendC::CMPMODE::GT, this->processDataNum);

        // Select grad (int32) directly, zero scalar as int32 -> exact passthrough
        AscendC::Select(outLocal, maskLocal, gLocal, static_cast<int32_t>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    }
    // ---- Branch 5 & 6: int8 / uint8 (two-level Cast, no NaN possible) ----
    else if constexpr (std::is_same_v<TYPE_INPUT_GRADIENT, int8_t> ||
                       std::is_same_v<TYPE_INPUT_GRADIENT, uint8_t>) {
        AscendC::LocalTensor<float> tmpFloat = tmpBufFloat.Get<float>();
        AscendC::LocalTensor<half> tmpHalf = tmpBufHalf.Get<half>();

        // Cast input_feature: T -> half -> float for comparison
        AscendC::Cast(tmpHalf, fLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(tmpFloat, tmpHalf, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::CompareScalar(maskLocal, tmpFloat, this->thresholdValue,
            AscendC::CMPMODE::GT, this->processDataNum);

        // Cast grad: T -> half -> float, select, then cast back float -> half -> T
        AscendC::Cast(tmpHalf, gLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(tmpFloat, tmpHalf, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Select(tmpFloat, maskLocal, tmpFloat, 0.0f,
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
        AscendC::Cast(tmpHalf, tmpFloat, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(outLocal, tmpHalf, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);
    }

    outQueueout.EnQue<TYPE_INPUT_GRADIENT>(outLocal);
    inQueueG.FreeTensor(gLocal);
    inQueueF.FreeTensor(fLocal);
}

template <typename TYPE_INPUT_GRADIENT>
__aicore__ inline void KernelThresholdGradV2D<TYPE_INPUT_GRADIENT>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount - 1; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}

} // namespace NsThresholdGradV2D
#endif // THRESHOLD_GRAD_V2_D_H
