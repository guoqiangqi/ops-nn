/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file threshold.h
 * \brief Threshold 算子 Kernel 类定义（arch35 架构，Ascend950）
 *
 * 计算公式: Threshold(x) = x if x > threshold else value
 *           NaN 透传：NaN > t 恒为 false，但实现选择 LE + reversed-Select 让 NaN 落入 "保留 x" 分支，
 *           输出 NaN 与 PyTorch F.threshold 的内部 `x <= t ? value : x` 行为一致。
 *
 * Fast path: threshold == value 时退化为 max(x, threshold)，单 Maxs 指令完成。
 *
 * 模板参数：
 *   - T: 计算数据类型 (half/float/bfloat16_t)
 *   - BUFFER_MODE: 0=单缓冲, 1=双缓冲
 *   - IS_BF16: 是否为 bf16 输入（需 Cast bf16<->float）
 */
#ifndef __THRESHOLD_H__
#define __THRESHOLD_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "threshold_tiling_data.h"
#include "threshold_tiling_key.h"

namespace NsThreshold {

using namespace AscendC;

template <typename T, int BUFFER_MODE, int IS_BF16>
class Threshold {
    using IO_T = typename std::conditional<IS_BF16 == 1, bfloat16_t, T>::type;
    using COMPUTE_T = typename std::conditional<IS_BF16 == 1, float, T>::type;
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline Threshold() {};

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR out,
        const ThresholdTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ComputeFastPath(AscendC::LocalTensor<IO_T>& inputLocal,
                                            AscendC::LocalTensor<IO_T>& outputLocal,
                                            int64_t currentNum, int64_t alignedNum);
    __aicore__ inline void ComputeSlowPath(AscendC::LocalTensor<IO_T>& inputLocal,
                                            AscendC::LocalTensor<IO_T>& outputLocal,
                                            AscendC::LocalTensor<COMPUTE_T>& valLocal,
                                            AscendC::LocalTensor<uint8_t>& maskLocal,
                                            int64_t currentNum, int64_t alignedNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> valBuf;     // value 常量预填的 tensor (COMPUTE_T)
    TBuf<QuePosition::VECCALC> tmpBuf;     // bf16 路径：cast 后的 fp32 输入；非 bf16 路径未用 (COMPUTE_T)
    TBuf<QuePosition::VECCALC> tmp2Buf;    // bf16 路径：fp32 输出中间结果 (COMPUTE_T)
    TBuf<QuePosition::VECCALC> cmpMaskBuf; // Compare 输出 bit mask

    GlobalTensor<IO_T> selfGM;
    GlobalTensor<IO_T> outGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float threshold_ = 0.0f;
    float value_ = 0.0f;
};

template <typename T, int BUFFER_MODE, int IS_BF16>
__aicore__ inline void Threshold<T, BUFFER_MODE, IS_BF16>::Init(
    GM_ADDR self, GM_ADDR out, const ThresholdTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    threshold_ = tilingData->threshold;
    value_ = tilingData->value;

    selfGM.SetGlobalBuffer((__gm__ IO_T*)self + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    outGM.SetGlobalBuffer((__gm__ IO_T*)out + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    // 输入输出 Queue：buffer 按 IO_T 大小
    pipe.InitBuffer(inputQueue, BUFFER_NUM, ubLength_ * sizeof(IO_T));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, ubLength_ * sizeof(IO_T));

    // 计算辅助 buffer 一律按 COMPUTE_T 分配
    pipe.InitBuffer(valBuf, ubLength_ * sizeof(COMPUTE_T));
    if constexpr (IS_BF16 == 1) {
        pipe.InitBuffer(tmpBuf, ubLength_ * sizeof(COMPUTE_T));
        pipe.InitBuffer(tmp2Buf, ubLength_ * sizeof(COMPUTE_T));
    }
    int64_t maskBytes = ((ubLength_ / 8) + 31) / 32 * 32;
    pipe.InitBuffer(cmpMaskBuf, maskBytes);

    // 一次性预填 value 常量到 tensor（VSEL_TENSOR_TENSOR_MODE 需要张量化 value）
    LocalTensor<COMPUTE_T> valLocal = valBuf.Get<COMPUTE_T>();
    AscendC::Duplicate(valLocal, static_cast<COMPUTE_T>(value_), ubLength_);
}

template <typename T, int BUFFER_MODE, int IS_BF16>
__aicore__ inline void Threshold<T, BUFFER_MODE, IS_BF16>::CopyIn(
    int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<IO_T> inputLocal = inputQueue.template AllocTensor<IO_T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(IO_T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(inputLocal, selfGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    inputQueue.EnQue(inputLocal);
}

template <typename T, int BUFFER_MODE, int IS_BF16>
__aicore__ inline void Threshold<T, BUFFER_MODE, IS_BF16>::ComputeFastPath(
    AscendC::LocalTensor<IO_T>& inputLocal, AscendC::LocalTensor<IO_T>& outputLocal,
    int64_t currentNum, int64_t alignedNum)
{
    // Fast path: threshold == value 等价 max(x, threshold)
    // bf16 不支持 native Maxs，需 cast 到 fp32 算；half/float 直接 Maxs。
    if constexpr (IS_BF16 == 1) {
        AscendC::LocalTensor<COMPUTE_T> tmpLocal = tmpBuf.Get<COMPUTE_T>();
        AscendC::LocalTensor<COMPUTE_T> tmp2Local = tmp2Buf.Get<COMPUTE_T>();
        AscendC::Cast(tmpLocal, inputLocal, AscendC::RoundMode::CAST_NONE, currentNum);
        AscendC::Maxs(tmp2Local, tmpLocal, threshold_, alignedNum);
        AscendC::Cast(outputLocal, tmp2Local, AscendC::RoundMode::CAST_RINT, currentNum);
    } else if constexpr (std::is_same_v<COMPUTE_T, half>) {
        half thrH = static_cast<half>(threshold_);
        AscendC::Maxs(outputLocal, inputLocal, thrH, alignedNum);
    } else {
        AscendC::Maxs(outputLocal, inputLocal, static_cast<COMPUTE_T>(threshold_), alignedNum);
    }
}

template <typename T, int BUFFER_MODE, int IS_BF16>
__aicore__ inline void Threshold<T, BUFFER_MODE, IS_BF16>::ComputeSlowPath(
    AscendC::LocalTensor<IO_T>& inputLocal, AscendC::LocalTensor<IO_T>& outputLocal,
    AscendC::LocalTensor<COMPUTE_T>& valLocal, AscendC::LocalTensor<uint8_t>& maskLocal,
    int64_t currentNum, int64_t alignedNum)
{
    // Slow path: 用 LE + reversed Select 让 NaN 透传
    //   mask = (x <= threshold) → NaN 比较 false → Select 走 "x" 分支输出原 NaN
    //   匹配 PyTorch F.threshold 的内部 `x <= t ? value : x` 实现
    if constexpr (IS_BF16 == 1) {
        // bf16: 必须 cast 到 float 再 Compare/Select
        AscendC::LocalTensor<COMPUTE_T> tmpLocal = tmpBuf.Get<COMPUTE_T>();
        AscendC::LocalTensor<COMPUTE_T> tmp2Local = tmp2Buf.Get<COMPUTE_T>();
        AscendC::Cast(tmpLocal, inputLocal, AscendC::RoundMode::CAST_NONE, currentNum);
        AscendC::CompareScalar(maskLocal, tmpLocal, static_cast<COMPUTE_T>(threshold_),
                               AscendC::CMPMODE::LE, alignedNum);
        AscendC::Select(tmp2Local, maskLocal, valLocal, tmpLocal,
                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedNum);
        AscendC::Cast(outputLocal, tmp2Local, AscendC::RoundMode::CAST_RINT, currentNum);
    } else {
        // fp16/fp32: 同 dtype 直接 Compare/Select，不需要 cast
        AscendC::CompareScalar(maskLocal, inputLocal, static_cast<COMPUTE_T>(threshold_),
                               AscendC::CMPMODE::LE, alignedNum);
        AscendC::Select(outputLocal, maskLocal, valLocal, inputLocal,
                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedNum);
    }
}

template <typename T, int BUFFER_MODE, int IS_BF16>
__aicore__ inline void Threshold<T, BUFFER_MODE, IS_BF16>::Compute(
    int64_t currentNum)
{
    AscendC::LocalTensor<IO_T> inputLocal = inputQueue.template DeQue<IO_T>();
    AscendC::LocalTensor<IO_T> outputLocal = outputQueue.template AllocTensor<IO_T>();

    AscendC::LocalTensor<COMPUTE_T> valLocal = valBuf.Get<COMPUTE_T>();
    AscendC::LocalTensor<uint8_t> maskLocal = cmpMaskBuf.Get<uint8_t>();

    // Compare/Select 要求 count*sizeof(T) 是 256B (ONE_REPEAT_BYTE_SIZE) 的整数倍。
    // 不满足时 mask 布局未定义，结果会静默错误。
    // fp32: 64-elem 边界；fp16/bf16(IO 层) 计算路径都用 fp32 比较，所以仍按 64-elem 对齐。
    int64_t alignElems = 256 / static_cast<int64_t>(sizeof(COMPUTE_T));
    int64_t alignedNum = (currentNum + alignElems - 1) / alignElems * alignElems;
    if (alignedNum > ubLength_) {
        alignedNum = ubLength_;
    }

    if (threshold_ == value_) {
        ComputeFastPath(inputLocal, outputLocal, currentNum, alignedNum);
    } else {
        ComputeSlowPath(inputLocal, outputLocal, valLocal, maskLocal, currentNum, alignedNum);
    }

    outputQueue.template EnQue<IO_T>(outputLocal);
    inputQueue.FreeTensor(inputLocal);
}

template <typename T, int BUFFER_MODE, int IS_BF16>
__aicore__ inline void Threshold<T, BUFFER_MODE, IS_BF16>::CopyOut(
    int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<IO_T> outputLocal = outputQueue.template DeQue<IO_T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(IO_T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outGM[progress * ubLength_], outputLocal, copyParams);
    outputQueue.FreeTensor(outputLocal);
}

template <typename T, int BUFFER_MODE, int IS_BF16>
__aicore__ inline void Threshold<T, BUFFER_MODE, IS_BF16>::Process()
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

} // namespace NsThreshold
#endif // __THRESHOLD_H__
