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
 * 计算公式: Threshold(x) = 1 if x > threshold else 0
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

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
        const ThresholdTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> tmpBuf;     // bf16 路径：cast 后的 fp32 输入
    TBuf<QuePosition::VECCALC> tmp2Buf;    // bf16 路径：fp32 输出中间结果
    TBuf<QuePosition::VECCALC> cmpMaskBuf; // Compare 输出 bit mask

    GlobalTensor<IO_T> xGM;
    GlobalTensor<IO_T> yGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float threshold_ = 0.0f;
};

template <typename T, int BUFFER_MODE, int IS_BF16>
__aicore__ inline void Threshold<T, BUFFER_MODE, IS_BF16>::Init(
    GM_ADDR x, GM_ADDR y, const ThresholdTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    threshold_ = tilingData->threshold;

    xGM.SetGlobalBuffer((__gm__ IO_T*)x + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    yGM.SetGlobalBuffer((__gm__ IO_T*)y + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    // 输入输出 Queue：buffer 按 IO_T 大小
    pipe.InitBuffer(inputQueue, BUFFER_NUM, ubLength_ * sizeof(IO_T));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, ubLength_ * sizeof(IO_T));

    // bf16 比较和 Select 使用 fp32 中间结果。
    if constexpr (IS_BF16 == 1) {
        pipe.InitBuffer(tmpBuf, ubLength_ * sizeof(COMPUTE_T));
        pipe.InitBuffer(tmp2Buf, ubLength_ * sizeof(COMPUTE_T));
    }
    int64_t maskBytes = ((ubLength_ / 8) + 31) / 32 * 32;
    pipe.InitBuffer(cmpMaskBuf, maskBytes);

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
    AscendC::DataCopyPad(inputLocal, xGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    inputQueue.EnQue(inputLocal);
}

template <typename T, int BUFFER_MODE, int IS_BF16>
__aicore__ inline void Threshold<T, BUFFER_MODE, IS_BF16>::Compute(
    int64_t currentNum)
{
    AscendC::LocalTensor<IO_T> inputLocal = inputQueue.template DeQue<IO_T>();
    AscendC::LocalTensor<IO_T> outputLocal = outputQueue.template AllocTensor<IO_T>();

    AscendC::LocalTensor<uint8_t> maskLocal = cmpMaskBuf.Get<uint8_t>();

    // Compare/Select 要求 count*sizeof(COMPUTE_T) 是 256B (ONE_REPEAT_BYTE_SIZE) 的整数倍。
    // 不满足时 mask 布局未定义，结果会静默错误。
    // fp32/bf16 compute path: 64-elem boundary; fp16 compute path: 128-elem boundary.
    int64_t alignElems = 256 / static_cast<int64_t>(sizeof(COMPUTE_T));
    int64_t alignedNum = (currentNum + alignElems - 1) / alignElems * alignElems;
    if (alignedNum > ubLength_) {
        alignedNum = ubLength_;
    }

    if constexpr (IS_BF16 == 1) {
        AscendC::LocalTensor<COMPUTE_T> tmpLocal = tmpBuf.Get<COMPUTE_T>();
        AscendC::LocalTensor<COMPUTE_T> tmp2Local = tmp2Buf.Get<COMPUTE_T>();
        AscendC::Cast(tmpLocal, inputLocal, AscendC::RoundMode::CAST_NONE, currentNum);
        AscendC::CompareScalar(maskLocal, tmpLocal, static_cast<COMPUTE_T>(threshold_),
                               AscendC::CMPMODE::GT, alignedNum);
        AscendC::Duplicate(tmp2Local, static_cast<COMPUTE_T>(1), alignedNum);
        AscendC::Select(tmp2Local, maskLocal, tmp2Local, static_cast<COMPUTE_T>(0),
                        AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedNum);
        AscendC::Cast(outputLocal, tmp2Local, AscendC::RoundMode::CAST_RINT, currentNum);
    } else {
        AscendC::CompareScalar(maskLocal, inputLocal, static_cast<COMPUTE_T>(threshold_),
                               AscendC::CMPMODE::GT, alignedNum);
        AscendC::Duplicate(outputLocal, static_cast<IO_T>(1), alignedNum);
        AscendC::Select(outputLocal, maskLocal, outputLocal, static_cast<IO_T>(0),
                        AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedNum);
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
    AscendC::DataCopyPad(yGM[progress * ubLength_], outputLocal, copyParams);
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
