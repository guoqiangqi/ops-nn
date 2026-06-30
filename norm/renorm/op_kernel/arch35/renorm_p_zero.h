/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _RENORM_P_ZERO_H_
#define _RENORM_P_ZERO_H_

#include "kernel_operator.h"
#include "common/renorm_common.h"

namespace NsRenorm {

using namespace AscendC;

// Compare API 要求 256 字节对齐
constexpr int64_t COMPARE_ALIGN_FP32 = 64;  // 256 / sizeof(float) = 64

// 计算 p = 0 场景的范数（非零元素计数，0-范数）
// 遍历子张量的所有连续段，统计非零元素个数
template <typename D_T_X>
__aicore__ inline float ComputeNormPZero(
    LocalTensor<float>& workBuf,
    LocalTensor<D_T_X>& dataBuf,
    LocalTensor<uint8_t>& maskBuf,
    LocalTensor<float>& zerosBuf,
    LocalTensor<float>& onesBuf,
    LocalTensor<uint8_t>& reduceBuf,
    GlobalTensor<D_T_X>& inputGM,
    int64_t sliceIdx,
    int64_t blockSize, int64_t numBlocks, int64_t sliceCount,
    int64_t tileLength)
{
    float count = 0.0f;
    LocalTensor<float> reduceLocal = reduceBuf.ReinterpretCast<float>();

    for (int64_t b = 0; b < numBlocks; ++b) {
        int64_t gmOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
        int64_t remaining = blockSize;
        int64_t chunkStart = 0;

        while (remaining > 0) {
            int64_t chunkLen = (remaining > tileLength) ? tileLength : remaining;

            // 加载数据并 Cast 到 FP32
            int64_t alignedLen8 = LoadChunkAndCastToFP32(workBuf, dataBuf, inputGM,
                gmOffset + chunkStart, chunkLen);

            // Padding 到 256 字节对齐（Compare API 要求）
            int64_t alignedLen64 = (alignedLen8 + COMPARE_ALIGN_FP32 - 1) /
                COMPARE_ALIGN_FP32 * COMPARE_ALIGN_FP32;
            if (alignedLen64 > alignedLen8) {
                Duplicate(workBuf[alignedLen8], 0.0f,
                    static_cast<int32_t>(alignedLen64 - alignedLen8));
                PipeBarrier<PIPE_V>();
            }

            // 准备 zerosBuf 和 onesBuf
            Duplicate(zerosBuf, 0.0f, static_cast<int32_t>(alignedLen64));
            Duplicate(onesBuf, 1.0f, static_cast<int32_t>(alignedLen64));
            PipeBarrier<PIPE_V>();

            // Compare(workBuf != zerosBuf) → mask (uint8_t: 1=非零, 0=零)
            Compare(maskBuf, workBuf, zerosBuf, CMPMODE::NE,
                static_cast<int32_t>(alignedLen64));
            PipeBarrier<PIPE_V>();

            // Select: mask ? ones(1.0f) : zeros(0.0f)
            Select(workBuf, maskBuf, onesBuf, zerosBuf,
                SELMODE::VSEL_TENSOR_TENSOR_MODE,
                static_cast<int32_t>(alignedLen64));
            PipeBarrier<PIPE_V>();

            // ReduceSum → 非零计数
            ReduceSum<float>(reduceLocal, workBuf, workBuf,
                static_cast<uint32_t>(alignedLen64));
            {
                TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::V_S);
                SetFlag<HardEvent::V_S>(eventID);
                WaitFlag<HardEvent::V_S>(eventID);
            }
            count += reduceLocal.GetValue(0);

            remaining -= chunkLen;
            chunkStart += chunkLen;
        }
    }

    return count;
}

} // namespace NsRenorm

#endif // _RENORM_P_ZERO_H_
