/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _RENORM_P_POSITIVE_H_
#define _RENORM_P_POSITIVE_H_

#include "kernel_operator.h"
#include "common/renorm_common.h"

namespace NsRenorm {

using namespace AscendC;

// 计算 p > 0 且 p != inf 场景的范数
// p=1/p=2 用直接路径，通用 p 用 log-sum-exp 避免中间值溢出
// blockSize*numBlocks==1 时 norm=|x|，跳过所有幂运算
template <typename D_T_X>
__aicore__ inline float ComputeNormPPositive(
    LocalTensor<float>& workBuf,
    LocalTensor<D_T_X>& dataBuf,
    LocalTensor<uint8_t>& reduceBuf,
    LocalTensor<float>& tmpBuf,
    GlobalTensor<D_T_X>& inputGM,
    int64_t sliceIdx,
    int64_t blockSize, int64_t numBlocks, int64_t sliceCount,
    int64_t tileLength,
    float p, float eps)
{
    LocalTensor<float> reduceLocal = reduceBuf.ReinterpretCast<float>();

    // 快速路径：每个切片只有1个元素，norm = |x|
    if (blockSize == 1 && numBlocks == 1) {
        int64_t gmOffset = sliceIdx;
        LoadChunkAndCastToFP32(workBuf, dataBuf, inputGM, gmOffset, 1);
        Abs(workBuf, workBuf, 1);
        return workBuf.GetValue(0);
    }

    // p=1 或 p=2: 直接路径，不会溢出
    if (p == 1.0f || p == 2.0f) {
        float norm = 0.0f;
        for (int64_t b = 0; b < numBlocks; ++b) {
            int64_t gmOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
            int64_t remaining = blockSize;
            int64_t chunkStart = 0;
            while (remaining > 0) {
                int64_t chunkLen = (remaining > tileLength) ? tileLength : remaining;
                int64_t alignedLen = LoadChunkAndCastToFP32(workBuf, dataBuf, inputGM,
                    gmOffset + chunkStart, chunkLen);
                Abs(workBuf, workBuf, static_cast<int32_t>(alignedLen));
                if (p == 2.0f) {
                    Mul(workBuf, workBuf, workBuf, static_cast<int32_t>(alignedLen));
                }
                ReduceSum<float>(reduceLocal, workBuf, workBuf, static_cast<uint32_t>(alignedLen));
                norm += reduceLocal.GetValue(0);
                remaining -= chunkLen;
                chunkStart += chunkLen;
            }
        }
        if (p == 2.0f) {
            norm = ScalarSqrt(tmpBuf, norm);
        }
        return norm;
    }

    // 通用 p: 用 log-sum-exp 避免溢出
    // norm = (sum(|x|^p))^(1/p) = exp((maxPLogX + log(sumExp)) / p)
    float maxPLogX = -1e30f;
    for (int64_t b = 0; b < numBlocks; ++b) {
        int64_t gmOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
        int64_t remaining = blockSize;
        int64_t chunkStart = 0;
        while (remaining > 0) {
            int64_t chunkLen = (remaining > tileLength) ? tileLength : remaining;
            int64_t alignedLen = LoadChunkAndCastToFP32(workBuf, dataBuf, inputGM,
                gmOffset + chunkStart, chunkLen);
            Abs(workBuf, workBuf, static_cast<int32_t>(alignedLen));
            Maxs(workBuf, workBuf, eps, static_cast<int32_t>(alignedLen));
            Log(workBuf, workBuf, static_cast<int32_t>(alignedLen));
            Muls(workBuf, workBuf, p, static_cast<int32_t>(alignedLen));
            ReduceMax<float>(reduceLocal, workBuf, workBuf, static_cast<uint32_t>(alignedLen));
            float chunkMax = reduceLocal.GetValue(0);
            if (chunkMax > maxPLogX) {
                maxPLogX = chunkMax;
            }
            remaining -= chunkLen;
            chunkStart += chunkLen;
        }
    }

    float sumExp = 0.0f;
    for (int64_t b = 0; b < numBlocks; ++b) {
        int64_t gmOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
        int64_t remaining = blockSize;
        int64_t chunkStart = 0;
        while (remaining > 0) {
            int64_t chunkLen = (remaining > tileLength) ? tileLength : remaining;
            int64_t alignedLen = LoadChunkAndCastToFP32(workBuf, dataBuf, inputGM,
                gmOffset + chunkStart, chunkLen);
            Abs(workBuf, workBuf, static_cast<int32_t>(alignedLen));
            Maxs(workBuf, workBuf, eps, static_cast<int32_t>(alignedLen));
            Log(workBuf, workBuf, static_cast<int32_t>(alignedLen));
            Muls(workBuf, workBuf, p, static_cast<int32_t>(alignedLen));
            Adds(workBuf, workBuf, -maxPLogX, static_cast<int32_t>(alignedLen));
            Exp(workBuf, workBuf, static_cast<int32_t>(alignedLen));
            ReduceSum<float>(reduceLocal, workBuf, workBuf, static_cast<uint32_t>(alignedLen));
            sumExp += reduceLocal.GetValue(0);
            remaining -= chunkLen;
            chunkStart += chunkLen;
        }
    }

    if (sumExp <= 0.0f) {
        return 0.0f;
    }
    float logSumExp = maxPLogX + ScalarLog(tmpBuf, sumExp);
    return ScalarExp(tmpBuf, logSumExp / p);
}

} // namespace NsRenorm

#endif // _RENORM_P_POSITIVE_H_
