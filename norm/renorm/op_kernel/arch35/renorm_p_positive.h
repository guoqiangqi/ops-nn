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
// 遍历子张量的所有连续段，计算 sum(|x|^p)，最后取 (1/p) 次方根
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
    float norm = 0.0f;
    LocalTensor<float> reduceLocal = reduceBuf.ReinterpretCast<float>();

    for (int64_t b = 0; b < numBlocks; ++b) {
        int64_t gmOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
        int64_t remaining = blockSize;
        int64_t chunkStart = 0;

        while (remaining > 0) {
            int64_t chunkLen = (remaining > tileLength) ? tileLength : remaining;

            // 加载数据并 Cast 到 FP32
            int64_t alignedLen = LoadChunkAndCastToFP32(workBuf, dataBuf, inputGM,
                gmOffset + chunkStart, chunkLen);

            // Abs → workBuf = |x|
            Abs(workBuf, workBuf, static_cast<int32_t>(alignedLen));

            // |x|^p
            if (p == 2.0f) {
                // |x|^2 = |x| * |x|
                Mul(workBuf, workBuf, workBuf, static_cast<int32_t>(alignedLen));
            } else if (p == 1.0f) {
                // |x|^1 = |x|，无需额外操作
            } else {
                // 通用 p: |x|^p = exp(p * log(|x|))
                Maxs(workBuf, workBuf, eps, static_cast<int32_t>(alignedLen));
                Log(workBuf, workBuf, static_cast<int32_t>(alignedLen));
                Muls(workBuf, workBuf, p, static_cast<int32_t>(alignedLen));
                Exp(workBuf, workBuf, static_cast<int32_t>(alignedLen));
            }

            // ReduceSum → partial sum
            ReduceSum<float>(reduceLocal, workBuf, workBuf, static_cast<uint32_t>(alignedLen));
            norm += reduceLocal.GetValue(0);

            remaining -= chunkLen;
            chunkStart += chunkLen;
        }
    }

    // norm^(1/p)
    if (p == 1.0f) {
        // norm 已经是结果
    } else if (p == 2.0f) {
        norm = ScalarSqrt(tmpBuf, norm);
    } else {
        norm = ScalarPow(tmpBuf, norm, 1.0f / p, eps);
    }

    return norm;
}

} // namespace NsRenorm

#endif // _RENORM_P_POSITIVE_H_
