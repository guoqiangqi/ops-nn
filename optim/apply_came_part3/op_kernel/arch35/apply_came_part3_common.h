/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _APPLY_CAME_PART3_COMMON_H_
#define _APPLY_CAME_PART3_COMMON_H_

#include "kernel_operator.h"
#include "apply_came_part3_tiling_data.h"

constexpr int64_t SCALAR_INPUT_SIZE = 8; // 32B / 4B
constexpr int64_t DEFAULT_QUEUE_BUFFE_SIZE = 2;
constexpr int64_t ONE_VECTOR_BLOCK_SIZE = 256;
constexpr int64_t CAME_ONE_BLOCK_SIZE = 32;
constexpr int64_t REP_BLOCK_STRIDE = 8;
constexpr int64_t FP16_ONE_BLOCK_COUNT = 16;
constexpr int64_t FP32_ONE_BLOCK_COUNT = 8;
constexpr int64_t BUFFER_SIZE = 3;
constexpr int64_t ONE_BLOCK_INT32_COUNT = 8;
constexpr int64_t SPLIT_PART = 2;
constexpr int64_t ONE_VECTOR_FP32_SIZE = 64;
constexpr int64_t MAX_REPEAT_TIME = 255;
constexpr int64_t INT64_ONE_BLOCK_COUNT = 4;
constexpr int64_t MAX_POST_BUFFER_SIZE = 16384;
constexpr uint32_t DET_WORKSPACE_SIZE = 392;  // 8 * 49
constexpr uint32_t DET_WORKSPACE_BYTE = 1568; // 32B * 49

struct CamePart3InOut {
    GM_ADDR u;
    GM_ADDR mIn;
    GM_ADDR eps;
    GM_ADDR beta1;
    GM_ADDR clipThreshold;
    GM_ADDR sumSquareU;
    GM_ADDR globalShape;
    GM_ADDR mOut;
    GM_ADDR sumUR;
    GM_ADDR sumUC;
    GM_ADDR sumURC;
};

__aicore__ inline int64_t ApplyCamePart3Ceil(int64_t value, int64_t factor)
{
    return factor == 0 ? value : (value + factor - 1) / factor * factor;
}

__aicore__ inline void ApplyCamePart3SumUCTail(AscendC::LocalTensor<float>& ubLocal4,
                                               AscendC::LocalTensor<float>& ubLocal3, int64_t baseM, int64_t rowNum,
                                               int64_t calcSize, int64_t tailBlockStride)
{
    uint64_t tailMask = baseM % ONE_VECTOR_FP32_SIZE;
    uint64_t lastOffset = baseM / ONE_VECTOR_FP32_SIZE * ONE_VECTOR_FP32_SIZE;
    int64_t repeatTimes = rowNum > MAX_REPEAT_TIME ? MAX_REPEAT_TIME : rowNum;
    int64_t remaining = rowNum;
    int64_t offset = lastOffset;
    AscendC::Add(ubLocal4[lastOffset], ubLocal3[lastOffset], ubLocal4[calcSize + lastOffset], tailMask, repeatTimes,
                 {1, 1, 1, static_cast<uint8_t>(tailBlockStride), static_cast<uint8_t>(tailBlockStride),
                  static_cast<uint8_t>(tailBlockStride)});
    remaining -= repeatTimes;
    offset += tailBlockStride * FP32_ONE_BLOCK_COUNT * repeatTimes;
    while (remaining > 0) {
        repeatTimes = remaining > MAX_REPEAT_TIME ? MAX_REPEAT_TIME : remaining;
        AscendC::Add(ubLocal4[offset], ubLocal3[offset], ubLocal4[calcSize + offset], tailMask, repeatTimes,
                     {1, 1, 1, static_cast<uint8_t>(tailBlockStride), static_cast<uint8_t>(tailBlockStride),
                      static_cast<uint8_t>(tailBlockStride)});
        remaining -= repeatTimes;
        offset += tailBlockStride * FP32_ONE_BLOCK_COUNT * repeatTimes;
    }
}

__aicore__ inline void ApplyCamePart3CalcSumUC(AscendC::LocalTensor<float>& ubLocal2,
                                               AscendC::LocalTensor<float>& ubLocal3,
                                               AscendC::LocalTensor<float>& ubLocal4, int64_t baseM, int64_t baseN,
                                               int64_t bufSize, int64_t tailBlockStride)
{
    int64_t rowNum = baseN;
    AscendC::Muls(ubLocal4, ubLocal2, static_cast<float>(1.0), bufSize);
    AscendC::Muls(ubLocal3, ubLocal2, static_cast<float>(1.0), bufSize);
    AscendC::PipeBarrier<PIPE_V>();
    int64_t blockSize = ApplyCamePart3Ceil(baseM, FP32_ONE_BLOCK_COUNT);
    int64_t calcSize = baseN / SPLIT_PART * blockSize;
    uint64_t mask = baseM < ONE_VECTOR_FP32_SIZE ? blockSize : ONE_VECTOR_FP32_SIZE;
    int64_t tailOffset = 0;
    bool hasTail = false;
    while (rowNum > 1) {
        if (rowNum % SPLIT_PART) {
            if (!hasTail) {
                hasTail = true;
                tailOffset = (rowNum - 1) * blockSize;
            } else {
                int64_t currentTail = (rowNum - 1) * blockSize;
                AscendC::Add(ubLocal3[tailOffset], ubLocal4[currentTail], ubLocal3[tailOffset], baseM);
            }
            calcSize = rowNum / SPLIT_PART * blockSize;
        }
        rowNum /= SPLIT_PART;
        AscendC::PipeBarrier<PIPE_V>();
        if (baseM % ONE_VECTOR_FP32_SIZE == 0) {
            int64_t repeatTimes = rowNum * baseM / ONE_VECTOR_FP32_SIZE;
            AscendC::Add(ubLocal4, ubLocal3, ubLocal4[calcSize], mask, repeatTimes,
                         {1, 1, 1, REP_BLOCK_STRIDE, REP_BLOCK_STRIDE, REP_BLOCK_STRIDE});
        } else {
            int64_t fullVectors = baseM / ONE_VECTOR_FP32_SIZE;
            for (int64_t vectorIdx = 0; vectorIdx < fullVectors; ++vectorIdx) {
                int64_t offset = vectorIdx * ONE_VECTOR_FP32_SIZE;
                AscendC::Add(ubLocal4[offset], ubLocal3[offset], ubLocal4[calcSize + offset], mask, rowNum,
                             {1, 1, 1, static_cast<uint8_t>(tailBlockStride), static_cast<uint8_t>(tailBlockStride),
                              static_cast<uint8_t>(tailBlockStride)});
            }
            if (baseM % ONE_VECTOR_FP32_SIZE) {
                ApplyCamePart3SumUCTail(ubLocal4, ubLocal3, baseM, rowNum, calcSize, tailBlockStride);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubLocal3, ubLocal4, static_cast<float>(1.0), calcSize);
        AscendC::PipeBarrier<PIPE_V>();
        calcSize /= SPLIT_PART;
    }
    if (hasTail) {
        AscendC::Add(ubLocal4, ubLocal3[tailOffset], ubLocal4, baseM);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

#endif
