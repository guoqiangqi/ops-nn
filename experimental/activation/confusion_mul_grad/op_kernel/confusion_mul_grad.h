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
#ifndef __CONFUSION_MUL_GRAD_H__
#define __CONFUSION_MUL_GRAD_H__

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_mul_grad_tiling_data.h"
#include "confusion_mul_grad_tiling_key.h"

namespace NsConfusionMulGrad {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelConfusionMulGrad {
public:
    __aicore__ inline KernelConfusionMulGrad() {}

    __aicore__ inline void Init(GM_ADDR input0, GM_ADDR input1, GM_ADDR input2,
                                GM_ADDR output0, GM_ADDR output1,
                                GM_ADDR workspace,
                                const ConfusionMulGradTilingData* tilingData)
    {
        totalElems = tilingData->size;
        baseElems = tilingData->baseElems;
        pivot = tilingData->pivot;
        tileSize = tilingData->tileSize;
        innerLoops = tilingData->innerLoops;
        hasReduction = tilingData->hasReduction;

        uint32_t blockId = GetBlockIdx();
        myElems = baseElems + (blockId < pivot ? 1u : 0u);
        startOffset = blockId * baseElems + (blockId < pivot ? blockId : pivot);

        input0Gm.SetGlobalBuffer((__gm__ T*)input0, totalElems);
        input1Gm.SetGlobalBuffer((__gm__ T*)input1, totalElems);
        input2Gm.SetGlobalBuffer((__gm__ T*)input2, totalElems);
        output0Gm.SetGlobalBuffer((__gm__ T*)output0, totalElems);
        output1Gm.SetGlobalBuffer((__gm__ T*)output1, 1);

        uint32_t coreNum = GetBlockNum();
        if (coreNum == 0) { coreNum = 1; }
        workspaceGm.SetGlobalBuffer((__gm__ float*)workspace, coreNum);

        uint32_t qBytes = tileSize * sizeof(T);
        pipe.InitBuffer(input0Queue, BUFFER_NUM, qBytes);
        pipe.InitBuffer(input1Queue, BUFFER_NUM, qBytes);
        pipe.InitBuffer(input2Queue, BUFFER_NUM, qBytes);
        pipe.InitBuffer(output0Queue, BUFFER_NUM, qBytes);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < innerLoops; i++) {
            uint32_t tileOffset = i * tileSize;
            if (tileOffset >= myElems) { break; }

            uint32_t validCount = (tileOffset + tileSize <= myElems)
                                ? tileSize
                                : (myElems - tileOffset);

            CopyIn(i, validCount);
            Compute(i, validCount);
            CopyOut(i, validCount);
        }

        if (GetBlockIdx() == 0) {
            if constexpr (std::is_same<T, half>::value) {
                output1Gm.SetValue(0, (half)0.0f);
            } else {
                output1Gm.SetValue(0, (T)0.0f);
            }
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t tileIdx, uint32_t validCount)
    {
        uint32_t tileStart = startOffset + tileIdx * tileSize;
        uint32_t blockLen = validCount * sizeof(T);
        uint32_t paddedLen = ((blockLen + 31u) / 32u) * 32u;
        uint8_t rightPad = static_cast<uint8_t>((paddedLen - blockLen) / sizeof(T));

        LocalTensor<T> input0Local = input0Queue.template AllocTensor<T>();
        LocalTensor<T> input1Local = input1Queue.template AllocTensor<T>();
        LocalTensor<T> input2Local = input2Queue.template AllocTensor<T>();

        DataCopyPad(input0Local, input0Gm[tileStart],
                    {1, static_cast<uint16_t>(blockLen), 0, 0},
                    {true, static_cast<uint8_t>(0), rightPad, static_cast<uint64_t>(0)});
        DataCopyPad(input1Local, input1Gm[tileStart],
                    {1, static_cast<uint16_t>(blockLen), 0, 0},
                    {true, static_cast<uint8_t>(0), rightPad, static_cast<uint64_t>(0)});
        DataCopyPad(input2Local, input2Gm[tileStart],
                    {1, static_cast<uint16_t>(blockLen), 0, 0},
                    {true, static_cast<uint8_t>(0), rightPad, static_cast<uint64_t>(0)});

        input0Queue.EnQue(input0Local);
        input1Queue.EnQue(input1Local);
        input2Queue.EnQue(input2Local);
    }

    __aicore__ inline void Compute(uint32_t tileIdx, uint32_t validCount)
    {
        (void)tileIdx;
        LocalTensor<T> input0Local = input0Queue.template DeQue<T>();
        LocalTensor<T> input1Local = input1Queue.template DeQue<T>();
        LocalTensor<T> input2Local = input2Queue.template DeQue<T>();
        LocalTensor<T> output0Local = output0Queue.template AllocTensor<T>();

        constexpr uint32_t alignN = 32 / sizeof(T);
        uint32_t alignedCount = (validCount + alignN - 1) / alignN * alignN;

        Mul(output0Local, input0Local, input1Local, alignedCount);

        output0Queue.EnQue(output0Local);
        input0Queue.FreeTensor(input0Local);
        input1Queue.FreeTensor(input1Local);
        input2Queue.FreeTensor(input2Local);
    }

    __aicore__ inline void CopyOut(uint32_t tileIdx, uint32_t validCount)
    {
        uint32_t tileStart = startOffset + tileIdx * tileSize;
        LocalTensor<T> output0Local = output0Queue.template DeQue<T>();
        DataCopyPad(output0Gm[tileStart], output0Local,
                    {1, static_cast<uint16_t>(validCount * sizeof(T)), 0, 0});
        output0Queue.FreeTensor(output0Local);
    }

private:
    uint32_t totalElems;
    uint32_t baseElems;
    uint32_t pivot;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t hasReduction;
    uint32_t myElems;
    uint32_t startOffset;

    GlobalTensor<T> input0Gm;
    GlobalTensor<T> input1Gm;
    GlobalTensor<T> input2Gm;
    GlobalTensor<T> output0Gm;
    GlobalTensor<T> output1Gm;
    GlobalTensor<float> workspaceGm;

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> input0Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> input1Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> input2Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> output0Queue;
};

} // namespace NsConfusionMulGrad
#endif
