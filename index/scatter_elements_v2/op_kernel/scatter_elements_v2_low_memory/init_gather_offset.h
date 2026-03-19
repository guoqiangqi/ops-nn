/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file init_gather_offset.h
 * \brief transpose时搬入搬出转连续使用的是gather重构内存，这里初始化Gather接口所用的offset
 */

#ifndef INIT_GATHER_OFFSET_H_
#define INIT_GATHER_OFFSET_H_
#include "common.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;


template <typename T>
class InitGatherOffset {
public:
    __aicore__ inline InitGatherOffset() {}

    __aicore__ inline void Init(GlobalTensor<int32_t>& offsetGmTensor, LocalTensor<uint8_t>& allUbLocal, uint64_t weight, uint64_t weightAlign) {
        this->offsetGmTensor = offsetGmTensor;
        this->allUbLocal = allUbLocal;
        this->weight = weight;
        this->weightAlign = weightAlign;
    }

    __aicore__ inline void SetCoreNums(int32_t coreNums) {
        this->coreNums = coreNums;
    }

    // [32, weight] -> [32, weightAlign]
    __aicore__ inline void ProcessPad() {
        uint32_t coreId = 0;
        for (uint32_t i = 0; i < BLOCK_SIZE; i++) {
            coreId = this->GetNextCore(coreId);
            if (GetBlockIdx() == coreId) {
                this->Compute(i);
                PIPE_V_S();
                this->CopyOut(i, true);
                PIPE_MTE3_S();
            }
        }
    }
    // [32, weightAlign] -> [32, weight]
    __aicore__ inline void ProcessUnPad() {
        uint32_t coreId = 0;
        PRINTF("xDim0 <= 128 \n");
        for (uint32_t i = 0; i < BLOCK_SIZE; i++) {
            coreId = this->GetNextCore(coreId);
            if (GetBlockIdx() == coreId) {
                PRINTF("batch: %u \n", i);
                this->Compute(i);
                PIPE_V_S();
                this->CopyOut(i, false);
                PIPE_MTE3_S();
            }
        }
        SyncAll();
        if (GetBlockIdx() == 0) {
            PRINTF("****************************************************** \n");
            for (uint32_t j = 0; j < 32; j++) {
                for (uint32_t k = 0; k < 10; k++) {
                    PRINTF("%u ", this->offsetGmTensor.GetValue(j * 10 + k));
                }
                PRINTF("\n");
            }
            PRINTF("****************************************************** \n");
        }
    }
private:
    __aicore__ inline void Compute(uint32_t batch) {
        auto offsetUbLocal = this->allUbLocal.template ReinterpretCast<int32_t>();
        CreateVecIndex(offsetUbLocal, (int32_t)(batch * weight), weightAlign);
        PipeBarrier<PIPE_V>();
        Muls(offsetUbLocal, offsetUbLocal, (int32_t)(sizeof(T)), weightAlign);
    }

    __aicore__ inline void CopyOut(uint32_t batch, bool isPad) {
        auto offsetUbLocal = this->allUbLocal.template ReinterpretCast<int32_t>();
        if (isPad) {
            // [32, weight] -> [32, weightAlign]
            DataCopyExtParams dstCopyParams{1, static_cast<uint32_t>(weightAlign * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(this->offsetGmTensor[batch * weightAlign], offsetUbLocal, dstCopyParams);
        } else {
            // [32, weightAlign] -> [32, weight]
            DataCopyExtParams dstCopyParams{1, static_cast<uint32_t>(weight * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(this->offsetGmTensor[batch * weight], offsetUbLocal, dstCopyParams);
        }
    }

    __aicore__ inline uint32_t GetNextCore(uint32_t coreId) {
        coreId += 1;
        if (coreId == this->coreNums) {
            coreId = 0;
        }
        return coreId;
    }

    LocalTensor<uint8_t> allUbLocal;
    GlobalTensor<int32_t> offsetGmTensor;
    int32_t coreNums = 0;
    uint64_t weight = 0;
    uint64_t weightAlign = 0;
};
}
#endif