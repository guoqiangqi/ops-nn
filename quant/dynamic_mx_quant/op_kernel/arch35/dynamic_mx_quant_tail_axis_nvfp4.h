/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DYNAMIC_MX_QUANT_TAIL_AXIS_NVFP4_H
#define DYNAMIC_MX_QUANT_TAIL_AXIS_NVFP4_H
#include "dynamic_mx_quant_nvfp4_pipeline.h"
namespace DynamicMxQuant {
template <class T>
class DynamicMxQuantTailAxisNvfp4 : private Nvfp4Pipeline<T> {
    struct Batch {
        int64_t xOffset, yOffset, scaleOffset;
        uint32_t elements, blocks, scaleBytes;
    };

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale, const DynamicMxQuantNvfp4TilingData* data)
    {
        data_ = data;
        this->InitBuffers(x, y, scale, data->ubBlockNum, data->ubBlockNum);
    }
    template <uint64_t RoundModeKey>
    __aicore__ inline void Process()
    {
        ProcessBatches<RoundModeKey>();
    }

private:
    __aicore__ inline Batch NextRowBatch(int64_t& cursor, int64_t end)
    {
        int64_t tasks = end - cursor;
        if (tasks > data_->ubBlockNum / 32)
            tasks = data_->ubBlockNum / 32;
        Batch batch;
        const int64_t row = cursor / data_->tasksPerRow;
        const int64_t taskInRow = cursor % data_->tasksPerRow;
        if (tasks > data_->tasksPerRow - taskInRow)
            tasks = data_->tasksPerRow - taskInRow;
        const int64_t first = taskInRow * 32;
        int64_t elements = data_->k - first * 16;
        if (elements > tasks * 512)
            elements = tasks * 512;
        batch.xOffset = row * data_->k + first * 16;
        batch.yOffset = row * (data_->k / 2) + first * 8;
        batch.scaleOffset = row * data_->scaleStride + first;
        batch.elements = elements;
        batch.blocks = (elements + 15) / 16;
        batch.scaleBytes = (batch.blocks + 1) / 2 * 2;
        cursor += tasks;
        return batch;
    }
    __aicore__ inline void CopyIn(const Batch& batch) { this->CopyInContiguous(batch.xOffset, batch.elements); }
    template <int Mode>
    __aicore__ inline void Compute(const Nvfp4VfParams& params)
    {
        auto buffers = this->template ComputeValues<Mode>(params, data_->maxLowBound);
        this->CommitOutputs(buffers);
    }
    __aicore__ inline void CopyOut(const Batch& batch)
    {
        Nvfp4Pipeline<T>::template CopyOut<false>(1, batch.yOffset, batch.elements / 2, batch.scaleOffset,
                                                  batch.scaleBytes);
    }
    // Dense input: fixed-size batches share all VF and DMA lengths. Only
    // offsets advance in the steady loop; a partial batch is handled once.
    template <int Mode>
    __aicore__ inline void ProcessDense(int64_t startTask, int64_t endTask)
    {
        const int64_t firstBlock = startTask * 32;
        const int64_t endBlock = endTask * 32 < data_->rows * data_->blocks ? endTask * 32 :
                                                                              data_->rows * data_->blocks;
        const uint32_t capacity = data_->ubBlockNum;
        const int64_t fullBatches = (endBlock - firstBlock) / capacity;
        const uint32_t tailBlocks = (endBlock - firstBlock) % capacity;
        Batch current{firstBlock * 16, firstBlock * 8, firstBlock, capacity * 16, capacity, capacity};
        if (fullBatches == 0) {
            current.elements = tailBlocks * 16;
            current.blocks = tailBlocks;
            current.scaleBytes = (tailBlocks + 1) / 2 * 2;
            CopyIn(current);
            Compute<Mode>(Nvfp4GetVfParams(current));
            CopyOut(current);
            return;
        }
        const Nvfp4VfParams fullParams = Nvfp4GetVfParams(current);
        CopyIn(current);
        for (int64_t i = 1; i < fullBatches; ++i) {
            Batch next = current;
            next.xOffset += capacity * 16;
            next.yOffset += capacity * 8;
            next.scaleOffset += capacity;
            CopyIn(next);
            Compute<Mode>(fullParams);
            CopyOut(current);
            current = next;
        }
        if (tailBlocks != 0) {
            Batch tail{current.xOffset + capacity * 16,
                       current.yOffset + capacity * 8,
                       current.scaleOffset + capacity,
                       tailBlocks * 16,
                       tailBlocks,
                       (tailBlocks + 1) / 2 * 2};
            CopyIn(tail);
            Compute<Mode>(fullParams);
            CopyOut(current);
            Compute<Mode>(Nvfp4GetVfParams(tail));
            CopyOut(tail);
        } else {
            Compute<Mode>(fullParams);
            CopyOut(current);
        }
    }
    template <int Mode>
    __aicore__ inline void ProcessBatches()
    {
        const int64_t core = GetBlockIdx();
        const int64_t precedingExtra = core < data_->formerCoreNum ? core : data_->formerCoreNum;
        int64_t cursor = core * data_->tasksPerCore + precedingExtra;
        int64_t end = cursor + data_->tasksPerCore + (core < data_->formerCoreNum ? 1 : 0);
        if (end > data_->totalTasks)
            end = data_->totalTasks;
        if (cursor >= end)
            return;
        if (data_->isDense) {
            ProcessDense<Mode>(cursor, end);
            return;
        }
        Batch current = NextRowBatch(cursor, end);
        CopyIn(current);
        while (cursor < end) {
            Batch next = NextRowBatch(cursor, end);
            CopyIn(next);
            Compute<Mode>(Nvfp4GetVfParams(current));
            CopyOut(current);
            current = next;
        }
        Compute<Mode>(Nvfp4GetVfParams(current));
        CopyOut(current);
    }
    const DynamicMxQuantNvfp4TilingData* data_;
};
} // namespace DynamicMxQuant
#endif
