/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DYNAMIC_MX_QUANT_TAIL_AXIS_NVFP4_BLOCK16_H
#define DYNAMIC_MX_QUANT_TAIL_AXIS_NVFP4_BLOCK16_H
#include "dynamic_mx_quant_nvfp4_pipeline.h"
#include "dynamic_mx_quant_nvfp4_block16_tilingdata.h"
namespace DynamicMxQuant {
// Layout only: original NVFP4 numerical functions are included unchanged.
__aicore__ inline void Nvfp4Block16ScaleLayout(__ubuf__ uint8_t* raw, uint32_t count, uint16_t blocks, uint16_t stride,
                                               uint16_t rawStride, uint16_t firstColumn, bool reverse)
{
    __VEC_SCOPE__
    {
        R::RegTensor<uint16_t> lane, q, z, row, col, index, product, values, zero, rowWidth, rawWidth;
        R::Arange((R::RegTensor<int16_t>&)lane, int16_t(0));
        R::Duplicate(zero, uint16_t(0));
        R::Duplicate(rowWidth, stride);
        R::Duplicate(rawWidth, rawStride);
        const uint32_t windows = (count + 127) / 128;
        for (uint16_t step = 0; step < windows; ++step) {
            const uint32_t start = (reverse ? windows - step - 1 : step) * 128;
            uint32_t remaining = count - start;
            auto valid = R::UpdateMask<uint16_t>(remaining);
            R::Adds(q, lane, uint16_t(start), valid);
            R::Adds(z, q, firstColumn, valid);
            R::Div(row, z, rowWidth, valid);
            R::Mul(product, row, rowWidth, valid);
            R::Sub(col, z, product, valid);
            R::Mul(index, row, rawWidth, valid);
            R::Add(index, index, col, valid);
            R::Adds(index, index, uint16_t(0 - firstColumn), valid);
            R::MaskReg realScale;
            R::Compares<uint16_t, CMPMODE::LT>(realScale, col, blocks, valid);
            R::DataCopyGather(values, raw, index, realScale);
            R::Select(values, values, zero, realScale);
            uint32_t bytes = (count - start < 128 ? count - start : 128) * 2;
            auto storeMask = R::UpdateMask<uint8_t>(bytes);
            R::StoreAlign<uint8_t, R::StoreDist::DIST_PACK_B16>(raw + start, (R::RegTensor<uint8_t>&)values, storeMask);
        }
    }
}

template <class T>
class DynamicMxQuantTailAxisNvfp4Block16 : private Nvfp4Pipeline<T> {
    using Nvfp4Pipeline<T>::pipe_;
    using Nvfp4Pipeline<T>::xQueue_;
    using Nvfp4Pipeline<T>::x_;
    struct Batch {
        int64_t xOffset, yOffset, scaleOffset;
        uint32_t elements, blocks, scaleBytes;
        uint32_t rowCount{0};
    };

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale, const DynamicMxQuantNvfp4Block16TilingData* ext)
    {
        ext_ = ext;
        data_ = &ext->legacy;
        this->InitBuffers(x, y, scale, data_->ubBlockNum, ext->scaleSlotBytes);
    }
    template <uint64_t RoundModeKey>
    __aicore__ inline void Process()
    {
        ProcessBatches<RoundModeKey>();
    }

private:
    __aicore__ inline Batch NextPaddedBatch(int64_t& cursor, int64_t end)
    {
        const uint32_t rows = end - cursor < ext_->rowsPerBatch ? end - cursor : ext_->rowsPerBatch;
        Batch batch{cursor * data_->k,
                    cursor * (data_->k / 2),
                    cursor * data_->scaleStride,
                    uint32_t(rows * ext_->rowPitch),
                    uint32_t(rows * ext_->blocksPerPaddedRow),
                    uint32_t(rows * data_->scaleStride),
                    rows};
        cursor += rows;
        return batch;
    }
    __aicore__ inline void CopyIn(const Batch& batch)
    {
        if (batch.rowCount == 0) {
            this->CopyInContiguous(batch.xOffset, batch.elements);
            return;
        }
        auto x = xQueue_.template AllocTensor<T>();
        {
            auto bits = x.template ReinterpretCast<uint16_t>();
            Duplicate<uint16_t>(bits, uint16_t(0x7fff), batch.elements);
            event_t event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(event);
            WaitFlag<HardEvent::V_MTE2>(event);
            union {
                uint16_t bits;
                T value;
            } nan;
            nan.bits = 0x7fff;
            const uint32_t alignedK = (data_->k + 15) / 16 * 16;
            DataCopyPad(x, x_[batch.xOffset],
                        DataCopyExtParams{uint16_t(batch.rowCount), uint32_t(data_->k * 2), 0,
                                          uint32_t((ext_->rowPitch - alignedK) / 16), 0},
                        DataCopyPadExtParams<T>{true, 0, uint8_t(alignedK - data_->k), nan.value});
        }
        xQueue_.EnQue(x);
    }
    template <int Mode>
    __aicore__ inline void Compute(const Nvfp4VfParams& params, const Batch& batch)
    {
        auto buffers = this->template ComputeValues<Mode>(params, data_->maxLowBound);
        auto& scale = buffers.scale;
        if (batch.rowCount != 0) {
            if (ext_->blocksPerPaddedRow != data_->scaleStride || data_->blocks != data_->scaleStride)
                Nvfp4Block16ScaleLayout((__ubuf__ uint8_t*)scale.GetPhyAddr(), batch.scaleBytes,
                                        uint16_t(data_->blocks), uint16_t(data_->scaleStride),
                                        uint16_t(ext_->blocksPerPaddedRow), 0, false);
        } else {
            Nvfp4Block16ScaleLayout((__ubuf__ uint8_t*)scale.GetPhyAddr(), batch.scaleBytes, uint16_t(data_->blocks),
                                    uint16_t(data_->scaleStride), uint16_t(data_->blocks),
                                    uint16_t((batch.xOffset / 16) % data_->blocks), true);
        }
        this->CommitOutputs(buffers);
    }
    __aicore__ inline void CopyOut(const Batch& batch)
    {
        if (batch.rowCount != 0) {
            Nvfp4Pipeline<T>::template CopyOut<true>(uint16_t(batch.rowCount), batch.yOffset, uint32_t(data_->k / 2),
                                                     batch.scaleOffset, uint32_t(data_->scaleStride));
        } else {
            Nvfp4Pipeline<T>::template CopyOut<false>(1, batch.yOffset, batch.elements / 2, batch.scaleOffset,
                                                      batch.scaleBytes);
        }
    }
    // Dense input: fixed-size batches share all VF and DMA lengths. Only
    // offsets advance in the steady loop; a partial batch is handled once.
    __aicore__ inline Batch MakeDenseBatch(int64_t first, uint32_t blocks)
    {
        const int64_t scaleStart = first / data_->blocks * data_->scaleStride + first % data_->blocks;
        const uint32_t scaleBytes = blocks + (first + blocks) / data_->blocks - first / data_->blocks;
        return Batch{first * 16, first * 8, scaleStart, blocks * 16, blocks, scaleBytes, 0};
    }
    template <int Mode>
    __aicore__ inline void ProcessDense(int64_t startTask, int64_t endTask)
    {
        int64_t first = startTask * 32;
        const int64_t total = data_->rows * data_->blocks;
        const int64_t end = endTask * 32 < total ? endTask * 32 : total;
        uint32_t count = end - first < data_->ubBlockNum ? end - first : data_->ubBlockNum;
        Batch current = MakeDenseBatch(first, count);
        first += count;
        CopyIn(current);
        while (first < end) {
            count = end - first < data_->ubBlockNum ? end - first : data_->ubBlockNum;
            Batch next = MakeDenseBatch(first, count);
            first += count;
            CopyIn(next);
            Compute<Mode>(Nvfp4GetVfParams(current), current);
            CopyOut(current);
            current = next;
        }
        Compute<Mode>(Nvfp4GetVfParams(current), current);
        CopyOut(current);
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
        if (ext_->layoutMode == 1) {
            ProcessDense<Mode>(cursor, end);
            return;
        }
        Batch current = NextPaddedBatch(cursor, end);
        CopyIn(current);
        while (cursor < end) {
            Batch next = NextPaddedBatch(cursor, end);
            CopyIn(next);
            Compute<Mode>(Nvfp4GetVfParams(current), current);
            CopyOut(current);
            current = next;
        }
        Compute<Mode>(Nvfp4GetVfParams(current), current);
        CopyOut(current);
    }
    const DynamicMxQuantNvfp4TilingData* data_;
    const DynamicMxQuantNvfp4Block16TilingData* ext_;
};
} // namespace DynamicMxQuant
#endif
