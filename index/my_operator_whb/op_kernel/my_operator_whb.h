/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_operator_whb.h
 * \brief Kernel implementations for MyOperatorWhb — supports ADD (x1 + x3) and MUL (x1 * x3) operations.
 */

#ifndef MY_OPERATOR_Whb_KERNEL_H
#define MY_OPERATOR_Whb_KERNEL_H

#include "kernel_operator.h"

namespace MyOperatorWhb {
using namespace AscendC;

constexpr int32_t BLOCK_BYTES = 32;       // Data copy block alignment (128B cacheline / 32B alignment for copy)

/**
 * @brief Kernel class for MyOperatorWhb.
 *
 * Supports ADD (y = x1 + x3) and MUL (y = x1 * x3) operations.
 * Uses TilingData::isAdd to select the operation at runtime.
 *
 * @tparam T Data type of the tensor elements (e.g., half, float).
 */
template <typename T, typename F>
class MyOperatorWhbKernel {
public:
    __aicore__ inline MyOperatorWhbKernel() {}

    __aicore__ inline void Init(GM_ADDR x1Gm, GM_ADDR x3Gm, GM_ADDR yGm,
                                GM_ADDR workspace, const optiling::MyOperatorWhbTilingData* tilingData,
                                TPipe* pipe)
    {
        pipe_ = pipe;
        int32_t blockIdx = GetBlockIdx();
        ParseTilingData(tilingData);

        x1Global_.SetGlobalBuffer((__gm__ T*)x1Gm);
        x3Global_.SetGlobalBuffer((__gm__ F*)x3Gm);
        yGlobal_.SetGlobalBuffer((__gm__ T*)yGm);

        int64_t totalElements = mTilingData_.elementNum;

        int32_t coreNum = mTilingData_.blockNum;
        if (coreNum <= 0) {
            coreNum = 1;
        }
        int64_t blockElems = BLOCK_BYTES / sizeof(T);
        if (blockElems <= 0) {
            blockElems = 1;
        }

        int64_t perCoreElements = (totalElements + coreNum - 1) / coreNum;
        perCoreElements = (perCoreElements + blockElems - 1) & ~(blockElems - 1);

        int64_t startIdx = blockIdx * perCoreElements;
        int64_t endIdx = startIdx + perCoreElements;
        if (endIdx > totalElements) {
            endIdx = totalElements;
        }

        coreOffset_ = startIdx;
        perCoreElements_ = endIdx - startIdx;

        int64_t ubSize = mTilingData_.ubSize;
        int64_t usableUbBytes = ubSize - (ubSize >> 2);
        int64_t maxTileElems = (usableUbBytes / static_cast<int64_t>(sizeof(T))) / 2;
        ubProcessLen_ = maxTileElems & ~(blockElems - 1);
        if (ubProcessLen_ < blockElems) {
            ubProcessLen_ = blockElems;
        }
        if (ubProcessLen_ > perCoreElements_) {
            ubProcessLen_ = perCoreElements_;
        }

        const uint32_t bufSize = ubProcessLen_ * sizeof(T);
        pipe_->InitBuffer(bufX1_, bufSize);
        pipe_->InitBuffer(bufY_,  bufSize);
    }

    __aicore__ inline void Process()
    {
        if (perCoreElements_ <= 0) {
            return;
        }

        LocalTensor<T> ubX1 = bufX1_.template Get<T>();
        LocalTensor<T> ubY  = bufY_.template Get<T>();

        F scalarValue = x3Global_.GetValue(0);

        int64_t remaining = perCoreElements_;
        int64_t offset = 0;
        while (remaining > 0) {
            int64_t curLen = (remaining > ubProcessLen_) ? ubProcessLen_ : remaining;

            DataCopy(ubX1, x1Global_[coreOffset_ + offset], curLen);

            if (mTilingData_.isAdd) {
                Adds(ubY, ubX1, scalarValue, curLen);
            } else {
                Mul(ubY, ubX1, scalarValue, curLen);
            }

            DataCopy(yGlobal_[coreOffset_ + offset], ubY, curLen);

            offset += curLen;
            remaining -= curLen;
        }
    }

private:
    __aicore__ inline void ParseTilingData(const optiling::MyOperatorWhbTilingData* tilingData)
    {
        mTilingData_.elementNum = tilingData->elementNum;
        mTilingData_.cacheLineNum = tilingData->cacheLineNum;
        mTilingData_.isAdd = tilingData->isAdd;
        mTilingData_.blockNum = tilingData->blockNum;
        mTilingData_.ubSize = tilingData->ubSize;
    }

    TPipe* pipe_ = nullptr;
    int64_t coreOffset_ = 0;
    int64_t perCoreElements_ = 0;
    int64_t ubProcessLen_ = 0;

    GlobalTensor<T> x1Global_;
    GlobalTensor<F> x3Global_;
    GlobalTensor<T> yGlobal_;

    optiling::MyOperatorWhbTilingData mTilingData_;

    TBuf<TPosition::VECCALC> bufX1_;
    TBuf<TPosition::VECCALC> bufY_;
};

}  // namespace MyOperatorWhb

#endif  // MY_OPERATOR_Whb_KERNEL_H