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
 * \file scatter_update.h
 * \brief
 */
#ifndef __SCATTER_UPDATE_H__
#define __SCATTER_UPDATE_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "scatter_update_tiling_data.h"
#include "scatter_update_tiling_key.h"

namespace NsScatterUpdate {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t ALIGN_BYTES = 32;

template <typename T, typename IDX_T>
class ScatterUpdate {
public:
    __aicore__ inline ScatterUpdate(){};
    __aicore__ inline void Init(GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR out,
                                const ScatterUpdateTilingData* t);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyAll();
    __aicore__ inline void Scatter();
    __aicore__ inline void CopyGm2Gm(GlobalTensor<T>& srcGm, GlobalTensor<T>& dstGm, uint64_t dstOffset,
                                     uint64_t srcOffset, uint32_t len);

private:
    TPipe pipe;
    uint32_t dataPreDim_;
    uint32_t dataAxisDim_;
    uint32_t dataPostDim_;
    uint32_t idxLen_;
    uint32_t tileSize_;
    uint32_t coreId_;
    uint32_t coreNum_;
    GlobalTensor<T> dataGm_;
    GlobalTensor<IDX_T> idxGm_;
    GlobalTensor<T> updGm_;
    GlobalTensor<T> outGm_;

    TQue<TPosition::VECIN, BUFFER_NUM> inQue_;
};

template <typename T, typename IDX_T>
__aicore__ inline void ScatterUpdate<T, IDX_T>::Init(GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR out,
                                                     const ScatterUpdateTilingData* t)
{
    dataPreDim_ = t->dataPreDim;
    dataAxisDim_ = t->dataAxisDim;
    dataPostDim_ = t->dataPostDim;
    idxLen_ = t->idxLen;
    tileSize_ = t->tileSize;

    coreId_ = GetBlockIdx();
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    coreNum_ = GetBlockNum();

    dataGm_.SetGlobalBuffer((__gm__ T*)data);
    idxGm_.SetGlobalBuffer((__gm__ IDX_T*)indices);
    updGm_.SetGlobalBuffer((__gm__ T*)updates);
    outGm_.SetGlobalBuffer((__gm__ T*)out);

    uint32_t allocSize = (tileSize_ * sizeof(T) + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    pipe.InitBuffer(inQue_, BUFFER_NUM, allocSize);
}

template <typename T, typename IDX_T>
__aicore__ inline void ScatterUpdate<T, IDX_T>::CopyGm2Gm(GlobalTensor<T>& srcGm, GlobalTensor<T>& dstGm,
                                                          uint64_t dstOffset, uint64_t srcOffset, uint32_t len)
{
    LocalTensor<T> inLocal = inQue_.AllocTensor<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T) * len), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, 0};

    DataCopyPad(inLocal, srcGm[srcOffset], copyParams, padParams);
    inQue_.EnQue(inLocal);

    LocalTensor<T> deqLocal = inQue_.DeQue<T>();
    DataCopyPad(dstGm[dstOffset], deqLocal, copyParams);
    inQue_.FreeTensor(deqLocal);
}

// 阶段一：把 data 整体拷贝到 out（out 与 data 同形）
template <typename T, typename IDX_T>
__aicore__ inline void ScatterUpdate<T, IDX_T>::CopyAll()
{
    uint64_t total = (uint64_t)dataPreDim_ * dataAxisDim_ * dataPostDim_;
    for (uint64_t offset = coreId_ * tileSize_; offset < total; offset += (uint64_t)coreNum_ * tileSize_) {
        uint32_t len = (total - offset < tileSize_) ? (uint32_t)(total - offset) : tileSize_;
        CopyGm2Gm(dataGm_, outGm_, offset, offset, len);
    }
}

// 阶段二：对每个 (pre, i)，把 updates[pre, i, :] 写到 out[pre, indices[i], :]
template <typename T, typename IDX_T>
__aicore__ inline void ScatterUpdate<T, IDX_T>::Scatter()
{
    uint32_t totalRows = dataPreDim_ * idxLen_;
    for (uint32_t rowId = coreId_; rowId < totalRows; rowId += coreNum_) {
        uint32_t preIdx = rowId / idxLen_;
        uint32_t i = rowId % idxLen_;

        IDX_T indexVal = idxGm_.GetValue(i);
        // 索引合法性校验：仅合法负值归一化，非法索引直接跳过（零写入，AscendC 无异常/错误码机制）
        if (indexVal < -static_cast<IDX_T>(dataAxisDim_) || indexVal >= static_cast<IDX_T>(dataAxisDim_))
            continue;
        // 处理负索引
        if (indexVal < 0)
            indexVal += dataAxisDim_;

        uint64_t srcBase = (uint64_t)preIdx * idxLen_ * dataPostDim_ + (uint64_t)i * dataPostDim_;
        uint64_t dstBase = (uint64_t)preIdx * dataAxisDim_ * dataPostDim_ + (uint64_t)indexVal * dataPostDim_;

        for (uint32_t colOffset = 0; colOffset < dataPostDim_; colOffset += tileSize_) {
            uint32_t len = tileSize_ < (dataPostDim_ - colOffset) ? tileSize_ : (dataPostDim_ - colOffset);
            CopyGm2Gm(updGm_, outGm_, dstBase + colOffset, srcBase + colOffset, len);
        }
    }
}

// 单一正确路径：先把 data 整表拷到 out，经全核同步（SyncAll，同 masked_scatter_v2 先例）
// 确保 CopyAll 的 MTE3 写全部完成后，再沿 axis 写入 updates。
// 若无此同步，多核下 CopyAll 按 tile 分核、Scatter 按 updates 行分核，核间交错会用
// 未更新内容覆盖已写入的 updates 行，使输出退化为原 data。
template <typename T, typename IDX_T>
__aicore__ inline void ScatterUpdate<T, IDX_T>::Process()
{
    CopyAll();
    SyncAll();
    Scatter();
}

} // namespace NsScatterUpdate
#endif // __SCATTER_UPDATE_H__
