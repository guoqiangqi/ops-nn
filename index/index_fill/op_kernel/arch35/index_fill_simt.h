/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
/*!
 * \file index_fill_simt.h
 * \brief
 */

#ifndef CANN_INDEX_FILL_SIMT_H
#define CANN_INDEX_FILL_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace IndexFillNS {
using namespace AscendC;
constexpr uint32_t THREAD_NUM = 512;
constexpr int64_t DB_BUFFER = 2;

template <typename T, typename INDEX_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtCompute(__gm__ T* y, __gm__ INDEX_TYPE* indices, T value, __ubuf__ IndexFillSimtTilingData* tilingData);

template <typename T, typename INDEX_TYPE>
class IndexFillSimtImpl {
public:
    __aicore__ inline IndexFillSimtImpl(TPipe *pipe, const IndexFillSimtTilingData* __restrict tilingData): pipe_(pipe), tilingData_(tilingData), blockIdx_(GetBlockIdx()), blockNum_(GetBlockNum()) {
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR value);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyTensor();
    __aicore__ inline void CopyIn(int64_t offset, int64_t dataLen);
    __aicore__ inline void CopyOut(int64_t offset, int64_t dataLen);

private:
    TPipe *pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DB_BUFFER> dataQueue_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<T> yGm_;
    AscendC::GlobalTensor<T> valueGm_;
    AscendC::GlobalTensor<INDEX_TYPE> indices_;
    const IndexFillSimtTilingData* tilingData_;
    uint32_t blockIdx_ = 0;
    int64_t offset_ = 0;
    uint32_t blockNum_ = 0;
    T fillValue;
};

template <typename T, typename INDEX_TYPE>
__aicore__ inline void IndexFillSimtImpl<T, INDEX_TYPE>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR value)
{
    if (blockIdx_ < tilingData_->front_core_num) {
        offset_ = blockIdx_ * (tilingData_->loops_per_front_core) * tilingData_->block_size;
    } else {
        offset_ = (tilingData_->front_core_num * tilingData_->loops_per_front_core * tilingData_->block_size) + ((blockIdx_ - tilingData_->front_core_num) * tilingData_->loops_per_tail_core * tilingData_->block_size);
    }

    xGm_.SetGlobalBuffer((__gm__ T*)(x) + offset_);
    yGm_.SetGlobalBuffer((__gm__ T*)(y) + offset_);
    valueGm_.SetGlobalBuffer((__gm__ T*)(value));
    indices_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(indices));
    fillValue = valueGm_.GetValue(0);
}

template <typename T, typename INDEX_TYPE>
__aicore__ inline void IndexFillSimtImpl<T, INDEX_TYPE>::CopyIn(int64_t offset, int64_t dataLen)
{
  DataCopyExtParams inParams = {
    static_cast<uint16_t>(1),
    static_cast<uint32_t>(dataLen * sizeof(T)),
    static_cast<uint32_t>(0),
    static_cast<uint32_t>(0),
    static_cast<uint32_t>(0)
  };
  DataCopyPadExtParams<T> padParams = { false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0) };
  LocalTensor<T> xLocal = dataQueue_.AllocTensor<T>();
  DataCopyPad(xLocal, xGm_[offset], inParams, padParams);
  dataQueue_.EnQue(xLocal);
}

template <typename T, typename INDEX_TYPE>
__aicore__ inline void IndexFillSimtImpl<T, INDEX_TYPE>::CopyOut(int64_t offset, int64_t dataLen)
{
  DataCopyExtParams outParams = {
    static_cast<uint16_t>(1),
    static_cast<uint32_t>(dataLen * sizeof(T)),
    static_cast<uint32_t>(0),
    static_cast<uint32_t>(0),
    static_cast<uint32_t>(0)
  };
  LocalTensor<T> yLocal = dataQueue_.DeQue<T>();
  DataCopyPad(yGm_[offset], yLocal, outParams);
  dataQueue_.FreeTensor(yLocal);
}

template <typename T, typename INDEX_TYPE>
__aicore__ inline void IndexFillSimtImpl<T, INDEX_TYPE>::CopyTensor()
{
    int64_t loopSize = blockIdx_ < tilingData_->front_core_num ? tilingData_->loops_per_front_core : tilingData_->loops_per_tail_core;
    int64_t offset = 0;
    for (int64_t idx = 0; idx < loopSize - 1; idx++) {
        offset = idx * tilingData_->block_size;
        CopyIn(offset, tilingData_->block_size);
        CopyOut(offset, tilingData_->block_size);
    }

    // 尾块搬运
    offset = (loopSize - 1) * tilingData_->block_size;
    int64_t dataLen = tilingData_->block_size;
    if (blockIdx_ == blockNum_ - 1) {
        dataLen = tilingData_->tail_block_size;
    }
    CopyIn(offset, dataLen);
    CopyOut(offset, dataLen);
}

template <typename T, typename INDEX_TYPE>
__aicore__ inline void IndexFillSimtImpl<T, INDEX_TYPE>::Process()
{
    // 将x复制搬运到y上
    CopyTensor();

    // 同步等待
    SyncAll();

    // 执行index_fill核心逻辑
    AscendC::Simt::VF_CALL<IndexFillSimtCompute<T>>(AscendC::Simt::Dim3{THREAD_NUM}, (__gm__ T*)yGm_.GetPhyAddr(),
        (__gm__ INDEX_TYPE*)indices_.GetPhyAddr(), fillValue,
        (__ubuf__ IndexFillSimtTilingData*)(tilingData_->GetPhyAddr()));
}

template <typename T, typename INDEX_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtCompute(__gm__ T* y, __gm__ INDEX_TYPE* indices, T value, __ubuf__ IndexFillSimtTilingData* tilingData)
{
    int32_t threadIdx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetBlockNum() * Simt::GetThreadNum();
    int64_t totalNum = tilingData->indices_num * tilingData->p * tilingData->q;
    for (int32_t i = threadIdx; i < totalNum; i += threadNum) {
        int32_t sliceId = i / (tilingData->p * tilingData->q);
        int32_t innerId = i % (tilingData->p * tilingData->q);
        int32_t nIdx = indices[sliceId];
        int32_t pIdx = innerId / tilingData->q;
        int32_t qOffset =  innerId % tilingData->q;
        int32_t offset = pIdx * tilingData->n * tilingData->q + nIdx * tilingData->q + qOffset;
        y[offset] = value;
    }
}

} // namespace IndexFillNS

#endif // CANN_INDEX_FILL_SIMT_H