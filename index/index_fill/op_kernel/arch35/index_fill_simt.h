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

namespace IndexFillSimt {
using namespace AscendC;
constexpr uint32_t THREAD_NUM = 512;

template <typename INDEX_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void InitIndicesBitMap(__gm__ INDEX_TYPE* indices, __gm__ int8_t* indicesBitMap, uint64_t indicesBitMapLength);

template <typename T, typename INDEX_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtCompute(__gm__ T* x, __gm__ T* y, __gm__ int8_t* indicesBitMap, T value, __ubuf__ IndexFill::IndexFillSimtTilingData* tilingData);

template <typename T, typename INDEX_TYPE>
class IndexFillSimtImpl {
public:
    __aicore__ inline IndexFillSimtImpl(TPipe *pipe, const IndexFill::IndexFillSimtTilingData* __restrict tilingData): pipe_(pipe), tilingData_(tilingData), blockIdx_(GetBlockIdx()), blockNum_(GetBlockNum()) {
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    TPipe *pipe_;
    AscendC::GlobalTensor<T> x_;
    AscendC::GlobalTensor<T> y_;
    AscendC::GlobalTensor<V> value_;
    AscendC::GlobalTensor<INDEX_TYPE> indices_;
    AscendC::GlobalTensor<int8_t> indicesBitMap_;
    const IndexFill::IndexFillSimtTilingData* tilingData_;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 0;
    T fillValue;
};

template <typename T, typename INDEX_TYPE>
__aicore__ inline void IndexFillSimtImpl<T, INDEX_TYPE, V>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR value, GM_ADDR workspace)
{
    x_.SetGlobalBuffer((__gm__ T*)(x));
    y_.SetGlobalBuffer((__gm__ T*)(y));
    value_.SetGlobalBuffer((__gm__ T*)(value));
    indices_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(indices));
    indicesBitMap_.SetGlobalBuffer((__gm__ int8_t*)workspace, tilingData_->n);
    fillValue = value_.GetValue(0);
}

template <typename T, typename INDEX_TYPE, typename V>
__aicore__ inline void IndexFillSimtImpl<T, INDEX_TYPE, V>::Process()
{
    // 初始化索引位图
    AscendC::Simt::VF_CALL<InitIndicesBitMap<T>>(AscendC::Simt::Dim3{THREAD_NUM}, (__gm__ INDEX_TYPE*)indices_.GetPhyAddr(),
        (__gm__ int8_t*)indicesBitMap_.GetPhyAddr(), indicesBitMap_.GetSize());

    // 同步等待
    SyncAll();

    // 执行index_fill核心逻辑
    AscendC::Simt::VF_CALL<IndexFillSimtCompute<T>>(AscendC::Simt::Dim3{THREAD_NUM}, (__gm__ T*)x_.GetPhyAddr(),
        (__gm__ T*)y_.GetPhyAddr(), (__gm__ int8_t*)indicesBitMap_.GetPhyAddr(), fillValue,
        (__ubuf__ IndexFill::IndexFillSimtTilingData*)(tilingData_.GetPhyAddr()));
}

template <typename INDEX_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void InitIndicesBitMap(__gm__ INDEX_TYPE* indices, __gm__ int8_t* indicesBitMap, uint64_t indicesBitMapLength)
{
    int32_t threadIdx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetBlockNum() * Simt::GetThreadNum();
    int32_t nSize = indicesBitMapLength; // 得到n轴维度大小
    // 首先将indicesBitMap中的值初始化为0
    for (int32_t i = threadIdx; i < nSize; i += threadNum) {
        indicesBitMap[i] = 0;
    }

    // 然后针对indices，有针对的对相应的indicesBitMap位置设置为1.
    int indicesLength = sizeof(indices) / sizeof(INDEX_TYPE);
    for (int32_t i = threadIdx; i < indicesLength; i += threadNum) {
        // 得到该线程要处理的indices的索引编号.
        int32_t indicesIdx = (i / threadNum) * threadNum + (i % threadNum);
        int64_t nIdx = static_cast<int64_t>(indices[indicesIdx] < 0 ? (indices[indicesIdx] + nSize) : indices[indicesIdx]);

        // 对于越界值需直接跳过，不处理
        if (nIdx < 0 || nIdx >= nSize) {
            continue;
        }

        indicesBitMap[nIdx] = 1;
    }
}

template <typename T, typename INDEX_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtCompute(__gm__ T* x, __gm__ T* y, __gm__ int8_t* indicesBitMap, T value, __ubuf__ IndexFill::IndexFillSimtTilingData* tilingData)
{
    int32_t threadIdx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetBlockNum() * Simt::GetThreadNum();
    int64_t totalNum = tilingData->p * tilingData->n * tilingData->q;
    for (int32_t i = threadIdx; i < totalNum; i += threadNum) {
        int32_t nIdx = i / (tilingData->p * tilingData->q);
        int32_t innerId = i % (tilingData->p * tilingData->q);
        int32_t pIdx = innerId / tilingData->q;
        int32_t qOffset =  innerId % tilingData->q;
        int32_t offset = pIdx * tilingData->n * tilingData->q + nIdx * tilingData->q + qOffset;
        y[offset] = indicesBitMap[nIdx] == 1 ? value : x[offset];
    }
}

} // namespace IndexFillSimt

#endif // CANN_INDEX_FILL_SIMT_H