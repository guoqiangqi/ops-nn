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

template <typename T, typename V>
__aicore__ inline T Cast2Type(V value);

template <typename INDICES_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void InitIndicesBitMap(__gm__ INDICES_TYPE* indices, uint64_t indicesLength, __gm__ int8_t* indicesBitMap, uint64_t indicesBitMapLength);

template <typename T, typename INDICES_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtCompute(__gm__ T* x, __gm__ T* y, __gm__ int8_t* indicesBitMap, T value, __ubuf__ IndexFill::IndexFillSimtTilingData* tilingData);

template <typename T, typename INDICES_TYPE, typename V>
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
    AscendC::GlobalTensor<INDICES_TYPE> indices_;
    AscendC::GlobalTensor<int8_t> indicesBitMap_;
    const IndexFill::IndexFillSimtTilingData* tilingData_;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 0;
    T fillValue;
};

template <typename T, typename V>
__aicore__ inline T Cast2Type(V value)
{
    if constexpr (IsSameType<V, T>::value) {
        return value;
    } else {
        return static_cast<T>(value);
    }
}

template <typename T, typename INDICES_TYPE, typename V>
__aicore__ inline void IndexFillSimtImpl<T, INDICES_TYPE, V>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR value, GM_ADDR workspace)
{
    x_.SetGlobalBuffer((__gm__ T*)(x));
    y_.SetGlobalBuffer((__gm__ T*)(y));
    value_.SetGlobalBuffer((__gm__ V*)(value));
    indices_.SetGlobalBuffer((__gm__ INDICES_TYPE*)(indices));
    indicesBitMap_.SetGlobalBuffer((__gm__ int8_t*)workspace, tilingData_->n);
    fillValue = Cast2Type<V, T>(value_.GetValue(0));
}

template <typename T, typename INDICES_TYPE, typename V>
__aicore__ inline void IndexFillSimtImpl<T, INDICES_TYPE, V>::Process()
{
    // 初始化索引位图
    AscendC::Simt::VF_CALL<InitIndicesBitMap<T>>(AscendC::Simt::Dim3{THREAD_NUM}, (__gm__ INDICES_TYPE*)indices_.GetPhyAddr(), indices_.GetSize(), 
        (__gm__ int8_t*)indicesBitMap_.GetPhyAddr(), indicesBitMap_.GetSize());

    // 同步等待
    SyncAll();

    // 执行index_fill核心逻辑
    AscendC::Simt::VF_CALL<IndexFillSimtCompute<T>>(AscendC::Simt::Dim3{THREAD_NUM}, (__gm__ T*)x_.GetPhyAddr(),
        (__gm__ T*)y_.GetPhyAddr(), (__gm__ int8_t*)indicesBitMap_.GetPhyAddr(), fillValue,
        (__ubuf__ IndexFill::IndexFillSimtTilingData*)(tilingData_.GetPhyAddr()));
}

template <typename INDICES_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void InitIndicesBitMap(__gm__ INDICES_TYPE* indices, uint64_t indicesLength, __gm__ int8_t* indicesBitMap, uint64_t indicesBitMapLength)
{
    int32_t threadIdx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetBlockNum() * Simt::GetThreadNum();
    int32_t nSize = indicesBitMapLength; // 得到n轴维度大小
    for (int32_t i = threadIdx; i < nSize; i += threadNum) {
        int32_t nIdx = (i / threadNum) * threadNum + (i % threadNum);
        bool isInIndices = false;
        for (uint64_t j = 0; j < indices.length; j++) {
            // 处理索引为负数和索引越界值，对于越界值需直接跳过，不处理
            uint64_t index = static_cast<uint64_t>(indices[j] < 0 ? (indices[j] + nSize) : indices[j]);
            if (nIdx == index) {
                isInIndices = true;
                break;
            }
        }

        indicesBitMap[nIdx] = isInIndices ? 1 : 0;
    }
}

template <typename T, typename INDICES_TYPE>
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