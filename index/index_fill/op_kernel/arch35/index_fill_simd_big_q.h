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
 * \file index_fill_simd_big_q.h
 * \brief
 */

#ifndef INDEX_FILL_SIMD_BIG_Q_H
#define INDEX_FILL_SIMD_BIG_Q_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace IndexFillSimd {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t THREAD_NUM = 512;

template <typename T, typename V>
__aicore__ inline T Cast2Type(V value);

template <typename T, typename INDICES_TYPE, typename V>
class IndexFillSimdImpl {
public:
    __aicore__ inline IndexFillSimdImpl(TPipe *pipe, const IndexFill::IndexFillSimdTilingData* __restrict tilingData): pipe_(pipe), tilingData_(tilingData), blockIdx_(GetBlockIdx()), blockNum_(GetBlockNum()) {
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
    const IndexFill::IndexFillSimdTilingData* tilingData_;
    TQue<QuePosition::VECIN, BUFFER_NUM>  xQue_;
    TBuf<QuePosition::VECCALC> indicesLocalBuf_;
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
__aicore__ inline void IndexFillSimdImpl<T, INDICES_TYPE, V>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR value, GM_ADDR workspace)
{
    x_.SetGlobalBuffer((__gm__ T*)(x));
    y_.SetGlobalBuffer((__gm__ T*)(y));
    value_.SetGlobalBuffer((__gm__ V*)(value));
    indices_.SetGlobalBuffer((__gm__ INDICES_TYPE*)(indices));
    indicesBitMap_.SetGlobalBuffer((__gm__ int8_t*)workspace, tilingData_->n);
    fillValue = Cast2Type<V, T>(value_.GetValue(0));

    pipe_->InitBuffer(xQue_, BUFFER_NUM, tilingData_->xLocalUbSize * sizeof(T));
    pipe_->InitBuffer(indexBuf_, tilingData_->indicesSplitFactor * sizeof(INDICES_TYPE));
}

template <typename T, typename INDICES_TYPE, typename V>
__aicore__ inline void IndexFillSimdImpl<T, INDICES_TYPE, V>::Process()
{
    LocalTensor<T> xLocal = xQue_.AllocTensor<T>();
    LocalTensor<INDICES_TYPE> indicesLocal = indicesLocalBuf_.Get<INDICES_TYPE>();
}

} // namespace IndexFillSimd

#endif // INDEX_FILL_SIMD_BIG_Q_H