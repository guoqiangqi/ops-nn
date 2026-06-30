/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_add_simd_sort.h
 * \brief inplace_index_add_simd_sort
 */
#ifndef ASCENDC_INPLACE_INDEX_ADD_SIMD_SORT_H_
#define ASCENDC_INPLACE_INDEX_ADD_SIMD_SORT_H_

#include "inplace_index_add_common.h"

constexpr int64_t INDICES_SORT_THRESHOLD = 128;

namespace InplaceIndexAdd {
using namespace AscendC;

template <typename VAR_T, typename IDX_T, bool IS_CONTIGUOUS, uint32_t CAST_MODE>
class InplaceIndexAddSimdSort : InplaceIndexAddBase<VAR_T, IDX_T, CAST_MODE> {
public:
    using CAST_T = typename InplaceIndexAddBase<VAR_T, IDX_T, CAST_MODE>::CAST_T;
    __aicore__ inline InplaceIndexAddSimdSort(const InplaceIndexAddSimdSortTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR alpha, GM_ADDR workspace);
    __aicore__ inline void HandleAlpha(LocalTensor<VAR_T> dtsLocal, LocalTensor<VAR_T> updatesLocal, VAR_T alphaValue, int64_t dataCount);

    __aicore__ inline void ProcessPreSmallIndices(int64_t preOfset, int64_t colIdx, int64_t preLen, int64_t colLen);
    __aicore__ inline void ComputeSumAndCopyOutSlitPre(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyInAndCopyOutSlitPre(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void ProcessPre();

    __aicore__ inline void CopyIndiceIn(int64_t rowIdx, int64_t rowLen);
    __aicore__ inline void ComputeSumAndCopyOutSlitAfter(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyInAndCopyOutSlitAfter(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void ProcessAfter();

    __aicore__ inline void ComputeSumAndCopyOutSlitIndices(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyInAndCopyOutSlitIndices(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void ProcessIndices();
    __aicore__ inline void Process();

    __aicore__ inline void ComputeSumAndCopyOutSingleRow(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyInAndCopyOutSingleRow(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);

private:
    GlobalTensor<VAR_T> var_;
    GlobalTensor<IDX_T> indices_;
    GlobalTensor<VAR_T> updates_;
    GlobalTensor<VAR_T> alpha_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> indicesQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> updatesQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> updatesCastQue_;
    TBuf<QuePosition::VECCALC> maxScoreBuf_;

    TPipe& pipe_;
    const InplaceIndexAddSimdSortTilingData& tilingData_;
    
    int64_t curPreAxisCount_{0};
    VAR_T alphaValue_{1};
    float maxScore_ = static_cast<float>(0);
};

#include "inplace_index_add_simd_sort_impl.h"
}  // namespace InplaceIndexAdd

#endif