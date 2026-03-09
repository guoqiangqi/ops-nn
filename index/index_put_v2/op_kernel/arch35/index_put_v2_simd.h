/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_put_v2_simd.h
 * \brief
 */

#ifndef INDEX_PUT_V2_SIMD
#define INDEX_PUT_V2_SIMD

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace IndexPutV2Simd {
using namespace AscendC;

template<typename TX, typename TIDX, bool ACCUMULATE>
class IndexPutV2Simd {
public:
    __aicore__ inline IndexPutV2Simd(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR count, GM_ADDR y, GM_ADDR mask, GM_ADDR shapeOut, GM_ADDR workspace,
        const IndexPutV2SimdTilingData* __restrict tilingData, TPipe* pipe);
    __aicore__ inline void Process();
    __aicore__ inline void CopyOut();
    __aicore__ inline void CopyInIndices();
    __aicore__ inline void HandleIndices();
    __aicore__ inline void CopyInValue();

private:
    TPipe* pipe_;
    GlobalTensor<> inputGM_;
    GlobalTensor<> indicesGM_;
    GlobalTensor<> valueGM_;
    GlobalTensor<> outputGM_;   // 是否复写到输入

    TQueBind<TPosition::GM, TPosition::VECIN, DOUBLE_BUFFER> indicesQue; // 这里还得改成TQueBind
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> valueQue;
    TBuf<QuePosition::VECCALC> linearIndexBuf;
    const IndexPutV2SimdTilingData* tiling_;

};


__aicore__ inline void IndexPutV2Simd::Init(
    GM_ADDR x, GM_ADDR count, GM_ADDR y, GM_ADDR mask, GM_ADDR shapeOut, GM_ADDR workspace,
    const IndexPutV2SimdTilingData* __restrict tilingData, TPipe* pipe)
{

}

__aicore__ inline void IndexPutV2Simd::CopyOut()
{

}

__aicore__ inline void IndexPutV2Simd::CopyInIndices()
{

}

__aicore__ inline void IndexPutV2Simd::CopyInValue()
{

}


__aicore__ inline void IndexPutV2Simd::Process()
{

}

__aicore__ inline void IndexPutV2Simd::HandleIndices()
{

}

} // namespace IndexPutV2Simd

#endif // INDEX_PUT_V2_SIMD
