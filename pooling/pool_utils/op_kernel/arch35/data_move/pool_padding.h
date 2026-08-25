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
 * \file pool_padding.h
 * \brief Common padding functions for pool operators
 */
#ifndef POOL_PADDING_H_
#define POOL_PADDING_H_

#include "kernel_operator.h"

namespace PoolCommon {

using namespace AscendC;

/*!
 * \brief Padding layout parameters
 */
struct PaddingParams {
    int64_t padLength;
    int64_t dataLength;
    int64_t wordLength;
    int64_t stride;
};

/*!
 * \brief Fill padding area with minValue then copy data into padded buffer
 * \tparam T Element type
 * \param srcUb Source UB tensor
 * \param dstUb Destination UB tensor (must hold padded size)
 * \param params Padding layout
 * \param minValue Fill value for padding region
 * \param totalLength Total element count after padding
 */
template <typename T>
__aicore__ inline void PaddingCommon(LocalTensor<T>& srcUb, LocalTensor<T>& dstUb, const PaddingParams& params,
                                     T minValue, int64_t totalLength)
{
    if (params.padLength != 0) {
        Duplicate<T>(dstUb, minValue, totalLength);
        PipeBarrier<PIPE_V>();
        DataCopy(dstUb[params.padLength * params.stride * params.wordLength], srcUb,
                 params.dataLength * params.stride * params.wordLength);
        PipeBarrier<PIPE_V>();
        DataCopy(srcUb, dstUb, totalLength);
        PipeBarrier<PIPE_V>();
    }
}

/*!
 * \brief PaddingCommon variant with explicit DataCopyParams
 */
template <typename T>
__aicore__ inline void PaddingCommonWithParams(LocalTensor<T>& srcUb, LocalTensor<T>& dstUb,
                                               const PaddingParams& params, T minValue, int64_t totalLength,
                                               const DataCopyParams& copyParams)
{
    if (params.padLength != 0) {
        Duplicate<T>(dstUb, minValue, totalLength);
        PipeBarrier<PIPE_V>();
        DataCopy(dstUb[params.padLength * params.stride * params.wordLength], srcUb, copyParams);
        PipeBarrier<PIPE_V>();
        DataCopy(srcUb, dstUb, totalLength);
        PipeBarrier<PIPE_V>();
    }
}

} // namespace PoolCommon

#endif // POOL_PADDING_H_
