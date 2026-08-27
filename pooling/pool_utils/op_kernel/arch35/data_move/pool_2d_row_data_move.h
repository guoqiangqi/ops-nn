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
 * \file pool_2d_row_data_move.h
 * \brief AvgPool/MaxPoolV3 二维池化 big kernel 共用的按行输入搬入接口，区分单行与多行搬入。
 */

#ifndef POOL_UTILS_ARCH35_DATA_MOVE_POOL_2D_ROW_DATA_MOVE_H_
#define POOL_UTILS_ARCH35_DATA_MOVE_POOL_2D_ROW_DATA_MOVE_H_

#include <cstdint>

#include "kernel_operator.h"

namespace PoolUtils {
namespace DataMove {

template <typename T>
__aicore__ inline void CopyInSingleRow(AscendC::TQue<AscendC::QuePosition::VECIN, 2>& inputQue,
                                       const AscendC::GlobalTensor<T>& xGm, int64_t offset, int64_t blockLen)
{
    AscendC::LocalTensor<T> xLocal = inputQue.AllocTensor<T>();

    AscendC::DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;

    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = blockLen * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, xGm[offset], extParams, padExtParams);
    inputQue.EnQue(xLocal);
}

namespace BigKernel {

template <typename T>
__aicore__ inline void CopyInMultiRows(AscendC::TQue<AscendC::QuePosition::VECIN, 2>& inputQue,
                                       const AscendC::GlobalTensor<T>& xGm, int64_t offset, int64_t blockLen,
                                       int64_t blockCount, int64_t wInDim)
{
    AscendC::LocalTensor<T> xLocal = inputQue.AllocTensor<T>();

    AscendC::DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;

    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = blockCount;
    extParams.blockLen = blockLen * sizeof(T);
    extParams.srcStride = (wInDim - blockLen) * sizeof(T);
    extParams.dstStride = 0;
    AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(xLocal, xGm[offset], extParams, padExtParams);
    inputQue.EnQue(xLocal);
}

} // namespace BigKernel

} // namespace DataMove
} // namespace PoolUtils

#endif // POOL_UTILS_ARCH35_DATA_MOVE_POOL_2D_ROW_DATA_MOVE_H_
