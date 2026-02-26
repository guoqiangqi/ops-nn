/**
 • Copyright (c) 2026 Huawei Technologies Co., Ltd.

 • This program is free software, you can redistribute it and/or modify it under the terms and conditions of

 • CANN Open Software License Agreement Version 2.0 (the "License")

 • Please refer to the License for details. You may not use this file except in compliance with the License.

 • THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,

 • INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.

 • See LICENSE in the root of the software repository for the full text of the License.

 */

#ifndef SCATTER_ADD_WITH_SORTED_KERNEL_COMMON_H
#define SCATTER_ADD_WITH_SORTED_KERNEL_COMMON_H

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "scatter_add_with_sorted_struct.h"

namespace ScatterAddWithSorted {
using namespace AscendC;

/* ------------------------- Common constants ------------------------- */
/* 这些常量以前在多个文件里重复定义，导致 codecheck duplicate lines */
constexpr uint32_t kBufferNum     = 2;    // double buffer
constexpr uint32_t kCacheLineSize = 128;  // workspace index区按cacheline对齐
constexpr uint32_t kDouble        = 2;    // workspace: head/tail 两行

namespace KernelUtil {

/* ------------------------- Common tiling init ------------------------- */
/* SIMD 与 Determ(第一阶段) 的 row/col 切分字段初始化高度一致，抽出来 */
__aicore__ inline void InitRowColTiling(const ScatterAddWithSortedSimdTilingData* tiling,
                                       uint32_t blockIdx,
                                       uint32_t& rowCoreIdx,
                                       uint32_t& colCoreIdx,
                                       bool& isStartRowCore,
                                       bool& isEndRowCore,
                                       int64_t& rowGmOffset,
                                       int64_t& colGmOffset,
                                       int64_t& rowUbLoop,
                                       int64_t& colUbLoop,
                                       int64_t& normalLoopRows,
                                       int64_t& tailLoopRows,
                                       int64_t& normalLoopCols,
                                       int64_t& tailLoopCols)
{
    rowCoreIdx = blockIdx / tiling->coreNumInCol;
    colCoreIdx = blockIdx % tiling->coreNumInCol;

    isStartRowCore = (rowCoreIdx == 0);
    isEndRowCore   = (rowCoreIdx == tiling->coreNumInRow - 1);

    rowGmOffset = static_cast<int64_t>(rowCoreIdx) * tiling->normalCoreRowNum;
    colGmOffset = static_cast<int64_t>(colCoreIdx) * tiling->normalCoreColNum;

    rowUbLoop = (rowCoreIdx == tiling->coreNumInRow - 1) ? tiling->tailCoreRowUbLoop
                                                         : tiling->normalCoreRowUbLoop;

    colUbLoop = (colCoreIdx == tiling->coreNumInCol - 1) ? tiling->tailCoreColUbLoop
                                                         : tiling->normalCoreColUbLoop;

    normalLoopRows = (rowCoreIdx == tiling->coreNumInRow - 1) ? tiling->tailCoreNormalLoopRows
                                                              : tiling->normalCoreNormalLoopRows;

    tailLoopRows   = (rowCoreIdx == tiling->coreNumInRow - 1) ? tiling->tailCoreTailLoopRows
                                                              : tiling->normalCoreTailLoopRows;

    normalLoopCols = (colCoreIdx == tiling->coreNumInCol - 1) ? tiling->tailCoreNormalLoopCols
                                                              : tiling->normalCoreNormalLoopCols;

    tailLoopCols   = (colCoreIdx == tiling->coreNumInCol - 1) ? tiling->tailCoreTailLoopCols
                                                              : tiling->normalCoreTailLoopCols;
}

/* ------------------------- Common DMA helpers ------------------------- */
template<typename T>
__aicore__ inline void CopyIn(LocalTensor<T> dstLocal,
                              GlobalTensor<T> srcGm,
                              uint64_t offset,
                              uint32_t nBurst,
                              uint32_t copyLen,
                              uint32_t srcStride = 0,
                              uint32_t dstStride = 0)
{
    DataCopyPadExtParams<T> pad;
    pad.isPad = false;
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    pad.paddingValue = 0;

    DataCopyExtParams ext;
    ext.blockCount = nBurst;
    ext.blockLen   = copyLen * sizeof(T);
    ext.srcStride  = srcStride * sizeof(T);
    ext.dstStride  = dstStride * sizeof(T);

    DataCopyPad(dstLocal, srcGm[offset], ext, pad);
}

template<typename T>
__aicore__ inline void CopyOut(GlobalTensor<T> dstGm,
                               LocalTensor<T> srcLocal,
                               uint64_t offset,
                               uint32_t nBurst,
                               uint32_t copyLen,
                               uint32_t srcStride = 0,
                               uint32_t dstStride = 0)
{
    DataCopyExtParams ext;
    ext.blockCount = nBurst;
    ext.blockLen   = copyLen * sizeof(T);
    ext.srcStride  = srcStride * sizeof(T);
    ext.dstStride  = dstStride * sizeof(T);

    DataCopyPad(dstGm[offset], srcLocal, ext);
}

/* indices/pos 的 CopyIn 和普通 CopyIn 逻辑一样 */
template<typename U>
__aicore__ inline void CopyInIndices(LocalTensor<U> dstLocal,
                                     GlobalTensor<U> srcGm,
                                     uint64_t offset,
                                     uint32_t nBurst,
                                     uint32_t copyLen,
                                     uint32_t srcStride = 0,
                                     uint32_t dstStride = 0)
{
    CopyIn<U>(dstLocal, srcGm, offset, nBurst, copyLen, srcStride, dstStride);
}

/* ------------------------- Common scalar broadcast ------------------------- */
template<typename T>
__aicore__ inline void BroadcastScalar(LocalTensor<T> dstLocal,
                                       GlobalTensor<T> srcGm,
                                       uint32_t count)
{
    T val = srcGm.GetValue(0);
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
    Duplicate(dstLocal, val, count);
}

/* ------------------------- Common sync helpers ------------------------- */
__aicore__ inline void WaitVToMte3()
{
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
}

__aicore__ inline void WaitMte3ToV()
{
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(ev);
    WaitFlag<HardEvent::MTE3_V>(ev);
}

/* 原子写回 + 同步：SIMD 与 Determ 第一阶段中有完全一样的 11 行重复块 */
template<typename T>
__aicore__ inline void AtomicAddCopyOutSync(GlobalTensor<T> dstGm,
                                            LocalTensor<T> srcLocal,
                                            uint64_t dstOffset,
                                            uint32_t copyLen)
{
    WaitVToMte3();
    SetAtomicAdd<T>();
    CopyOut<T>(dstGm, srcLocal, dstOffset, 1, copyLen);
    SetAtomicNone();
    WaitMte3ToV();
}

} // namespace KernelUtil
} // namespace ScatterAddWithSorted

#endif // SCATTER_ADD_WITH_SORTED_KERNEL_COMMON_H