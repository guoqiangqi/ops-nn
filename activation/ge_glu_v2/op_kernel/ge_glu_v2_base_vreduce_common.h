/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Shared member definitions; include inside namespace GeGluV2 after GeGluV2Base is declared.
#ifndef GE_GLU_V2_BASE_VREDUCE_COMMON_H
#define GE_GLU_V2_BASE_VREDUCE_COMMON_H

template <typename T>
__aicore__ inline void GeGluV2Base<T>::CopyInXVreduce(const int64_t& index, const int64_t& blockCount,
                                                      LocalTensor<T>& ubX)
{
    int64_t one_process_total_num = blockCount * m_tilingData.splitSize * 2;
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    intriParams.blockLen = one_process_total_num * sizeof(T);
    DataCopyPadParams intriPadParams;
    intriPadParams.isPad = false;
    DataCopyPad(ubX, xGm[gmXOffset + index * one_process_in_stride], intriParams, intriPadParams);
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::ComputeFp16VReduce(LocalTensor<half>& ubX1, LocalTensor<half>& ubX2,
                                                          LocalTensor<half>& ubX, const int64_t& ub_num)
{
    // do computeVreduce
    uint64_t rsvdCnt = 0;
    uint64_t total_vreduce_num = ub_num * 2;
    uint16_t repeat = (total_vreduce_num + 127) / 128;
    GatherMask(ubX1, ubX, vreduce_srcPattern_x1, false, 0, {1, repeat, 8, 0}, rsvdCnt);
    GatherMask(ubX2, ubX, vreduce_srcPattern_x2, false, 0, {1, repeat, 8, 0}, rsvdCnt);
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::ComputeFp32VReduce(LocalTensor<float>& ubX1, LocalTensor<float>& ubX2,
                                                          LocalTensor<float>& ubX, const int64_t& ub_num)
{
    // do computeVreduce
    uint64_t rsvdCnt = 0;
    uint64_t total_vreduce_num = ub_num * 2;
    uint16_t repeat = (total_vreduce_num + 63) / 64;
    GatherMask(ubX1, ubX, vreduce_srcPattern_x1, false, 0, {1, repeat, 8, 0}, rsvdCnt);
    GatherMask(ubX2, ubX, vreduce_srcPattern_x2, false, 0, {1, repeat, 8, 0}, rsvdCnt);
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::CopyOutMulVreduce(const int64_t& index, const int64_t& ub_num,
                                                         LocalTensor<T>& outLocal)
{
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    intriParams.blockLen = ub_num * sizeof(T);
    DataCopyPad(yMulGm[gmDYOffset + index * one_process_out_stride], outLocal, intriParams);
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::CopyOutGeluVreduce(const int64_t& index, const int64_t& ub_num,
                                                          LocalTensor<T>& outLocal)
{
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    intriParams.blockLen = ub_num * sizeof(T);
    DataCopyPad(yGeluGm[gmDYOffset + index * one_process_out_stride], outLocal, intriParams);
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::ParseTilingData(const GeGluV2TilingData* tilingData,
                                                       GeGluV2TilingData& m_tilingData)
{
    m_tilingData.group = tilingData->group;
    m_tilingData.loopNum = tilingData->loopNum;
    m_tilingData.tailLoopNum = tilingData->tailLoopNum;
    m_tilingData.nLastTailGroup = tilingData->nLastTailGroup;
    m_tilingData.lastTailGroup = tilingData->lastTailGroup;
    m_tilingData.splitSize = tilingData->splitSize;
    m_tilingData.realCoreNum = tilingData->realCoreNum;
    m_tilingData.numPerCore = tilingData->numPerCore;
    m_tilingData.blockSize = tilingData->blockSize;
    m_tilingData.tilingKey = tilingData->tilingKey;
    m_tilingData.activateLeft = tilingData->activateLeft;
    m_tilingData.ny = tilingData->ny;
    m_tilingData.approximate = tilingData->approximate;
}
#endif // GE_GLU_V2_BASE_VREDUCE_COMMON_H
