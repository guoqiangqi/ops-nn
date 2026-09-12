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
#ifndef GE_GLU_V2_BASE_COMMON_H
#define GE_GLU_V2_BASE_COMMON_H

template <typename T>
__aicore__ inline void GeGluV2Base<T>::BaseInit(GM_ADDR x, GM_ADDR y, GM_ADDR gelu, const GeGluV2TilingData* tilingData,
                                                bool isLastBig, bool isVreduce)
{
    blockIdx = GetBlockIdx();
    this->ParseTilingData(tilingData, m_tilingData);

    gmXOffset = blockIdx * m_tilingData.numPerCore * m_tilingData.splitSize * 2;
    gmDYOffset = blockIdx * m_tilingData.numPerCore * m_tilingData.splitSize;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    yMulGm.SetGlobalBuffer((__gm__ T*)y);
    yGeluGm.SetGlobalBuffer((__gm__ T*)gelu);

    if (m_tilingData.splitSize % m_tilingData.blockSize == 0 || isVreduce) {
        group_ub_num = m_tilingData.group * m_tilingData.splitSize;
        nlast_tail_ub_num = m_tilingData.nLastTailGroup * this->m_tilingData.splitSize;
        last_tail_ub_num = m_tilingData.lastTailGroup * this->m_tilingData.splitSize;
    } else {
        int64_t splitSizeAlign = (m_tilingData.splitSize + m_tilingData.blockSize - 1) / m_tilingData.blockSize *
                                 m_tilingData.blockSize;
        group_ub_num = m_tilingData.group * splitSizeAlign;
        nlast_tail_ub_num = m_tilingData.nLastTailGroup * splitSizeAlign;
        last_tail_ub_num = m_tilingData.lastTailGroup * splitSizeAlign;
    }

    one_process_in_stride = isLastBig ? m_tilingData.ny * 2 : m_tilingData.group * m_tilingData.splitSize * 2;
    one_process_out_stride = isLastBig ? m_tilingData.ny : m_tilingData.group * m_tilingData.splitSize;

    if (m_tilingData.activateLeft == 1) {
        x1_stride = isLastBig ? m_tilingData.ny : m_tilingData.splitSize;
        vreduce_srcPattern_x1 = ODD;
        vreduce_srcPattern_x2 = EVEN;
    } else {
        x2_stride = isLastBig ? m_tilingData.ny : m_tilingData.splitSize;
    }

    isLastCore = (this->blockIdx == this->m_tilingData.realCoreNum - 1) &&
                 (this->m_tilingData.tailLoopNum != 0 || this->m_tilingData.lastTailGroup != 0);
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::CopyInXAlign(const int64_t& index, const int64_t& group, LocalTensor<T>& ubX1,
                                                    LocalTensor<T>& ubX2)
{
    DataCopyParams intriParams;
    intriParams.blockCount = group;
    intriParams.dstStride = 0;
    if (m_tilingData.splitSize % m_tilingData.blockSize == 0) {
        // align case
        intriParams.blockLen = m_tilingData.splitSize / m_tilingData.blockSize;
        intriParams.srcStride = m_tilingData.splitSize / m_tilingData.blockSize;
        DataCopy(ubX1, xGm[gmXOffset + index * one_process_in_stride + x1_stride], intriParams);
        DataCopy(ubX2, xGm[gmXOffset + index * one_process_in_stride + x2_stride], intriParams);
    } else {
        // not align case
        intriParams.blockLen = m_tilingData.splitSize * sizeof(T);
        intriParams.srcStride = m_tilingData.splitSize * sizeof(T);
        DataCopyPadParams intriPadParams;
        intriPadParams.isPad = true;
        intriPadParams.leftPadding = 0;
        intriPadParams.rightPadding = BLOCK_BYTES / sizeof(T) - m_tilingData.splitSize % m_tilingData.blockSize;
        intriPadParams.paddingValue = 1;
        DataCopyPad(ubX1, xGm[gmXOffset + index * one_process_in_stride + x1_stride], intriParams, intriPadParams);
        DataCopyPad(ubX2, xGm[gmXOffset + index * one_process_in_stride + x2_stride], intriParams, intriPadParams);
    }
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::CopyOutMulBase(const int64_t& index, const int64_t& ub_num, const int64_t& group,
                                                      LocalTensor<T>& outLocal)
{
    if (m_tilingData.splitSize % m_tilingData.blockSize == 0) {
        DataCopy(yMulGm[gmDYOffset + index * one_process_out_stride], outLocal, ub_num);
    } else {
        DataCopyParams intriParams;
        intriParams.blockCount = group;
        intriParams.dstStride = 0;
        intriParams.srcStride = 0;
        intriParams.blockLen = m_tilingData.splitSize * sizeof(T);
        DataCopyPad(yMulGm[gmDYOffset + index * one_process_out_stride], outLocal, intriParams);
    }
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::CopyOutGeluBase(const int64_t& index, const int64_t& ub_num,
                                                       const int64_t& group, LocalTensor<T>& outLocal)
{
    if (m_tilingData.splitSize % m_tilingData.blockSize == 0) {
        DataCopy(yGeluGm[gmDYOffset + index * one_process_out_stride], outLocal, ub_num);
    } else {
        DataCopyParams intriParams;
        intriParams.blockCount = group;
        intriParams.dstStride = 0;
        intriParams.srcStride = 0;
        intriParams.blockLen = m_tilingData.splitSize * sizeof(T);
        DataCopyPad(yGeluGm[gmDYOffset + index * one_process_out_stride], outLocal, intriParams);
    }
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::CopyInXAlignLastBig(const int64_t& idx_x, const int64_t& idx_y,
                                                           const int64_t& length, LocalTensor<T>& ubX1,
                                                           LocalTensor<T>& ubX2)
{
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    intriParams.blockLen = length * sizeof(T);
    DataCopyPadParams intriPadParams;
    intriPadParams.isPad = false;

    int64_t offset_a = idx_x * one_process_in_stride + x1_stride + idx_y * m_tilingData.splitSize;
    int64_t offset_b = idx_x * one_process_in_stride + x2_stride + idx_y * m_tilingData.splitSize;
    DataCopyPad(ubX1, xGm[offset_a], intriParams, intriPadParams);
    DataCopyPad(ubX2, xGm[offset_b], intriParams, intriPadParams);
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::CopyOutMulBaseLastBig(const int64_t& idx_x, const int64_t& idx_y,
                                                             const int64_t& length, LocalTensor<T>& outLocal)
{
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    intriParams.blockLen = length * sizeof(T);

    int64_t offset = idx_x * one_process_out_stride + idx_y * m_tilingData.splitSize;
    DataCopyPad(yMulGm[offset], outLocal, intriParams);
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::CopyOutGeluBaseLastBig(const int64_t& idx_x, const int64_t& idx_y,
                                                              const int64_t& length, LocalTensor<T>& outLocal)
{
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    intriParams.blockLen = length * sizeof(T);

    int64_t offset = idx_x * one_process_out_stride + idx_y * m_tilingData.splitSize;
    DataCopyPad(yGeluGm[offset], outLocal, intriParams);
}

template <typename T>
__aicore__ inline void GeGluV2Base<T>::ComputeGeluBase(LocalTensor<float>& ubx2_fp32, LocalTensor<float>& tmpBuf,
                                                       const int64_t& ub_num)
{
    // compute (2 * np.sqrt(2 / np.pi) * (x + 0.044715 * tf.pow(x, 3)))
    Mul(tmpBuf, ubx2_fp32, ubx2_fp32, ub_num);
    Mul(tmpBuf, ubx2_fp32, tmpBuf, ub_num);
    Muls(tmpBuf, tmpBuf, beta, ub_num);
    Add(tmpBuf, ubx2_fp32, tmpBuf, ub_num);
    Muls(tmpBuf, tmpBuf, alpha, ub_num); // get tan parameter tmpBuf

    // compute x * 0.5 * (1 + tanh(tmpBuf))
    Muls(tmpBuf, tmpBuf, negativeOne, ub_num);
    Exp(tmpBuf, tmpBuf, ub_num);
    Adds(tmpBuf, tmpBuf, scalarOne, ub_num);
    Div(tmpBuf, ubx2_fp32, tmpBuf, ub_num);
}

#endif // GE_GLU_V2_BASE_COMMON_H
