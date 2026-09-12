/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ge_glu_v2_fp16_align_last_axis_big.h
 * \brief
 */
#ifndef GeGluV2_HALF_ALIGN_LAST_AXIS_BIG_H
#define GeGluV2_HALF_ALIGN_LAST_AXIS_BIG_H

#include "../ge_glu_v2_base.h"

namespace GeGluV2 {
using namespace AscendC;

template <typename T>
class GeGluV2Fp16AlignLastAxisBig : public GeGluV2Base<T> {
public:
    __aicore__ inline GeGluV2Fp16AlignLastAxisBig(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR gelu, GM_ADDR workspace,
                                const GeGluV2TilingData* tilingData);
    __aicore__ inline void Process();

    constexpr static int32_t bufferNum = 2;
    constexpr static int64_t bufferSize = 6144;

private:
    __aicore__ inline void CopyInX(const int64_t& idx_x, const int64_t& idx_y, const int64_t& length);
    __aicore__ inline void ComputeGelu(const int64_t& ub_num);
    __aicore__ inline void CopyOutGelu(const int64_t& idx_x, const int64_t& idx_y, const int64_t& length);
    __aicore__ inline void ComputeMul(const int64_t& ub_num);
    __aicore__ inline void CopyOutMul(const int64_t& idx_x, const int64_t& idx_y, const int64_t& length);
    __aicore__ inline void ProcessPerCore();
    __aicore__ inline void ProcessLastCore();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, bufferNum> inQueueX1;
    TQue<QuePosition::VECIN, bufferNum> inQueueX2;
    TQue<QuePosition::VECOUT, bufferNum> outQueueGelu;
    TQue<QuePosition::VECOUT, bufferNum> outQueueMul;

    TBuf<QuePosition::VECCALC> resultTempBuf1;
    TBuf<QuePosition::VECCALC> resultTempBuf2;
};

template <typename T>
__aicore__ inline void GeGluV2Fp16AlignLastAxisBig<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR gelu, GM_ADDR workspace,
                                                            const GeGluV2TilingData* tilingData)
{
    this->BaseInit(x, y, gelu, tilingData, true);
    pipe.InitBuffer(inQueueX1, bufferNum, bufferSize * sizeof(T));
    pipe.InitBuffer(inQueueX2, bufferNum, bufferSize * sizeof(T));
    pipe.InitBuffer(outQueueGelu, 1, bufferSize * sizeof(T));
    pipe.InitBuffer(outQueueMul, 1, bufferSize * sizeof(T));

    pipe.InitBuffer(resultTempBuf1, bufferSize * sizeof(float));
    pipe.InitBuffer(resultTempBuf2, bufferSize * sizeof(float));
}

template <typename T>
__aicore__ inline void GeGluV2Fp16AlignLastAxisBig<T>::Process()
{
    if (this->blockIdx >= this->m_tilingData.realCoreNum) {
        return;
    }

    ProcessPerCore();
}

template <typename T>
__aicore__ inline void GeGluV2Fp16AlignLastAxisBig<T>::ProcessPerCore()
{
    // process core
    int64_t actualLoopNum_fp16_big_tanh = (this->m_tilingData.loopNum + this->m_tilingData.realCoreNum - 1) /
                                          this->m_tilingData.realCoreNum;
    int64_t tailLoopIdx_fp16_big_tanh = this->m_tilingData.loopNum % this->m_tilingData.realCoreNum;

    for (int64_t idx_fp16_big_tanh = 0; idx_fp16_big_tanh < actualLoopNum_fp16_big_tanh; idx_fp16_big_tanh++) {
        if (tailLoopIdx_fp16_big_tanh != 0 && idx_fp16_big_tanh == actualLoopNum_fp16_big_tanh - 1) {
            if (this->blockIdx >= tailLoopIdx_fp16_big_tanh) {
                return;
            }
        }
        int64_t e = this->m_tilingData.realCoreNum * idx_fp16_big_tanh + this->blockIdx;
        int64_t idx_x_fp16_big_tanh = 0;
        int64_t idx_y_fp16_big_tanh = 0;
        int64_t length_fp16_big_tanh = 0;
        if (this->m_tilingData.tailLoopNum != 0) {
            idx_x_fp16_big_tanh = e / (this->m_tilingData.group + 1);
            idx_y_fp16_big_tanh = e % (this->m_tilingData.group + 1);
            length_fp16_big_tanh = idx_y_fp16_big_tanh == this->m_tilingData.group ? this->m_tilingData.tailLoopNum :
                                                                                     this->m_tilingData.splitSize;
        } else {
            idx_x_fp16_big_tanh = e / this->m_tilingData.group;
            idx_y_fp16_big_tanh = e % this->m_tilingData.group;
            length_fp16_big_tanh = this->m_tilingData.splitSize;
        }

        CopyInX(idx_x_fp16_big_tanh, idx_y_fp16_big_tanh, length_fp16_big_tanh);
        ComputeGelu(length_fp16_big_tanh);
        CopyOutGelu(idx_x_fp16_big_tanh, idx_y_fp16_big_tanh, length_fp16_big_tanh);
        ComputeMul(length_fp16_big_tanh);
        CopyOutMul(idx_x_fp16_big_tanh, idx_y_fp16_big_tanh, length_fp16_big_tanh);
    }
}

template <typename T>
__aicore__ inline void GeGluV2Fp16AlignLastAxisBig<T>::CopyInX(const int64_t& idx_x, const int64_t& idx_y,
                                                               const int64_t& length)
{
    LocalTensor<T> ubX1_fp16_big_tanh = inQueueX1.AllocTensor<T>();
    LocalTensor<T> ubX2_fp16_big_tanh = inQueueX2.AllocTensor<T>();
    this->CopyInXAlignLastBig(idx_x, idx_y, length, ubX1_fp16_big_tanh, ubX2_fp16_big_tanh);

    inQueueX1.EnQue(ubX1_fp16_big_tanh);
    inQueueX2.EnQue(ubX2_fp16_big_tanh);
}

template <typename T>
__aicore__ inline void GeGluV2Fp16AlignLastAxisBig<T>::ComputeGelu(const int64_t& ub_num)
{
    LocalTensor<T> ubX2_fp16_big_tanh = inQueueX2.DeQue<T>();
    LocalTensor<float> ubx2_fp32_fp16_big_tanh = resultTempBuf2.Get<float>();
    Cast(ubx2_fp32_fp16_big_tanh, ubX2_fp16_big_tanh, RoundMode::CAST_NONE, ub_num);
    inQueueX2.FreeTensor(ubX2_fp16_big_tanh);

    // after cast to fp32 , input buffer release, to use as tmp buffer wihle do geluv2 compute.
    LocalTensor<float> tmpBuf_fp16_big_tanh = resultTempBuf1.Get<float>();
    this->ComputeGeluBase(ubx2_fp32_fp16_big_tanh, tmpBuf_fp16_big_tanh, ub_num);

    LocalTensor<T> gelu_out_fp16_big_tanh = outQueueGelu.AllocTensor<T>();
    Cast(gelu_out_fp16_big_tanh, tmpBuf_fp16_big_tanh, RoundMode::CAST_RINT, ub_num);
    outQueueGelu.EnQue(gelu_out_fp16_big_tanh);
}

template <typename T>
__aicore__ inline void GeGluV2Fp16AlignLastAxisBig<T>::ComputeMul(const int64_t& ub_num)
{
    LocalTensor<T> ubX1_fp16_big_tanh = inQueueX1.DeQue<T>();
    LocalTensor<T> gelu_out_fp16_big_tanh = outQueueGelu.DeQue<T>();
    LocalTensor<T> mul_out_fp16_big_tanh = outQueueMul.AllocTensor<T>();
    PipeBarrier<PIPE_V>();
    Mul(mul_out_fp16_big_tanh, gelu_out_fp16_big_tanh, ubX1_fp16_big_tanh, ub_num);
    PipeBarrier<PIPE_V>();
    outQueueMul.EnQue(mul_out_fp16_big_tanh);

    outQueueGelu.FreeTensor(gelu_out_fp16_big_tanh);
    inQueueX1.FreeTensor(ubX1_fp16_big_tanh);
}

template <typename T>
__aicore__ inline void GeGluV2Fp16AlignLastAxisBig<T>::CopyOutGelu(const int64_t& idx_x, const int64_t& idx_y,
                                                                   const int64_t& length)
{
    LocalTensor<T> outLocalGelu = outQueueGelu.DeQue<T>();
    this->CopyOutGeluBaseLastBig(idx_x, idx_y, length, outLocalGelu);
    outQueueGelu.EnQue(outLocalGelu);
}

template <typename T>
__aicore__ inline void GeGluV2Fp16AlignLastAxisBig<T>::CopyOutMul(const int64_t& idx_x, const int64_t& idx_y,
                                                                  const int64_t& length)
{
    LocalTensor<T> outLocalMul_fp16_big_tanh = outQueueMul.DeQue<T>();
    this->CopyOutMulBaseLastBig(idx_x, idx_y, length, outLocalMul_fp16_big_tanh);
    outQueueMul.FreeTensor(outLocalMul_fp16_big_tanh);
}
} // namespace GeGluV2
#endif // GeGluV2_HALF_ALIGN_LAST_AXIS_BIG_H
