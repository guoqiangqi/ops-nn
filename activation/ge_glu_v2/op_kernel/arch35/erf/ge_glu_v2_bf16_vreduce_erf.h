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
 * \file ge_glu_v2_bf16_vreduce_erf.h
 * \brief
 */

#ifndef GeGluV2_BFLOAT16_VREDUCE_ERF_H
#define GeGluV2_BFLOAT16_VREDUCE_ERF_H

#include "../ge_glu_v2_base.h"

namespace GeGluV2 {
using namespace AscendC;

template <typename T>
class GeGluV2Bf16VReduceErf : public GeGluV2Base<T> {
public:
    __aicore__ inline GeGluV2Bf16VReduceErf(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR gelu, GM_ADDR workspace,
                                const GeGluV2TilingData* tilingData);
    __aicore__ inline void Process();

    constexpr static int32_t bufferNum = 2;
    constexpr static int64_t bufferSize = 4880;

private:
    __aicore__ inline void CopyInX(const int64_t& index, const int64_t& blockCount);
    __aicore__ inline void ComputeGeluAndMul(const int64_t& ub_num);
    __aicore__ inline void CopyOutGelu(const int64_t& index, const int64_t& ub_num, const int64_t& group);
    __aicore__ inline void CopyOutMul(const int64_t& index, const int64_t& ub_num, const int64_t& group);
    __aicore__ inline void ProcessPerCore();
    __aicore__ inline void ProcessLastCore();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, bufferNum> inQueueX;
    TQue<QuePosition::VECOUT, bufferNum> outQueueGelu;
    TQue<QuePosition::VECOUT, bufferNum> outQueueMul;

    TBuf<QuePosition::VECCALC> resultTempBuf1;
    TBuf<QuePosition::VECCALC> resultTempBuf2;
    TBuf<QuePosition::VECCALC> resultTempBuf3;
    TBuf<QuePosition::VECCALC> resultTempBuf4;
};

template <typename T>
__aicore__ inline void GeGluV2Bf16VReduceErf<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR gelu, GM_ADDR workspace,
                                                      const GeGluV2TilingData* tilingData)
{
    this->BaseInit(x, y, gelu, tilingData, false, true);
    pipe.InitBuffer(inQueueX, bufferNum, 2 * bufferSize * sizeof(T));
    pipe.InitBuffer(outQueueGelu, bufferNum, bufferSize * sizeof(T));
    pipe.InitBuffer(outQueueMul, bufferNum, bufferSize * sizeof(T));

    pipe.InitBuffer(resultTempBuf1, 2 * bufferSize * sizeof(float));
    pipe.InitBuffer(resultTempBuf2, bufferSize * sizeof(float));
    pipe.InitBuffer(resultTempBuf3, bufferSize * sizeof(float));
    pipe.InitBuffer(resultTempBuf4, bufferSize * sizeof(float));
}

template <typename T>
__aicore__ inline void GeGluV2Bf16VReduceErf<T>::Process()
{
    if (this->blockIdx >= this->m_tilingData.realCoreNum) {
        return;
    }

    if (this->isLastCore) { // process last core
        ProcessLastCore();
    } else {
        ProcessPerCore();
    }
}

template <typename T>
__aicore__ inline void GeGluV2Bf16VReduceErf<T>::ProcessPerCore()
{
    // process core
    for (int64_t idx_bf16_vreduce_erf_a35 = 0; idx_bf16_vreduce_erf_a35 < this->m_tilingData.loopNum;
         idx_bf16_vreduce_erf_a35++) {
        CopyInX(idx_bf16_vreduce_erf_a35, this->m_tilingData.group);
        ComputeGeluAndMul(this->group_ub_num);
        CopyOutGelu(idx_bf16_vreduce_erf_a35, this->group_ub_num, this->m_tilingData.group);
        CopyOutMul(idx_bf16_vreduce_erf_a35, this->group_ub_num, this->m_tilingData.group);
    }

    if (this->m_tilingData.nLastTailGroup > 0) {
        CopyInX(this->m_tilingData.loopNum, this->m_tilingData.nLastTailGroup);
        ComputeGeluAndMul(this->nlast_tail_ub_num);
        CopyOutGelu(this->m_tilingData.loopNum, this->nlast_tail_ub_num, this->m_tilingData.nLastTailGroup);
        CopyOutMul(this->m_tilingData.loopNum, this->nlast_tail_ub_num, this->m_tilingData.nLastTailGroup);
    }
}

template <typename T>
__aicore__ inline void GeGluV2Bf16VReduceErf<T>::ProcessLastCore()
{
    for (int64_t idx_bf16_vreduce_erf_a35_tail = 0; idx_bf16_vreduce_erf_a35_tail < this->m_tilingData.tailLoopNum;
         idx_bf16_vreduce_erf_a35_tail++) {
        CopyInX(idx_bf16_vreduce_erf_a35_tail, this->m_tilingData.group);
        ComputeGeluAndMul(this->group_ub_num);
        CopyOutGelu(idx_bf16_vreduce_erf_a35_tail, this->group_ub_num, this->m_tilingData.group);
        CopyOutMul(idx_bf16_vreduce_erf_a35_tail, this->group_ub_num, this->m_tilingData.group);
    }
    if (this->m_tilingData.lastTailGroup > 0) {
        CopyInX(this->m_tilingData.tailLoopNum, this->m_tilingData.lastTailGroup);
        ComputeGeluAndMul(this->last_tail_ub_num);
        CopyOutGelu(this->m_tilingData.tailLoopNum, this->last_tail_ub_num, this->m_tilingData.lastTailGroup);
        CopyOutMul(this->m_tilingData.tailLoopNum, this->last_tail_ub_num, this->m_tilingData.lastTailGroup);
    }
}

template <typename T>
__aicore__ inline void GeGluV2Bf16VReduceErf<T>::CopyInX(const int64_t& index, const int64_t& blockCount)
{
    LocalTensor<T> ubX_bf16_vreduce_erf_a35 = inQueueX.AllocTensor<T>();
    this->CopyInXVreduce(index, blockCount, ubX_bf16_vreduce_erf_a35);
    inQueueX.EnQue(ubX_bf16_vreduce_erf_a35);
}

template <typename T>
__aicore__ inline void GeGluV2Bf16VReduceErf<T>::ComputeGeluAndMul(const int64_t& ub_num)
{
    LocalTensor<T> ubX_bf16_vreduce_erf_a35 = inQueueX.DeQue<T>();
    LocalTensor<float> ubx1_bf16_vreduce_erf_a35 = resultTempBuf3.Get<float>();
    LocalTensor<float> ubx2_bf16_vreduce_erf_a35 = resultTempBuf4.Get<float>();

    LocalTensor<float> tmp_fp32_1_bf16_vreduce_erf_a35 = resultTempBuf1.Get<float>();
    Cast(tmp_fp32_1_bf16_vreduce_erf_a35, ubX_bf16_vreduce_erf_a35, RoundMode::CAST_NONE, ub_num * 2);
    inQueueX.FreeTensor(ubX_bf16_vreduce_erf_a35);
    this->ComputeFp32VReduce(ubx1_bf16_vreduce_erf_a35, ubx2_bf16_vreduce_erf_a35, tmp_fp32_1_bf16_vreduce_erf_a35,
                             ub_num);

    // after cast to fp32 , input buffer release, to use as tmp buffer wihle do geluv2 compute.
    LocalTensor<float> tmp_fp32_bf16_vreduce_erf_a35 = resultTempBuf2.Get<float>();
    LocalTensor<float> xPow_bf16_vreduce_erf_a35 = tmp_fp32_1_bf16_vreduce_erf_a35[bufferSize];
    this->ComputeGeluErf(tmp_fp32_bf16_vreduce_erf_a35, outQueueGelu, ubx2_bf16_vreduce_erf_a35,
                         tmp_fp32_1_bf16_vreduce_erf_a35, xPow_bf16_vreduce_erf_a35, ub_num);

    LocalTensor<T> gelu_out = outQueueGelu.AllocTensor<T>();
    Cast(gelu_out, tmp_fp32_bf16_vreduce_erf_a35, RoundMode::CAST_RINT, ub_num);
    outQueueGelu.EnQue(gelu_out);

    Mul(ubx1_bf16_vreduce_erf_a35, ubx1_bf16_vreduce_erf_a35, tmp_fp32_bf16_vreduce_erf_a35, ub_num);
    LocalTensor<T> mul_out = outQueueMul.AllocTensor<T>();
    Cast(mul_out, ubx1_bf16_vreduce_erf_a35, RoundMode::CAST_RINT, ub_num);
    outQueueMul.EnQue(mul_out);
}

template <typename T>
__aicore__ inline void GeGluV2Bf16VReduceErf<T>::CopyOutGelu(const int64_t& index, const int64_t& ub_num,
                                                             const int64_t& group)
{
    LocalTensor<T> outLocalGelu_bf16_vreduce_erf_a35 = outQueueGelu.DeQue<T>();
    this->CopyOutGeluVreduce(index, ub_num, outLocalGelu_bf16_vreduce_erf_a35);
    outQueueGelu.FreeTensor(outLocalGelu_bf16_vreduce_erf_a35);
}

template <typename T>
__aicore__ inline void GeGluV2Bf16VReduceErf<T>::CopyOutMul(const int64_t& index, const int64_t& ub_num,
                                                            const int64_t& group)
{
    LocalTensor<T> outLocalMul_bf16_vreduce_erf_a35 = outQueueMul.DeQue<T>();
    this->CopyOutMulVreduce(index, ub_num, outLocalMul_bf16_vreduce_erf_a35);
    outQueueMul.FreeTensor(outLocalMul_bf16_vreduce_erf_a35);
}
} // namespace GeGluV2
#endif // GeGluV2_BFLOAT16_VREDUCE_ERF_H
