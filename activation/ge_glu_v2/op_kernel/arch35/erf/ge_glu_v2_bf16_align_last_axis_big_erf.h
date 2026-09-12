/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GeGluV2_BFLOAT16_LAST_BIG_ERF_H
#define GeGluV2_BFLOAT16_LAST_BIG_ERF_H

#include "../ge_glu_v2_base.h"

namespace GeGluV2 {
using namespace AscendC;

template <typename T>
class GeGluV2Bf16AlignLastAxisBigErf : public GeGluV2Base<T> {
public:
    __aicore__ inline GeGluV2Bf16AlignLastAxisBigErf(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR gelu, GM_ADDR workspace,
                                const GeGluV2TilingData* tilingData);
    __aicore__ inline void Process();

    constexpr static int32_t bufferNum = 2;
    constexpr static int64_t bufferSize = 4880;

private:
    __aicore__ inline void CopyInX(const int64_t& idx_x, const int64_t& idx_y, const int64_t& length);
    __aicore__ inline void ComputeGeluAndMul(const int64_t& ub_num);
    __aicore__ inline void CopyOutGelu(const int64_t& idx_x, const int64_t& idx_y, const int64_t& length);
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
    TBuf<QuePosition::VECCALC> resultTempBuf3;
    TBuf<QuePosition::VECCALC> resultTempBuf4;
};

template <typename T>
__aicore__ inline void GeGluV2Bf16AlignLastAxisBigErf<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR gelu, GM_ADDR workspace,
                                                               const GeGluV2TilingData* tilingData)
{
    this->BaseInit(x, y, gelu, tilingData, true);
    pipe.InitBuffer(inQueueX1, bufferNum, bufferSize * sizeof(T));
    pipe.InitBuffer(inQueueX2, bufferNum, bufferSize * sizeof(T));
    pipe.InitBuffer(outQueueGelu, bufferNum, bufferSize * sizeof(T));
    pipe.InitBuffer(outQueueMul, bufferNum, bufferSize * sizeof(T));

    pipe.InitBuffer(resultTempBuf1, bufferSize * sizeof(float));
    pipe.InitBuffer(resultTempBuf2, bufferSize * sizeof(float));
    pipe.InitBuffer(resultTempBuf3, bufferSize * sizeof(float));
    pipe.InitBuffer(resultTempBuf4, bufferSize * sizeof(float));
}

template <typename T>
__aicore__ inline void GeGluV2Bf16AlignLastAxisBigErf<T>::Process()
{
    if (this->blockIdx >= this->m_tilingData.realCoreNum) {
        return;
    }

    ProcessPerCore();
}

template <typename T>
__aicore__ inline void GeGluV2Bf16AlignLastAxisBigErf<T>::ProcessPerCore()
{
    // process core
    int64_t actualLoopNum_bf16_big_erf_a35 = (this->m_tilingData.loopNum + this->m_tilingData.realCoreNum - 1) /
                                             this->m_tilingData.realCoreNum;
    int64_t tailLoopIdx_bf16_big_erf_a35 = this->m_tilingData.loopNum % this->m_tilingData.realCoreNum;

    for (int64_t idx_bf16_big_erf_a35 = 0; idx_bf16_big_erf_a35 < actualLoopNum_bf16_big_erf_a35;
         idx_bf16_big_erf_a35++) {
        if (tailLoopIdx_bf16_big_erf_a35 != 0 && idx_bf16_big_erf_a35 == actualLoopNum_bf16_big_erf_a35 - 1) {
            if (this->blockIdx >= tailLoopIdx_bf16_big_erf_a35) {
                return;
            }
        }
        int64_t tileIdx_bf16_big_erf_a35 = this->m_tilingData.realCoreNum * idx_bf16_big_erf_a35 + this->blockIdx;
        int64_t idx_x_bf16_big_erf_a35 = 0;
        int64_t idx_y_bf16_big_erf_a35 = 0;
        int64_t length_bf16_big_erf_a35 = 0;
        if (this->m_tilingData.tailLoopNum != 0) {
            idx_x_bf16_big_erf_a35 = tileIdx_bf16_big_erf_a35 / (this->m_tilingData.group + 1);
            idx_y_bf16_big_erf_a35 = tileIdx_bf16_big_erf_a35 % (this->m_tilingData.group + 1);
            length_bf16_big_erf_a35 = idx_y_bf16_big_erf_a35 == this->m_tilingData.group ?
                                          this->m_tilingData.tailLoopNum :
                                          this->m_tilingData.splitSize;
        } else {
            idx_x_bf16_big_erf_a35 = tileIdx_bf16_big_erf_a35 / this->m_tilingData.group;
            idx_y_bf16_big_erf_a35 = tileIdx_bf16_big_erf_a35 % this->m_tilingData.group;
            length_bf16_big_erf_a35 = this->m_tilingData.splitSize;
        }

        CopyInX(idx_x_bf16_big_erf_a35, idx_y_bf16_big_erf_a35, length_bf16_big_erf_a35);
        ComputeGeluAndMul(length_bf16_big_erf_a35);
        CopyOutGelu(idx_x_bf16_big_erf_a35, idx_y_bf16_big_erf_a35, length_bf16_big_erf_a35);
        CopyOutMul(idx_x_bf16_big_erf_a35, idx_y_bf16_big_erf_a35, length_bf16_big_erf_a35);
    }
}

template <typename T>
__aicore__ inline void GeGluV2Bf16AlignLastAxisBigErf<T>::CopyInX(const int64_t& idx_x, const int64_t& idx_y,
                                                                  const int64_t& length)
{
    LocalTensor<T> ubX1_bf16_big_erf_a35 = inQueueX1.AllocTensor<T>();
    LocalTensor<T> ubX2_bf16_big_erf_a35 = inQueueX2.AllocTensor<T>();
    this->CopyInXAlignLastBig(idx_x, idx_y, length, ubX1_bf16_big_erf_a35, ubX2_bf16_big_erf_a35);

    inQueueX1.EnQue(ubX1_bf16_big_erf_a35);
    inQueueX2.EnQue(ubX2_bf16_big_erf_a35);
}

template <typename T>
__aicore__ inline void GeGluV2Bf16AlignLastAxisBigErf<T>::ComputeGeluAndMul(const int64_t& ub_num)
{
    LocalTensor<T> ubX2_bf16_big_erf_a35 = inQueueX2.DeQue<T>();
    LocalTensor<float> ubx_fp32_bf16_big_erf_a35 = resultTempBuf2.Get<float>();
    Cast(ubx_fp32_bf16_big_erf_a35, ubX2_bf16_big_erf_a35, RoundMode::CAST_NONE, ub_num);
    inQueueX2.FreeTensor(ubX2_bf16_big_erf_a35);

    // after cast to fp32 , input buffer release, to use as tmp buffer wihle do geluv2 compute.
    LocalTensor<float> tmp_buf1_bf16_big_erf_a35 = resultTempBuf3.Get<float>();
    LocalTensor<float> tmp_buf2_bf16_big_erf_a35 = resultTempBuf4.Get<float>();
    LocalTensor<float> gelu_result_bf16_big_erf_a35 = resultTempBuf1.Get<float>();
    this->ComputeGeluErf(gelu_result_bf16_big_erf_a35, outQueueGelu, ubx_fp32_bf16_big_erf_a35,
                         tmp_buf1_bf16_big_erf_a35, tmp_buf2_bf16_big_erf_a35, ub_num);

    LocalTensor<T> gelu_out_bf16_big_erf_a35 = outQueueGelu.AllocTensor<T>();
    Cast(gelu_out_bf16_big_erf_a35, gelu_result_bf16_big_erf_a35, RoundMode::CAST_RINT, ub_num);
    outQueueGelu.EnQue(gelu_out_bf16_big_erf_a35);

    LocalTensor<T> ubX1_bf16_big_erf_a35 = inQueueX1.DeQue<T>();
    Cast(ubx_fp32_bf16_big_erf_a35, ubX1_bf16_big_erf_a35, RoundMode::CAST_NONE, ub_num);
    inQueueX1.FreeTensor(ubX1_bf16_big_erf_a35);

    Mul(ubx_fp32_bf16_big_erf_a35, ubx_fp32_bf16_big_erf_a35, gelu_result_bf16_big_erf_a35, ub_num);

    LocalTensor<T> mul_out_bf16_big_erf_a35 = outQueueMul.AllocTensor<T>();
    Cast(mul_out_bf16_big_erf_a35, ubx_fp32_bf16_big_erf_a35, RoundMode::CAST_RINT, ub_num);
    outQueueMul.EnQue(mul_out_bf16_big_erf_a35);
}

template <typename T>
__aicore__ inline void GeGluV2Bf16AlignLastAxisBigErf<T>::CopyOutGelu(const int64_t& idx_x, const int64_t& idx_y,
                                                                      const int64_t& length)
{
    LocalTensor<T> outLocalGelu_bf16_big_erf_a35 = outQueueGelu.DeQue<T>();
    this->CopyOutGeluBaseLastBig(idx_x, idx_y, length, outLocalGelu_bf16_big_erf_a35);
    outQueueGelu.FreeTensor(outLocalGelu_bf16_big_erf_a35);
}

template <typename T>
__aicore__ inline void GeGluV2Bf16AlignLastAxisBigErf<T>::CopyOutMul(const int64_t& idx_x, const int64_t& idx_y,
                                                                     const int64_t& length)
{
    LocalTensor<T> outLocalMul_bf16_big_erf_a35 = outQueueMul.DeQue<T>();
    this->CopyOutMulBaseLastBig(idx_x, idx_y, length, outLocalMul_bf16_big_erf_a35);
    outQueueMul.FreeTensor(outLocalMul_bf16_big_erf_a35);
}
} // namespace GeGluV2
#endif // GeGluV2_BFLOAT16_LAST_BIG_ERF_H
