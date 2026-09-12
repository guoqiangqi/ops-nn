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
 * \file ge_glu_v2_base.h
 * \brief
 */

#ifndef GeGluV2_BASE_H
#define GeGluV2_BASE_H

#include "kernel_operator.h"

namespace GeGluV2 {
using namespace AscendC;

template <typename T>
class GeGluV2Base {
public:
    __aicore__ inline GeGluV2Base(){};
    constexpr static int32_t BLOCK_BYTES = 32;
    constexpr static float negativeOne = -1.0f;
    constexpr static float scalarOne = 1.0;
    constexpr static float scalarZero = 0.0;
    constexpr static float beta = 0.044715;
    constexpr static float alpha = 1.5957691;
    constexpr static uint8_t ODD = 2;
    constexpr static uint8_t EVEN = 1;

    constexpr static float ERF_PARAM1 = -0.3512339572e-8f;
    constexpr static float ERF_PARAM2 = 0.2645266170e-6;
    constexpr static float ERF_PARAM3 = -0.7929488134e-5f;
    constexpr static float ERF_PARAM4 = 0.1106123840e-3;
    constexpr static float ERF_PARAM5 = 0.6518995814e-4;
    constexpr static float ERF_PARAM6 = -0.7266616915e-1f;
    constexpr static float ERF_PARAM7 = -0.1595769883e1f;
    constexpr static float ERF_THRESHOLD = 5.75;

    constexpr static float ERF_SQRT_TWO_REC = 0.70710678118654752440;
    constexpr static float ERF_DOT_FIVE = 0.5;
    constexpr static float ERF_ONE = 1.0;

protected:
    __aicore__ inline void ParseTilingData(const GeGluV2TilingData* tilingData, GeGluV2TilingData& m_tilingData);
    __aicore__ inline void BaseInit(GM_ADDR x, GM_ADDR y, GM_ADDR gelu, const GeGluV2TilingData* tilingData,
                                    bool isLastBig = false, bool isVreudce = false);
    __aicore__ inline void CopyInXAlign(const int64_t& index, const int64_t& blockCount, LocalTensor<T>& ubX1,
                                        LocalTensor<T>& ubX2);
    __aicore__ inline void CopyOutMulBase(const int64_t& index, const int64_t& ub_num, const int64_t& group,
                                          LocalTensor<T>& outLocal);
    __aicore__ inline void CopyOutGeluBase(const int64_t& index, const int64_t& ub_num, const int64_t& group,
                                           LocalTensor<T>& outLocal);
    __aicore__ inline void ComputeGeluBase(LocalTensor<float>& ubx2_fp32, LocalTensor<float>& tmpBuf2,
                                           const int64_t& ub_num);
    template <typename U>
    __aicore__ inline void ComputeGeluErf(LocalTensor<float>& gelu_out, U& computeOutQue, LocalTensor<float>& ubx2_fp32,
                                          LocalTensor<float>& tmpBuf1, LocalTensor<float>& tmpBuf2,
                                          const int64_t length);
    __aicore__ inline void ComputeFp16VReduce(LocalTensor<half>& ubX1, LocalTensor<half>& ubX2, LocalTensor<half>& ubX,
                                              const int64_t& ub_num);
    __aicore__ inline void ComputeFp32VReduce(LocalTensor<float>& ubX1, LocalTensor<float>& ubX2,
                                              LocalTensor<float>& ubX, const int64_t& ub_num);
    __aicore__ inline void CopyInXAlignLastBig(const int64_t& idx_x, const int64_t& idx_y, const int64_t& length,
                                               LocalTensor<T>& ubX1, LocalTensor<T>& ubX2);
    __aicore__ inline void CopyOutMulBaseLastBig(const int64_t& idx_x, const int64_t& idx_y, const int64_t& length,
                                                 LocalTensor<T>& outLocal);
    __aicore__ inline void CopyOutGeluBaseLastBig(const int64_t& idx_x, const int64_t& idx_y, const int64_t& length,
                                                  LocalTensor<T>& outLocal);
    __aicore__ inline void CopyInXVreduce(const int64_t& index, const int64_t& blockCount, LocalTensor<T>& ubX);
    __aicore__ inline void CopyOutGeluVreduce(const int64_t& index, const int64_t& ub_num, LocalTensor<T>& outLocal);
    __aicore__ inline void CopyOutMulVreduce(const int64_t& index, const int64_t& ub_num, LocalTensor<T>& outLocal);

protected:
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGeluGm;
    GlobalTensor<T> yMulGm;
    int32_t blockIdx = 0;
    int64_t gmXOffset = 0;
    int64_t gmDYOffset = 0;
    int64_t group_ub_num = 0;
    int64_t nlast_tail_ub_num = 0;
    int64_t last_tail_ub_num = 0;
    int64_t one_process_out_stride = 0;
    int64_t one_process_in_stride = 0;
    int64_t x1_stride = 0;
    int64_t x2_stride = 0;

    uint8_t vreduce_srcPattern_x1 = EVEN;
    uint8_t vreduce_srcPattern_x2 = ODD;

    bool isLastCore;

    // tiling params
    GeGluV2TilingData m_tilingData;
};

#include "../ge_glu_v2_base_common.h"

template <typename T>
template <typename U>
__aicore__ inline void GeGluV2Base<T>::ComputeGeluErf(LocalTensor<float>& gelu_out, U& computeOutQue,
                                                      LocalTensor<float>& ubx2_fp32, LocalTensor<float>& tmpBuf1,
                                                      LocalTensor<float>& tmpBuf2, const int64_t length)
{
    AscendC::Muls(tmpBuf1, ubx2_fp32, ERF_SQRT_TWO_REC, length);
    static constexpr ErfConfig config = {ErfAlgo::SUBSECTION_POLYNOMIAL_APPROXIMATION};
    AscendC::Erf<float, false, config>(tmpBuf2, tmpBuf1, length);
    AscendC::Adds(tmpBuf1, tmpBuf2, ERF_ONE, length);
    AscendC::Muls(tmpBuf2, tmpBuf1, ERF_DOT_FIVE, length);

    if constexpr (std::is_same<T, float>::value) {
        gelu_out = computeOutQue.template AllocTensor<T>();
    }

    AscendC::Mul(gelu_out, ubx2_fp32, tmpBuf2, length);
}

#include "../ge_glu_v2_base_vreduce_common.h"

} // namespace GeGluV2
#endif // GeGluV2_BASE_H
