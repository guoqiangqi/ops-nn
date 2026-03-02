/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
/* !
 * \file max_pool3d_grad_with_argmax_simt.h
 * \brief max_pool3d_grad_with_argmax implied by simt
 */

#ifndef MAX_POOL3D_GRAD_WITH_ARGMAX_SIMT_H
#define MAX_POOL3D_GRAD_WITH_ARGMAX_SIMT_H

#include "kernel_operator.h"
#include "../inc/load_store_utils.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "max_pool3d_grad_with_argmax_struct.h"

using namespace AscendC;

namespace MaxPool3DGradWithArgmaxOp {
constexpr static uint32_t THREAD_DIM = 1024;
constexpr static uint32_t TILING_DATA_NUM = 20;
constexpr static uint32_t SIMT_PARAMS_NUM = 32;
constexpr static uint32_t MAGIC_C_IDX = 0;
constexpr static uint32_t MAGIC_D_IDX = 2;
constexpr static uint32_t MAGIC_H_IDX = 4;
constexpr static uint32_t MAGIC_W_IDX = 6;

template <typename VALUE_T, typename INDICES_T, typename OFFSET_T, int64_t CHANNEL_LAST>
class MaxPool3DGradWithArgmaxSimt {
public:
    __aicore__ inline MaxPool3DGradWithArgmaxSimt(TPipe *pipe,
                                                  const MaxPool3DGradWithArgmaxTilingDataV35 *__restrict__ tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR grad, GM_ADDR argmax, GM_ADDR y);
    __aicore__ inline void Process();

private:
    TPipe *pipe_;
    AscendC::GlobalTensor<VALUE_T> x_;
    AscendC::GlobalTensor<VALUE_T> grad_;
    AscendC::GlobalTensor<INDICES_T> argmax_;
    AscendC::GlobalTensor<VALUE_T> y_;
    const MaxPool3DGradWithArgmaxTilingDataV35 *tilingData_;
    TBuf<TPosition::VECCALC> simtTilingDataBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;
};

template <typename VALUE_T, typename INDICES_T, typename DIV_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void MaxPool3DGradWithArgmaxNcdhw(
    __ubuf__ DIV_T* simtParams, const __gm__ VALUE_T* gradY, const int64_t nDims, const int64_t cDims,
    const int64_t dDims, const int64_t hDims, const int64_t wDims,
    const int64_t dOutDim, const int64_t hOutDim, const int64_t wOutDim,
    __gm__ VALUE_T* gradX, __gm__ INDICES_T* argmax)
{
    DIV_T magicC = simtParams[MAGIC_C_IDX];
    DIV_T shiftC = simtParams[MAGIC_C_IDX + 1];
    DIV_T magicD = simtParams[MAGIC_D_IDX];
    DIV_T shiftD = simtParams[MAGIC_D_IDX + 1];
    DIV_T magicH = simtParams[MAGIC_H_IDX];
    DIV_T shiftH = simtParams[MAGIC_H_IDX + 1];
    DIV_T magicW = simtParams[MAGIC_W_IDX];
    DIV_T shiftW = simtParams[MAGIC_W_IDX + 1];
    DIV_T count = nDims * cDims * dOutDim * hOutDim * wOutDim;
    for (DIV_T index = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx(); index < count;
         index += Simt::GetBlockNum() * Simt::GetThreadNum()) {
        DIV_T temp1 = Simt::UintDiv(index, magicW, shiftW);
        DIV_T w = index - temp1 * wOutDim;
        DIV_T temp2 = Simt::UintDiv(temp1, magicH, shiftH);
        DIV_T h = temp1 - temp2 * hOutDim;
        DIV_T temp3 = Simt::UintDiv(temp2, magicD, shiftD);
        if (argmax[index] != -1) {
            DIV_T inputIdx = temp3 * dDims * hDims * wDims + argmax[index];
            AscendC::Simt::AtomicAdd(&gradX[inputIdx], gradY[index]);
        }
    }
}

template <typename VALUE_T, typename INDICES_T, typename DIV_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void MaxPool3DGradWithArgmaxNdhwc(
    __ubuf__ DIV_T* simtParam, const __gm__ VALUE_T* gradY, const int64_t nDims, const int64_t cDims,
    const int64_t dDims, const int64_t hDims, const int64_t wDims,
    const int64_t dOutDim, const int64_t hOutDim, const int64_t wOutDim,
    __gm__ VALUE_T* gradX, __gm__ INDICES_T* argmax)
{
    DIV_T magicC = simtParam[MAGIC_C_IDX];
    DIV_T shiftC = simtParam[MAGIC_C_IDX + 1];
    DIV_T magicD = simtParam[MAGIC_D_IDX];
    DIV_T shiftD = simtParam[MAGIC_D_IDX + 1];
    DIV_T magicH = simtParam[MAGIC_H_IDX];
    DIV_T shiftH = simtParam[MAGIC_H_IDX + 1];
    DIV_T magicW = simtParam[MAGIC_W_IDX];
    DIV_T shiftW = simtParam[MAGIC_W_IDX + 1];
    DIV_T count = nDims * cDims * dOutDim * hOutDim * wOutDim;
    for (DIV_T index = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx(); index < count;
         index += Simt::GetBlockNum() * Simt::GetThreadNum()) {
        DIV_T temp1 = Simt::UintDiv(index, magicC, shiftC);
        DIV_T c = index - temp1 * cDims;
        DIV_T temp2 = Simt::UintDiv(temp1, magicW, shiftW);
        DIV_T w = temp1 - temp2 * wOutDim;
        DIV_T temp3 = Simt::UintDiv(temp2, magicH, shiftH);
        DIV_T h = temp2 - temp3 * hOutDim;
        DIV_T n = Simt::UintDiv(temp3, magicD, shiftD);
        DIV_T d = temp3 - n * dOutDim;
        if (argmax[index] != -1) {
            DIV_T inputIdx = (n * dDims * hDims * wDims + argmax[index]) * cDims + c;
            AscendC::Simt::AtomicAdd(&gradX[inputIdx], gradY[index]);
        }
    }
}

template <typename VALUE_T, typename INDICES_T, typename OFFSET_T, int64_t CHANNEL_LAST>
__aicore__ inline void MaxPool3DGradWithArgmaxSimt<VALUE_T, INDICES_T, OFFSET_T, CHANNEL_LAST>::Init(GM_ADDR x,
                                                                                                     GM_ADDR grad,
                                                                                                     GM_ADDR argmax,
                                                                                                     GM_ADDR y)
{
    using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
    x_.SetGlobalBuffer((__gm__ VALUE_T *)(x));
    grad_.SetGlobalBuffer((__gm__ VALUE_T *)(grad));
    argmax_.SetGlobalBuffer((__gm__ INDICES_T *)(argmax));
    y_.SetGlobalBuffer((__gm__ VALUE_T *)(y));
    pipe_->InitBuffer(simtTilingDataBuf_, TILING_DATA_NUM * sizeof(int64_t));
    pipe_->InitBuffer(paramBuf_, SIMT_PARAMS_NUM * sizeof(DIV_T));
}

template <typename VALUE_T, typename INDICES_T, typename OFFSET_T, int64_t CHANNEL_LAST>
__aicore__ inline void MaxPool3DGradWithArgmaxSimt<VALUE_T, INDICES_T, OFFSET_T, CHANNEL_LAST>::Process()
{
    AscendC::printf("--------------------simt--------------------");
    using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
    LocalTensor<int64_t> simtTilingData = simtTilingDataBuf_.Get<int64_t>();
    LocalTensor<DIV_T> simtParam = paramBuf_.Get<DIV_T>();
    const int64_t *tilingPtr = reinterpret_cast<const int64_t *>(tilingData_);
    for (uint32_t i = 0; i < TILING_DATA_NUM; ++i) {
        simtTilingData.SetValue(i, tilingPtr[i]);
    }

    DIV_T magicC = 0, shiftC = 0;
    DIV_T magicD = 0, shiftD = 0;
    DIV_T magicH = 0, shiftH = 0;
    DIV_T magicW = 0, shiftW = 0;

    GetUintDivMagicAndShift<DIV_T>(magicC, shiftC, simtTilingData(1));
    GetUintDivMagicAndShift<DIV_T>(magicD, shiftD, simtTilingData(5));
    GetUintDivMagicAndShift<DIV_T>(magicH, shiftH, simtTilingData(6));
    GetUintDivMagicAndShift<DIV_T>(magicW, shiftW, simtTilingData(7));

    simtParam.SetValue(MAGIC_C_IDX, magicC);
    simtParam.SetValue(MAGIC_C_IDX + 1, shiftC);
    simtParam.SetValue(MAGIC_D_IDX, magicD);
    simtParam.SetValue(MAGIC_D_IDX + 1, shiftD);
    simtParam.SetValue(MAGIC_H_IDX, magicH);
    simtParam.SetValue(MAGIC_H_IDX + 1, shiftH);
    simtParam.SetValue(MAGIC_W_IDX, magicW);
    simtParam.SetValue(MAGIC_W_IDX + 1, shiftW);
    DataSyncBarrier<MemDsbT::UB>();
    auto gradData = (__gm__ VALUE_T *)grad_.GetPhyAddr();
    auto outputData = (__gm__ VALUE_T *)y_.GetPhyAddr();
    auto indicesData = (__gm__ INDICES_T *)argmax_.GetPhyAddr();

    if constexpr (CHANNEL_LAST == 1) {
        Simt::VF_CALL<MaxPool3DGradWithArgmaxNdhwc<VALUE_T, INDICES_T, DIV_T>>(
            Simt::Dim3(THREAD_DIM), (__ubuf__ DIV_T *)simtParam.GetPhyAddr(), gradData, simtTilingData(0),
            simtTilingData(1), simtTilingData(2), simtTilingData(3), simtTilingData(4), simtTilingData(5),
            simtTilingData(6), simtTilingData(7), outputData, indicesData);
    } else {
        Simt::VF_CALL<MaxPool3DGradWithArgmaxNcdhw<VALUE_T, INDICES_T, DIV_T>>(
            Simt::Dim3(THREAD_DIM), (__ubuf__ DIV_T *)simtParam.GetPhyAddr(), gradData, simtTilingData(0),
            simtTilingData(1), simtTilingData(2), simtTilingData(3), simtTilingData(4), simtTilingData(5),
            simtTilingData(6), simtTilingData(7), outputData, indicesData);
    }
}

}

#endif  //MAX_POOL3D_GRAD_WITH_ARGMAX_SIMT_H