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
 * \file add_layer_norm_regbase_common.h
 * \brief
 */

#ifndef ADD_LAYER_NORM_REGBASE_COMMON_H
#define ADD_LAYER_NORM_REGBASE_COMMON_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../../norm_common/reduce_common_regbase.h"
// SIMD VF 体与 __simd_callee__ 辅助函数（含 castTrait/VL_FP32/IS_BIAS_* 宏，自本文件迁入）
#include "vf/add_layer_norm_vf.h"

namespace AddLayerNorm {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

constexpr int64_t NUM_TWO = 2;

constexpr int DOUBLE_BUFFER_NUM = 2;
constexpr int SINGLE_BUFFER_NUM = 1;

__aicore__ inline int32_t CEIL_DIV(int32_t x, int32_t y) { return (y > 0) ? (x + y - 1) / y : 0; }

__aicore__ inline uint32_t BLOCK_ALIGN(uint32_t x, uint32_t blockSize)
{
    return (blockSize > 0) ? (x + blockSize - 1) / blockSize * blockSize : 0;
}

template <typename T>
__aicore__ inline void CopyLocalToGm(GlobalTensor<T>& dstGm, LocalTensor<T> srcLocal, int64_t offset, int32_t rowsCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = rowsCount * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;

    DataCopyPad(dstGm[offset], srcLocal, dataCopyParams);
}

// LoadGammaBeta / StoreRegToOutput 保留 __aicore__ 原版不动：范围外算子
// （quantize_add_layer_norm）在 __aicore__ 上下文非限定调用；VF 体内改用
// vf/add_layer_norm_vf.h 中的 LoadGammaBetaCallee / StoreRegToOutputCallee 变体。

template <typename T>
__aicore__ inline void LoadGammaBeta(__ubuf__ T* gammaAddr, __ubuf__ T* betaAddr, RegTensor<float>& gamma,
                                     RegTensor<float>& beta, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> gammaFp16;
        RegTensor<half> betaFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(gammaFp16, (__ubuf__ half*)gammaAddr + offset);
        Cast<float, half, castTraitB162B32>(gamma, gammaFp16, preg);
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(betaFp16, (__ubuf__ half*)betaAddr + offset);
        Cast<float, half, castTraitB162B32>(beta, betaFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> gammaBf16;
        RegTensor<bfloat16_t> betaBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(gammaBf16, (__ubuf__ bfloat16_t*)gammaAddr + offset);
        Cast<float, bfloat16_t, castTraitB162B32>(gamma, gammaBf16, preg);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(betaBf16, (__ubuf__ bfloat16_t*)betaAddr + offset);
        Cast<float, bfloat16_t, castTraitB162B32>(beta, betaBf16, preg);
    } else {
        LoadAlign(gamma, (__ubuf__ float*)gammaAddr + offset);
        LoadAlign(beta, (__ubuf__ float*)betaAddr + offset);
    }
}

template <bool IS_MIX, typename GAMMA_TYPE, typename BETA_TYPE, int32_t BUFFER_NUM>
__aicore__ inline void CopyGammaAndBetaToUBCommon(LocalTensor<GAMMA_TYPE> gammaLocal, LocalTensor<BETA_TYPE> betaLocal,
                                                  GlobalTensor<GAMMA_TYPE>& gammaGm, GlobalTensor<BETA_TYPE>& betaGm,
                                                  TQue<QuePosition::VECIN, BUFFER_NUM>& gammaQueue,
                                                  TQue<QuePosition::VECIN, BUFFER_NUM>& betaQueue, int64_t offset,
                                                  int32_t copyLen, uint32_t blockSize)
{
    if constexpr (IS_MIX) {
        int32_t copyLenAlign = BLOCK_ALIGN(copyLen * sizeof(float), blockSize) / sizeof(float);
        DataCopyPadExtParams<float> padParams;
        padParams.isPad = true;
        padParams.paddingValue = static_cast<float>(0.0);
        padParams.rightPadding = copyLenAlign - copyLen;
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(float);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        DataCopyPad(betaLocal, betaGm[offset], dataCopyParams, padParams);
        betaQueue.EnQue(betaLocal);
        DataCopyPad(gammaLocal, gammaGm[offset], dataCopyParams, padParams);
        gammaQueue.EnQue(gammaLocal);
    } else {
        int32_t copyLenAlign = BLOCK_ALIGN(copyLen * sizeof(GAMMA_TYPE), blockSize) / sizeof(GAMMA_TYPE);
        DataCopyPadExtParams<GAMMA_TYPE> padParams;
        padParams.isPad = true;
        padParams.paddingValue = static_cast<GAMMA_TYPE>(0.0);
        padParams.rightPadding = copyLenAlign - copyLen;
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(GAMMA_TYPE);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        DataCopyPad(betaLocal, betaGm[offset], dataCopyParams, padParams);
        betaQueue.EnQue(betaLocal);
        DataCopyPad(gammaLocal, gammaGm[offset], dataCopyParams, padParams);
        gammaQueue.EnQue(gammaLocal);
    }
}

template <typename T>
__aicore__ inline void StoreRegToOutput(__ubuf__ T* dstAddr, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> dst;
        Cast<half, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>((__ubuf__ half*)dstAddr + offset, dst, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> dst;
        Cast<bfloat16_t, float, castTraitB322B16>(dst, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>((__ubuf__ bfloat16_t*)dstAddr + offset, dst, preg);
    } else {
        StoreAlign((__ubuf__ float*)dstAddr + offset, src, preg);
    }
}

template <bool INIT, typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__aicore__ inline void VFWelfordParallelUpdateCommon(__ubuf__ X1_TYPE* x1Local, __ubuf__ X2_TYPE* x2Local,
                                                     __ubuf__ BIAS_TYPE* biasLocal, __ubuf__ BIAS_TYPE* xOutLocal,
                                                     __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                                     uint64_t calLen, uint16_t loopCount, float scale)
{
    asc_vf_call<VFWelfordParallelUpdateCommonVF<INIT, X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>>(
        x1Local, x2Local, biasLocal, xOutLocal, tmpMeanLocal, tmpVarLocal, calLen, loopCount, scale);
}

/*
  // Welford Finalize非对齐场景计算公式如下:
  counts = np.ones(len(mean), dtype=np.float32)*count
  for i in range(tail_size):
      counts[i] += 1
  finalize_mean = np.sum(mean*counts) / np.sum(counts)
  finalize_delta = mean - finalize_mean
  finalize_delta_square = finalize_delta * finalize_delta
  M2_fixed = M2 + counts * finalize_delta_square
  finalize_std = np.sum(M2_fixed) / np.sum(counts)

  // Welford Finalize非对齐场景下，二分累加存在如下几种场景:
  首先,非对齐场景下存在两种尾块类型
  1. welford自身的整块和尾块，需要注意的是，welford自身的整块也可能非对齐，整块+尾块=并行度
  2. 二分累加的整块和尾块
  3.
  3.1 welford整块小于二分累加整块，这种场景下，可以进一步细分为两种场景
  3.1.1 welford整块小于二分累加尾块向上对齐，那么welford整块处理逻辑就需要体现在二分累加整尾块折叠逻辑中
  3.1.2 welford整块大于等于二分累加尾块向上对齐，那么welford整块处理逻辑就需要体现剩余整块回刷UB逻辑中
  3.2 welford整块大于等于二分累加整块，那么welford整块处理逻辑就需要体现在二分累加整尾块折叠逻辑中
*/

__aicore__ inline void VFWelfordParallelFinalizeNonAlign(__ubuf__ float* meanLocal, __ubuf__ float* rstdLocal,
                                                         __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                                         __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
                                                         uint32_t dichotomyAddPower, uint32_t dichotomyAddK,
                                                         uint32_t dichotomyAddLastNum, uint32_t offset,
                                                         uint32_t tailSize, float reduceScale,
                                                         float reduceScaleCorrection, float cnt, float eps)
{
    // 非对齐Welford finalize阶段由于自身存在整尾块，二分折叠存在整尾块，会出现多种不同的场景，每个场景都有独立的VF
    uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
    uint32_t dichotomyAddReminderRoundUp = CEIL_DIV(dichotomyAddReminder, VL_FP32) * VL_FP32;
    if (tailSize >= dichotomyAddPower) {
        // welford整块大于等于二分累加整块
        asc_vf_call<VFWelfordParallelFinalizeNonAlignSituation1VF>(
            meanLocal, rstdLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, reduceCount, dichotomyAddPower,
            dichotomyAddK, dichotomyAddLastNum, offset, tailSize, reduceScale, reduceScaleCorrection, cnt, eps);
        return;
    }
    if (tailSize <= dichotomyAddReminderRoundUp) {
        // welford整块小于二分累加整块，并且小于等于二分累加尾块向上对齐
        asc_vf_call<VFWelfordParallelFinalizeNonAlignSituation2VF>(
            meanLocal, rstdLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, reduceCount, dichotomyAddPower,
            dichotomyAddK, dichotomyAddLastNum, offset, tailSize, reduceScale, reduceScaleCorrection, cnt, eps);
        return;
    }
    // 场景3：welford整块小于二分累加整块，并且大于二分累加尾块向上对齐
    asc_vf_call<VFWelfordParallelFinalizeNonAlignSituation3VF>(
        meanLocal, rstdLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, reduceCount, dichotomyAddPower,
        dichotomyAddK, dichotomyAddLastNum, offset, tailSize, reduceScale, reduceScaleCorrection, cnt, eps);
}

} // namespace AddLayerNorm
#endif // ADD_LAYER_NORM_REGBASE_COMMON_H
