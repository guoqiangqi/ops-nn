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
 * \file quantize_add_layer_norm.cpp
 * \brief
 */

#ifndef QUANTIZE_ADD_LAYER_NORM_ARCH35_H_
#define QUANTIZE_ADD_LAYER_NORM_ARCH35_H_

// Load SDK declarations before isolating the historical helper name.
#include "kernel_operator.h"
#include "impl/dav_c220/kernel_operator_reg_others_impl.h"
#define CEIL_DIV QUANTIZE_ADD_LAYER_NORM_LEGACY_CEIL_DIV
#include "quantize_add_layer_norm_normal_kernel.h"
#include "quantize_add_layer_norm_single_row_kernel.h"
#undef CEIL_DIV

template <typename TilingData>
__aicore__ inline void QuantizeAddLayerNormLegacy(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias, GM_ADDR scales,
    GM_ADDR zeroPoints, GM_ADDR y, GM_ADDR x, GM_ADDR workspace, const TilingData& tiling_data)
{
    TPipe pipe;
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);

    // per channel
    if (TILING_KEY_IS(3000)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        KernelQuantizeAddLayerNormSingleRow<bfloat16_t, 3000> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
#endif
    } else if (TILING_KEY_IS(2000)) {
        KernelQuantizeAddLayerNormSingleRow<float, 2000> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
    } else if (TILING_KEY_IS(1000)) {
        KernelQuantizeAddLayerNormSingleRow<half, 1000> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
    } else if (TILING_KEY_IS(3100)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        KernelQuantizeAddLayerNormSingleRow<bfloat16_t, 3100> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
#endif
    } else if (TILING_KEY_IS(2100)) {
        KernelQuantizeAddLayerNormSingleRow<float, 2100> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
    } else if (TILING_KEY_IS(1100)) {
        KernelQuantizeAddLayerNormSingleRow<half, 1100> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
    }

    // per channel
    if (TILING_KEY_IS(3002)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        KernelQuantizeAddLayerNormSingleRow<bfloat16_t, 3002> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
#endif
    } else if (TILING_KEY_IS(2002)) {
        KernelQuantizeAddLayerNormSingleRow<float, 2002> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
    } else if (TILING_KEY_IS(1002)) {
        KernelQuantizeAddLayerNormSingleRow<half, 1002> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
    } else if (TILING_KEY_IS(3102)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        KernelQuantizeAddLayerNormSingleRow<bfloat16_t, 3102> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
#endif
    } else if (TILING_KEY_IS(2102)) {
        KernelQuantizeAddLayerNormSingleRow<float, 2102> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
    } else if (TILING_KEY_IS(1102)) {
        KernelQuantizeAddLayerNormSingleRow<half, 1102> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tiling_data.numCore,
                tiling_data.numLastDim, tiling_data.numFirstDim, tiling_data.firstDimPerCore,
                tiling_data.firstDimPerCoreTail, tiling_data.eps, tiling_data.aveFactor);
        op.Process();
    }

    // per_tensor
    else if (TILING_KEY_IS(3001)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        KernelQuantizeAddLayerNormNormalPerTensorKernel<bfloat16_t, float, 3001> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, tiling_data.numCore, tiling_data.numLastDim,
                tiling_data.numFirstDim, tiling_data.firstDimPerCore, tiling_data.firstDimPerCoreTail, tiling_data.eps,
                tiling_data.aveFactor);
        op.Process();
#endif
    } else if (TILING_KEY_IS(2001)) {
        KernelQuantizeAddLayerNormNormalPerTensorKernel<float, float, 2001> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, tiling_data.numCore, tiling_data.numLastDim,
                tiling_data.numFirstDim, tiling_data.firstDimPerCore, tiling_data.firstDimPerCoreTail, tiling_data.eps,
                tiling_data.aveFactor);
        op.Process();
    } else if (TILING_KEY_IS(1001)) {
        KernelQuantizeAddLayerNormNormalPerTensorKernel<half, float, 1001> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, tiling_data.numCore, tiling_data.numLastDim,
                tiling_data.numFirstDim, tiling_data.firstDimPerCore, tiling_data.firstDimPerCoreTail, tiling_data.eps,
                tiling_data.aveFactor);
        op.Process();
    } else if (TILING_KEY_IS(3101)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        KernelQuantizeAddLayerNormNormalPerTensorKernel<bfloat16_t, float, 3101> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, tiling_data.numCore, tiling_data.numLastDim,
                tiling_data.numFirstDim, tiling_data.firstDimPerCore, tiling_data.firstDimPerCoreTail, tiling_data.eps,
                tiling_data.aveFactor);
        op.Process();
#endif
    } else if (TILING_KEY_IS(2101)) {
        KernelQuantizeAddLayerNormNormalPerTensorKernel<float, float, 2101> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, tiling_data.numCore, tiling_data.numLastDim,
                tiling_data.numFirstDim, tiling_data.firstDimPerCore, tiling_data.firstDimPerCoreTail, tiling_data.eps,
                tiling_data.aveFactor);
        op.Process();
    } else if (TILING_KEY_IS(1101)) {
        KernelQuantizeAddLayerNormNormalPerTensorKernel<half, float, 1101> op(&pipe);
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, tiling_data.numCore, tiling_data.numLastDim,
                tiling_data.numFirstDim, tiling_data.firstDimPerCore, tiling_data.firstDimPerCoreTail, tiling_data.eps,
                tiling_data.aveFactor);
        op.Process();
    }
}

#include "quantize_add_layer_norm_static_quant_regbase_full_load_kernel.h"
#include "quantize_add_layer_norm_static_quant_regbase_welford_kernel.h"

#define TILING_FULL_LOAD_BIAS_ELEWISE_MUL_SCALE 8001
#define TILING_FULL_LOAD_BIAS_BRC_MUL_SCALE 8002
#define TILING_WELFORD_BIAS_ELEWISE_MUL_SCALE 8101
#define TILING_WELFORD_BIAS_BRC_MUL_SCALE 8102

#define TILING_FULL_LOAD_BIAS_ELEWISE_DIV_SCALE 8011
#define TILING_FULL_LOAD_BIAS_BRC_DIV_SCALE 8012
#define TILING_WELFORD_BIAS_ELEWISE_DIV_SCALE 8111
#define TILING_WELFORD_BIAS_BRC_DIV_SCALE 8112

#define TILING_FULL_LOAD_BIAS_ELEWISE_PER_TENSOR_SCALE 8021
#define TILING_FULL_LOAD_BIAS_BRC_PER_TENSOR_SCALE 8022
#define TILING_WELFORD_BIAS_ELEWISE_PER_TENSOR_SCALE 8121
#define TILING_WELFORD_BIAS_BRC_PER_TENSOR_SCALE 8122

#define SUCCESSOR_NUMBER_OF_ONE 2

// scales is a required input, DTYPE_SCALES is always injected by the build script
#ifdef DTYPE_SCALES
#else
#define DTYPE_SCALES DTYPE_X1
#endif

// zero_points is an optional input
#ifdef DTYPE_ZERO_POINTS
#define ZERO_POINTS_STATUS OFFSET_CODE
#else
#define DTYPE_ZERO_POINTS DTYPE_X1
#define ZERO_POINTS_STATUS 0
#endif

#define OPT_STATUS (ZERO_POINTS_STATUS)

#define CREATE_STATIC_QUANT_KRENEL(tilingKeyNum, KernelClass)                                             \
    do {                                                                                                  \
        KernelClass<DTYPE_X1, DTYPE_SCALES, tilingKeyNum, OPT_STATUS, SUCCESSOR_NUMBER_OF_ONE> op(&pipe); \
        op.Init(x1, x2, gamma, beta, bias, scales, zeroPoints, y, x, usrWorkspace, tilingData);           \
        op.Process();                                                                                     \
    } while (0)

extern "C" __global__ __aicore__ void quantize_add_layer_norm(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta,
                                                              GM_ADDR bias, GM_ADDR scales, GM_ADDR zeroPoints,
                                                              GM_ADDR y, GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    // Parse historical 32-byte tiling before the 88-byte regbase data.
    if (TILING_KEY_IS(1000) || TILING_KEY_IS(1001) || TILING_KEY_IS(1002) ||
        TILING_KEY_IS(1100) || TILING_KEY_IS(1101) || TILING_KEY_IS(1102) ||
        TILING_KEY_IS(2000) || TILING_KEY_IS(2001) || TILING_KEY_IS(2002) ||
        TILING_KEY_IS(2100) || TILING_KEY_IS(2101) || TILING_KEY_IS(2102) ||
        TILING_KEY_IS(3000) || TILING_KEY_IS(3001) || TILING_KEY_IS(3002) ||
        TILING_KEY_IS(3100) || TILING_KEY_IS(3101) || TILING_KEY_IS(3102)) {
        GET_TILING_DATA_WITH_STRUCT(QuantizeAddLayerNormTilingData, legacyTilingData, tiling);
        QuantizeAddLayerNormLegacy(x1, x2, gamma, beta, bias, scales, zeroPoints,
                                  y, x, workspace, legacyTilingData);
        return;
    }
    AscendC::TPipe pipe;
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
    GET_TILING_DATA_WITH_STRUCT(QuantizeAddLayerNormRegbaseTilingData, tilingDataIn, tiling);
    const QuantizeAddLayerNormRegbaseTilingData* __restrict tilingData = &tilingDataIn;

    if (TILING_KEY_IS(0)) {
        // 0 Tiling, Do Nothing.
    } else if (TILING_KEY_IS(TILING_FULL_LOAD_BIAS_ELEWISE_MUL_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_FULL_LOAD_BIAS_ELEWISE_MUL_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseFullLoad);
    } else if (TILING_KEY_IS(TILING_FULL_LOAD_BIAS_BRC_MUL_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_FULL_LOAD_BIAS_BRC_MUL_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseFullLoad);
    } else if (TILING_KEY_IS(TILING_WELFORD_BIAS_ELEWISE_MUL_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_WELFORD_BIAS_ELEWISE_MUL_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseWelford);
    } else if (TILING_KEY_IS(TILING_WELFORD_BIAS_BRC_MUL_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_WELFORD_BIAS_BRC_MUL_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseWelford);
    }

    else if (TILING_KEY_IS(TILING_FULL_LOAD_BIAS_ELEWISE_DIV_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_FULL_LOAD_BIAS_ELEWISE_DIV_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseFullLoad);
    } else if (TILING_KEY_IS(TILING_FULL_LOAD_BIAS_BRC_DIV_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_FULL_LOAD_BIAS_BRC_DIV_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseFullLoad);
    } else if (TILING_KEY_IS(TILING_WELFORD_BIAS_ELEWISE_DIV_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_WELFORD_BIAS_ELEWISE_DIV_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseWelford);
    } else if (TILING_KEY_IS(TILING_WELFORD_BIAS_BRC_DIV_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_WELFORD_BIAS_BRC_DIV_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseWelford);
    }

    else if (TILING_KEY_IS(TILING_FULL_LOAD_BIAS_ELEWISE_PER_TENSOR_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_FULL_LOAD_BIAS_ELEWISE_PER_TENSOR_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseFullLoad);
    } else if (TILING_KEY_IS(TILING_FULL_LOAD_BIAS_BRC_PER_TENSOR_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_FULL_LOAD_BIAS_BRC_PER_TENSOR_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseFullLoad);
    } else if (TILING_KEY_IS(TILING_WELFORD_BIAS_ELEWISE_PER_TENSOR_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_WELFORD_BIAS_ELEWISE_PER_TENSOR_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseWelford);
    } else if (TILING_KEY_IS(TILING_WELFORD_BIAS_BRC_PER_TENSOR_SCALE)) {
        CREATE_STATIC_QUANT_KRENEL(TILING_WELFORD_BIAS_BRC_PER_TENSOR_SCALE,
                                   QuantizeAddLayerNormRegbase::KernelQuantizeAddLayerNormStaticQuantRegbaseWelford);
    }
}

#endif // QUANTIZE_ADD_LAYER_NORM_ARCH35_H_
