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
 * \file pool3d_grad_struct_common.h
 * \brief tiling base data
 */

#ifndef POOL_3D_GRAD_STRUCT_H
#define POOL_3D_GRAD_STRUCT_H

#include "kernel_tiling/kernel_tiling.h"
#include "ascendc/host_api/tiling/template_argument.h"

namespace Pool3DGradNameSpace {
#define TPL_INT32 1
#define TPL_INT64 2

ASCENDC_TPL_ARGS_DECL(MaxPool3DGrad, ASCENDC_TPL_DTYPE_DECL(INDEX_DTYPE, TPL_INT32, TPL_INT64),
                      ASCENDC_TPL_BOOL_DECL(IS_SIMT, 0, 1), ASCENDC_TPL_BOOL_DECL(IS_CHANNEL_LAST, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(IS_CHECK_RANGE, 0, 1), ASCENDC_TPL_BOOL_DECL(USE_INT64_INDEX, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(IS_KSIZE_ONE, 0, 1));

ASCENDC_TPL_SEL(
    // ksize_one -> MaxPool3DGradKsizeOneTilingData (kernel=1, NCDHW, not use idxDtype/isCheckRange/useINT64Index)
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                         ASCENDC_TPL_DTYPE_SEL(INDEX_DTYPE, TPL_INT32), ASCENDC_TPL_BOOL_SEL(IS_SIMT, 0),
                         ASCENDC_TPL_BOOL_SEL(IS_CHANNEL_LAST, 0), ASCENDC_TPL_BOOL_SEL(IS_CHECK_RANGE, 0),
                         ASCENDC_TPL_BOOL_SEL(USE_INT64_INDEX, 0), ASCENDC_TPL_BOOL_SEL(IS_KSIZE_ONE, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(MaxPool3DGradKsizeOneTilingData)),
    // NCDHW non-SIMT -> Pool3DGradNCDHWTilingData (idxDtype INT32, isCheckRange 0/1, useINT64Index 0)
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                         ASCENDC_TPL_DTYPE_SEL(INDEX_DTYPE, TPL_INT32), ASCENDC_TPL_BOOL_SEL(IS_SIMT, 0),
                         ASCENDC_TPL_BOOL_SEL(IS_CHANNEL_LAST, 0), ASCENDC_TPL_BOOL_SEL(IS_CHECK_RANGE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(USE_INT64_INDEX, 0), ASCENDC_TPL_BOOL_SEL(IS_KSIZE_ONE, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(Pool3DGradNCDHWTilingData)),
    // NDHWC non-SIMT -> Pool3DGradNDHWCTilingData (idxDtype INT32, isCheckRange 0/1, useINT64Index 0)
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                         ASCENDC_TPL_DTYPE_SEL(INDEX_DTYPE, TPL_INT32), ASCENDC_TPL_BOOL_SEL(IS_SIMT, 0),
                         ASCENDC_TPL_BOOL_SEL(IS_CHANNEL_LAST, 1), ASCENDC_TPL_BOOL_SEL(IS_CHECK_RANGE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(USE_INT64_INDEX, 0), ASCENDC_TPL_BOOL_SEL(IS_KSIZE_ONE, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(Pool3DGradNDHWCTilingData)),
    // SIMT -> MaxPool3DGradSimtTilingData (idxDtype INT32/INT64, isChannelLast 0/1, isCheckRange 0, useINT64Index 0/1)
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                         ASCENDC_TPL_DTYPE_SEL(INDEX_DTYPE, TPL_INT32, TPL_INT64), ASCENDC_TPL_BOOL_SEL(IS_SIMT, 1),
                         ASCENDC_TPL_BOOL_SEL(IS_CHANNEL_LAST, 0, 1), ASCENDC_TPL_BOOL_SEL(IS_CHECK_RANGE, 0),
                         ASCENDC_TPL_BOOL_SEL(USE_INT64_INDEX, 0, 1), ASCENDC_TPL_BOOL_SEL(IS_KSIZE_ONE, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(MaxPool3DGradSimtTilingData)));

struct Pool3DGradNCDHWTilingData {
    int64_t dArgmax = 0;
    int64_t hArgmax = 0;
    int64_t wArgmax = 0;
    int64_t dOutput = 0;
    int64_t hOutput = 0;
    int64_t wOutput = 0;
    int64_t dKernel = 0;
    int64_t hKernel = 0;
    int64_t wKernel = 0;
    int64_t dStride = 0;
    int64_t hStride = 0;
    int64_t wStride = 0;
    int64_t padD = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationD = 0;
    int64_t dilationH = 0;
    int64_t dilationW = 0;
    int64_t highAxisInner = 0;
    int64_t highAxisTail = 0;
    int64_t highAxisOuter = 0;
    int64_t dOutputInner = 0;
    int64_t dOutputTail = 0;
    int64_t dOutputOuter = 0;
    int64_t hOutputInner = 0;
    int64_t hOutputTail = 0;
    int64_t hOutputOuter = 0;
    int64_t wOutputInner = 0;
    int64_t wOutputTail = 0;
    int64_t wOutputOuter = 0;
    int64_t normalCoreProcessNum = 0;
    int64_t tailCoreProcessNum = 0;
    int64_t usedCoreNum = 0;
    int64_t inputBufferSize = 0;
    int64_t outputBufferSize = 0;
    int64_t gradBufferSize = 0;
    int64_t argmaxBufferSize = 0;
    int64_t dProBatchSize = 0;
    int64_t hProBatchSize = 0;
    int64_t wProBatchSize = 0;
    int64_t padDBack = 0;
    int64_t padHBack = 0;
    int64_t padWBack = 0;
    int64_t isBigKernel = 0;
};

struct Pool3DGradNDHWCTilingData {
    Pool3DGradNCDHWTilingData base;

    int64_t cDim = 0;
    int64_t cOutputInner = 0;
    int64_t cOutputTail = 0;
    int64_t cOutputOuter = 0;
    int64_t isBigKernel = 0;
};

struct MaxPool3DGradSimtTilingData {
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t dInDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t dOutDim = 0;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
    int64_t kSizeD = 0;
    int64_t kSizeH = 0;
    int64_t kSizeW = 0;
    int64_t stridesD = 0;
    int64_t stridesH = 0;
    int64_t stridesW = 0;
    int64_t padD = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationD = 1;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    int64_t ceilMode = 0;
    int64_t threadNums = 1;
    int64_t blockNums = 1;
};

// ksize=1 (kD=kH=kW=1) 专用：反向退化为纯拷贝(stride==1)或确定性 strided scatter(stride>1)。
// 不需要 orig_x / orig_y / argmax buffer，仅依赖 grads + strides + shape。
struct MaxPool3DGradKsizeOneTilingData {
    int64_t usedCoreNum = 0;
    int64_t isIdentity = 0; // stride 全 1 时为 1
    // identity 扁平拷贝切块
    int64_t ubBufferSize = 0; // 每块 UB 元素数(以 T 计)
    int64_t elementsPerCore = 0;
    int64_t tailCoreElements = 0;
    int64_t totalElements = 0;
    // strided 逐行 scatter 切块 (遍历 y 全部输入行, 含 stride 间隙行)
    int64_t rowTaskTotal = 0; // = ncTotal * dIn * hIn
    int64_t rowTaskPerCore = 0;
    int64_t rowTaskTail = 0; // 前 rowTaskTail 个核各多处理 alignRows 行
    int64_t alignRows = 1;   // 打包对齐行数(1=逐行, hIn=D·H·W 对齐, dIn*hIn=NC 对齐)
    int64_t ncTotal = 0;
    int64_t dOut = 0;
    int64_t hOut = 0;
    int64_t wOut = 0;
    int64_t dIn = 0;
    int64_t hIn = 0;
    int64_t wIn = 0;
    int64_t sD = 1;
    int64_t sH = 1;
    int64_t sW = 1;
    int64_t gradRowBufElems = 0; // grad 缓冲(填 UB, 一次读入的元素数)
    int64_t outRowBufElems = 0;  // y 行宽 = 对齐后的 wInner(W 切片)
    int64_t rowsPerBlock = 1;    // 一次写回 GM 的行数(整块写回)
    int64_t wInner = 0;          // W 切片宽度(输入 W 按 UB 切), 1 表示不拆 W
};
} // namespace Pool3DGradNameSpace
#endif // POOL_3D_GRAD_STRUCT_H
