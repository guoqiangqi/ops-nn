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
 * \file upsample_bilinear2d_aa.h
 * \brief
 */
#ifndef GRID_SAMPLE_TEST
#define GRID_SAMPLE_TEST

#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace MatMulV3 {
using namespace AscendC;

constexpr MatmulConfig MDL_CFG = GetMDLConfig(true, false, 0, false, false, false, true);

constexpr int32_t NO_BUFFER_NUM = 1;
constexpr int32_t BUFFER_NUM = 1;
constexpr int64_t EACH_SLICE_HANDLE_NUM = 16;

constexpr int8_t W_DIRECTION = 0;
constexpr int8_t H_DIRECTION = 1;

constexpr uint32_t ADDR_ALIGN_SIZE = 128;


template <typename T>
class MatMulV3Test {
public:
    TPipe pipe;
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>, matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>, MDL_CFG>
        matmulW;
    __aicore__ inline void ParseTilingData(const MatMulV3TilingData *tilingData);

    __aicore__ inline MatMulV3Test(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR grid, GM_ADDR y, GM_ADDR workspace, const MatMulV3TilingData *tilingData);
    __aicore__ inline void Process();

    GlobalTensor<T> xGM;
    GlobalTensor<T> gridGM;
    GlobalTensor<T> yGM;

        int64_t blockIdx = 0;

const TCubeTiling *__restrict matmulTiling_w;

};


template <typename T>
__aicore__ inline void MatMulV3Test<T>::ParseTilingData(const MatMulV3TilingData *tilingData)
{
    // coreNum_ = tilingData->coreNumVar;
    // inputN_ = tilingData->inN;
    // inputC_ = tilingData->inC;
    // inputH_ = tilingData->inH;
    // inputW_ = tilingData->inW;
    // outputH_ = tilingData->outH;
    // outputW_ = tilingData->outW;
    // interpolationMode_ = tilingData->interpolationMode;
    // paddingMode_ = tilingData->paddingMode;
    // alignCorners_ = tilingData->alignCorners;
    // channelLast_ = tilingData->channelLast;
    // needCoreNum_ = tilingData->needCoreNum;

    matmulTiling_w = &tilingData->matmulTiling_w;
    // matmulTiling_h = &tilingData->matmulTiling_h;
}


template <typename T>
__aicore__ inline void MatMulV3Test<T>::Init(
    GM_ADDR x, GM_ADDR grid, GM_ADDR y, GM_ADDR workspace, const MatMulV3TilingData *tilingData)
{
    blockIdx = GetBlockIdx() / 2;
    ParseTilingData(tilingData);

    xGM.SetGlobalBuffer((__gm__ T *)x);
    gridGM.SetGlobalBuffer((__gm__ T *)grid);
    yGM.SetGlobalBuffer((__gm__ T *)y);
}

template <typename T>
__aicore__ inline void MatMulV3Test<T>::Process()
{
    if (blockIdx >= 1) {
        return;
    }
    if (GetSubBlockIdx() == 1) {
        return;
    }

    // int64_t singleCoreM = matmulTiling_w->singleCoreM;
    // int64_t singleCoreN = matmulTiling_w->singleCoreN;
    // // 尾块batch分批处理
    // if (rowEnd != 0) {
    //     singleCoreM = rowEnd - rowStart;
    // }
    // matmulW.SetOrgShape(singleCoreM, singleCoreN, input_shapes[3], singleCoreK, output_shapes[3]);
    // matmulW.SetSingleShape(singleCoreM, singleCoreN, singleCoreK);

    // if (tensorCIndex + slide_size > output_shapes[3]) {
    //     matmulW.SetTail(singleCoreM, output_shapes[3] - tensorCIndex, singleCoreK);
    // }
    // int64_t xIndex = xMin + rowStart * input_shapes[3];
    // int64_t tensorCIndexWithOffset = tensorCIndex + rowStart * output_shapes[3];

    matmulW.SetTensorA(xGM, false);
    matmulW.SetTensorB(gridGM, false);
    matmulW.IterateAll(yGM, false);
    matmulW.End();
}


}  // namespace UpsampleBilinear2dAA

#endif  // UPSAMPLE_BILINEAR2D_AA