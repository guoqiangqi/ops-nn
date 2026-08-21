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
 * \file extend_conv_transpose.cpp
 * \brief
 */

#define K_MAX_SHAPE_DIM 0
#include "../conv3d_backprop_input_v2/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h"
#include "../conv3d_backprop_input_v2/arch35/conv3d_backprop_input_v2/conv3d_dx_kernel_split_block.h"
#include "../conv3d_backprop_input_v2/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2_init_output_arch35.h"
#include "../conv3d_backprop_input_v2/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2_vec_transpose.h"
#include "../conv3d_backprop_input_v2/arch35/conv3d_backprop_input_v2/conv3d_dx_small_kernel.h"

#ifndef DTYPE_SCALE1
#define DTYPE_SCALE1 uint64_t
#define FORMAT_SCALE1 FORMAT_MAX
#endif

using namespace AscendC;

#ifdef DTYPE_Y1
using ExtendConvTransposeY1Type = DTYPE_Y1;
#define EXTEND_CONV_TRANSPOSE_INIT_OP(op) op.Init(filter, x, y0, workSpace, tilingData, bias, scale0, y1, scale1)
#else
// y1 is optional. Reuse y0's type for single-output compile variants; the
// single-output initialization keeps the original resource layout and call path.
using ExtendConvTransposeY1Type = DTYPE_Y;
#define EXTEND_CONV_TRANSPOSE_INIT_OP(op) op.Init(filter, x, y0, workSpace, tilingData, bias, scale0)
#endif

#define EXTEND_CONV_TRANSPOSE_RUN_OP(...)  \
    do {                                   \
        __VA_ARGS__ op;                    \
        EXTEND_CONV_TRANSPOSE_INIT_OP(op); \
        op.Process();                      \
    } while (0)

#define EXTEND_CONV_TRANSPOSE_RUN_OP_VECTRANSPOSE(...)      \
    do {                                                    \
        __VA_ARGS__ opVecTranspose;                         \
        opVecTranspose.Init(filter, workSpace, tilingData); \
        opVecTranspose.Process();                           \
        opVecTranspose.Destroy();                           \
    } while (0)

#ifdef DTYPE_Y1
template <uint8_t loadB2Condition, uint8_t kernelSplitMode, uint8_t groupConvMode, bool isBasicBlockTiling,
          uint8_t loadB1Condition>
__global__ __aicore__ void extend_conv_transpose(GM_ADDR input_size, GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                                 GM_ADDR scale0, GM_ADDR scale1, GM_ADDR y0, GM_ADDR y1,
                                                 GM_ADDR workSpace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

#if __CUBE_VECTOR_FUSION_ONLY__
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif

    if (tilingData.initOutputFlag == static_cast<int32_t>(InitOutputFlag::L0_INIT)) {
        Conv3dDxInitOutput<DTYPE_Y> opInitOutput0;
        opInitOutput0.Init(y0, tilingData);
        opInitOutput0.Process(y0);
        opInitOutput0.Destroy();
        if (tilingData.dualOutput != 0 && y1 != nullptr) {
            Conv3dDxInitOutput<ExtendConvTransposeY1Type> opInitOutput1;
            opInitOutput1.Init(y1, tilingData);
            opInitOutput1.Process(y1);
            opInitOutput1.Destroy();
        }
    }

#if __CUBE_VECTOR_FUSION_ONLY__
    if (tilingData.enableVecTrans) {
        // VecTranspose
        EXTEND_CONV_TRANSPOSE_RUN_OP_VECTRANSPOSE(DxVecTranspose::Conv3dDxVecTranspose<DTYPE_FILTER>);
    }
#else
    if ASCEND_IS_AIV {
        if (tilingData.enableVecTrans) {
            // VecTranspose
            EXTEND_CONV_TRANSPOSE_RUN_OP_VECTRANSPOSE(DxVecTranspose::Conv3dDxVecTranspose<DTYPE_FILTER>);
        }
    }
#endif

    if constexpr (kernelSplitMode == TPL_NO_SPLIT_KERNEL && groupConvMode == TPL_GROUP_MODE_ORIGIN &&
                  isBasicBlockTiling == true && loadB1Condition == TPL_SMALL_KERNEL) {
        EXTEND_CONV_TRANSPOSE_RUN_OP(
            Conv3dDxSmallKernel<DTYPE_FILTER, FORMAT_FILTER, DTYPE_X, FORMAT_X, DTYPE_Y, FORMAT_Y, DTYPE_BIAS,
                                FORMAT_BIAS, loadB2Condition, kernelSplitMode, groupConvMode, loadB1Condition, false,
                                DTYPE_SCALE0, FORMAT_SCALE0, ExtendConvTransposeY1Type, DTYPE_SCALE1, FORMAT_SCALE1>);
        return;
    }

    if constexpr (kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
        EXTEND_CONV_TRANSPOSE_RUN_OP(
            Conv3dDxKsBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_X, FORMAT_X, DTYPE_Y, FORMAT_Y, DTYPE_BIAS,
                            FORMAT_BIAS, loadB2Condition, kernelSplitMode, groupConvMode, loadB1Condition, false,
                            DTYPE_SCALE0, FORMAT_SCALE0, ExtendConvTransposeY1Type, DTYPE_SCALE1, FORMAT_SCALE1>);
    } else if constexpr ((isBasicBlockTiling == true) && (loadB1Condition == TPL_VEC_TO_L1_C04)) {
        EXTEND_CONV_TRANSPOSE_RUN_OP(
            Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_X, FORMAT_X, DTYPE_Y, FORMAT_Y, DTYPE_BIAS,
                             FORMAT_BIAS, loadB2Condition, kernelSplitMode, groupConvMode, TPL_GM_TO_L1, true,
                             DTYPE_SCALE0, FORMAT_SCALE0, ExtendConvTransposeY1Type, DTYPE_SCALE1, FORMAT_SCALE1>);
    } else {
        EXTEND_CONV_TRANSPOSE_RUN_OP(
            Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_X, FORMAT_X, DTYPE_Y, FORMAT_Y, DTYPE_BIAS,
                             FORMAT_BIAS, loadB2Condition, kernelSplitMode, groupConvMode, loadB1Condition, false,
                             DTYPE_SCALE0, FORMAT_SCALE0, ExtendConvTransposeY1Type, DTYPE_SCALE1, FORMAT_SCALE1>);
    }
}
#else
template <uint8_t loadB2Condition, uint8_t kernelSplitMode, uint8_t groupConvMode, bool isBasicBlockTiling,
          uint8_t loadB1Condition>
__global__ __aicore__ void extend_conv_transpose(GM_ADDR input_size, GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                                 GM_ADDR scale0, GM_ADDR y0, GM_ADDR workSpace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

#if __CUBE_VECTOR_FUSION_ONLY__
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif

    if (tilingData.initOutputFlag == static_cast<int32_t>(InitOutputFlag::L0_INIT)) {
        Conv3dDxInitOutput<DTYPE_Y> opInitOutput0;
        opInitOutput0.Init(y0, tilingData);
        opInitOutput0.Process(y0);
        opInitOutput0.Destroy();
    }

#if __CUBE_VECTOR_FUSION_ONLY__
    if (tilingData.enableVecTrans) {
        // VecTranspose
        EXTEND_CONV_TRANSPOSE_RUN_OP_VECTRANSPOSE(DxVecTranspose::Conv3dDxVecTranspose<DTYPE_FILTER>);
    }
#else
    if ASCEND_IS_AIV {
        if (tilingData.enableVecTrans) {
            // VecTranspose
            EXTEND_CONV_TRANSPOSE_RUN_OP_VECTRANSPOSE(DxVecTranspose::Conv3dDxVecTranspose<DTYPE_FILTER>);
        }
    }
#endif

    if constexpr (kernelSplitMode == TPL_NO_SPLIT_KERNEL && groupConvMode == TPL_GROUP_MODE_ORIGIN &&
                  isBasicBlockTiling == true && loadB1Condition == TPL_SMALL_KERNEL) {
        EXTEND_CONV_TRANSPOSE_RUN_OP(
            Conv3dDxSmallKernel<DTYPE_FILTER, FORMAT_FILTER, DTYPE_X, FORMAT_X, DTYPE_Y, FORMAT_Y, DTYPE_BIAS,
                                FORMAT_BIAS, loadB2Condition, kernelSplitMode, groupConvMode, loadB1Condition, false,
                                DTYPE_SCALE0, FORMAT_SCALE0>);
        return;
    }

    if constexpr (kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
        EXTEND_CONV_TRANSPOSE_RUN_OP(
            Conv3dDxKsBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_X, FORMAT_X, DTYPE_Y, FORMAT_Y, DTYPE_BIAS,
                            FORMAT_BIAS, loadB2Condition, kernelSplitMode, groupConvMode, loadB1Condition, false,
                            DTYPE_SCALE0, FORMAT_SCALE0>);
    } else if constexpr ((isBasicBlockTiling == true) && (loadB1Condition == TPL_VEC_TO_L1_C04)) {
        EXTEND_CONV_TRANSPOSE_RUN_OP(
            Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_X, FORMAT_X, DTYPE_Y, FORMAT_Y, DTYPE_BIAS,
                             FORMAT_BIAS, loadB2Condition, kernelSplitMode, groupConvMode, TPL_GM_TO_L1, true,
                             DTYPE_SCALE0, FORMAT_SCALE0>);
    } else {
        EXTEND_CONV_TRANSPOSE_RUN_OP(
            Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_X, FORMAT_X, DTYPE_Y, FORMAT_Y, DTYPE_BIAS,
                             FORMAT_BIAS, loadB2Condition, kernelSplitMode, groupConvMode, loadB1Condition, false,
                             DTYPE_SCALE0, FORMAT_SCALE0>);
    }
}
#endif