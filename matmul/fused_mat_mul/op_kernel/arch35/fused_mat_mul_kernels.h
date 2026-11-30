/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fused_mat_mul_impl.h"

#if (defined(__NPU_ARCH__) &&                                                                           \
     (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)) || \
    __FIXED_POINT_ONLY_CUBE_TO_L0C__
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__
template <int LOADMODE, int SPLITCOREMODE, int FIXOPTI, int MIXND2NZ, int SPECIALOPT, int FP32ADDMM, int IS_BATCH,
          int BMM_L1_FULL, int BMM_MULTI, int BMM_LOAD, int BMM_OUT, int BMM_MIX>
#else
template <int8_t API_LEVEL, int8_t TRANS_MODEL, int8_t BATCH_ITER_MODEL, int8_t MODEL, int8_t FULL_LOAD,
          int8_t L0C2OUT_MODEL, int8_t OPTYPE, int8_t INNER_PRECISE>
#endif
__global__ __aicore__ void fused_mat_mul(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                         GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__
    FusedMatMulA2<LOADMODE, SPLITCOREMODE, FIXOPTI, MIXND2NZ, SPECIALOPT, FP32ADDMM, IS_BATCH, BMM_L1_FULL, BMM_MULTI,
                  BMM_LOAD, BMM_OUT, BMM_MIX>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingGM);
#else
    FusedMatMulArch35<API_LEVEL, TRANS_MODEL, BATCH_ITER_MODEL, MODEL, FULL_LOAD, L0C2OUT_MODEL, OPTYPE, INNER_PRECISE>(
        x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingGM);
#endif
}
#endif
#pragma once

template <int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t OPTYPE, int8_t INNER_PRECISE, typename LayoutX1,
          typename LayoutX2>
__aicore__ inline void FusedMatMulBasicMm(const FusedMatMulKernelArgs& args)
{
    constexpr uint64_t fusedOpType = GetFusedMatMulOpType<OPTYPE>();
    if constexpr (OPTYPE == F_OPTYPE_GELU_ERF || OPTYPE == F_OPTYPE_GELU_TANH) {
        static_assert(FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY,
                      "GELU MM only supports non-full-load on-the-fly output");
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, args.tilingGM);
        MatmulV3Advanced::MatMulGeluMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2,
                                                           layout::RowMajorAlign, fusedOpType>(
            args.x1GM, args.x2GM, args.biasGM, args.yGM, args.userWorkspaceGM, tilingData);
    } else {
        static_assert(
            OPTYPE != F_OPTYPE_NONE || (FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY),
            "empty op type only supports basic non-full-load on-the-fly output");
        constexpr bool isAddMul = fusedOpType == OP_TYPE_ADD || fusedOpType == OP_TYPE_MUL;
        constexpr uint64_t fullLoadMode = FULL_LOAD == MAT_MUL_A_FULL_LOAD ? A_FULL_LOAD_MODE :
                                          FULL_LOAD == MAT_MUL_B_FULL_LOAD ? B_FULL_LOAD_MODE :
                                                                             MAT_MUL_NO_FULL_LOAD;
        static_assert(
            FULL_LOAD == MAT_MUL_NO_FULL_LOAD || FULL_LOAD == MAT_MUL_A_FULL_LOAD || FULL_LOAD == MAT_MUL_B_FULL_LOAD,
            "unsupported basic MM full-load mode");
        static_assert(
            L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY ||
                ((FULL_LOAD == MAT_MUL_NO_FULL_LOAD || FULL_LOAD == MAT_MUL_B_FULL_LOAD) &&
                 L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) ||
                (isAddMul && FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE),
            "unsupported basic MM output mode");

        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, args.tilingGM);
        if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
            if constexpr (isAddMul) {
                MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1,
                                                             LayoutX2, layout::RowMajor, fullLoadMode, fusedOpType>(
                    args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM, tilingData, 0, args.x3GM);
            } else {
                MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1,
                                                             LayoutX2, layout::RowMajor, fullLoadMode, fusedOpType>(
                    args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM, tilingData);
            }
        } else if constexpr (isAddMul) {
            MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2,
                                                           layout::RowMajor, fullLoadMode, fusedOpType, INNER_PRECISE>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, args.x3GM, tilingData);
        } else {
            MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2,
                                              layout::RowMajor, fullLoadMode, fusedOpType>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, nullptr, tilingData);
        }
    }
}

template <int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t OPTYPE, int8_t INNER_PRECISE, bool aTran, bool bTran,
          typename layoutA, typename layoutB, typename layoutC>
__aicore__ inline void FusedMatMulTensorMm(const FusedMatMulKernelArgs& args)
{
    static_assert(OPTYPE != F_OPTYPE_NONE || (FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY),
                  "empty op type only supports the basic non-full-load on-the-fly template");
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, args.tilingGM);
    if constexpr (OPTYPE == F_OPTYPE_SIGMOID) {
        static_assert(FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE,
                      "Sigmoid only supports the Blaze Tensor Fixpipe template");
        FusedMatMulAdvanced::FusedMatMulSigmoidAswBasicKernel<DTYPE_X1, DTYPE_BIAS, aTran, bTran>(
            args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM, tilingData);
    } else if constexpr (OPTYPE == F_OPTYPE_ADD || OPTYPE == F_OPTYPE_MUL) {
        FusedMatMulAdvanced::FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aTran, bTran, OPTYPE,
                                                     INNER_PRECISE, L0C2OUT_MODEL, FULL_LOAD>(
            args.x1GM, args.x2GM, args.biasGM, args.x3GM, args.yGM, args.workspaceGM, tilingData);
    } else if constexpr (OPTYPE == F_OPTYPE_RELU || OPTYPE == F_OPTYPE_NONE) {
        static_assert(
            FULL_LOAD == MAT_MUL_NO_FULL_LOAD || FULL_LOAD == MAT_MUL_A_FULL_LOAD || FULL_LOAD == MAT_MUL_B_FULL_LOAD,
            "unsupported Tensor MM full-load mode");
        static_assert(L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY ||
                          (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE && FULL_LOAD != MAT_MUL_A_FULL_LOAD),
                      "unsupported Tensor MM output mode");
        if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
            MatmulV3Advanced::MatMulBasicKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                                MAT_MUL_NO_FULL_LOAD, OPTYPE>(args.x1GM, args.x2GM, args.biasGM,
                                                                              args.yGM, nullptr, tilingData);
        } else if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
            MatmulV3Advanced::MatMulFixpipeOptiTensorKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB,
                                                            layoutC, MAT_MUL_NO_FULL_LOAD, L0C2OUT_MODEL, OPTYPE>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM, tilingData);
        } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
            MatmulV3Advanced::MatMulAL1FullLoadKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB,
                                                      layoutC, A_FULL_LOAD_MODE, OPTYPE>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, nullptr, tilingData);
        } else if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
            MatmulV3Advanced::MatMulBL1FullLoadKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB,
                                                      layoutC, B_FULL_LOAD_MODE, MAT_MUL_ON_THE_FLY, OPTYPE>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, nullptr, tilingData);
        } else {
            MatmulV3Advanced::MatMulBL1FullLoadKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB,
                                                      layoutC, B_FULL_LOAD_MODE, MAT_MUL_1V2_ND_ALIG_FIXPIPE, OPTYPE>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM, tilingData);
        }
    } else {
        static_assert(AscendC::Std::always_false_v<decltype(OPTYPE)>, "unsupported Tensor MM op type");
    }
}
