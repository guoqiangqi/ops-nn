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
__aicore__ inline void FusedMatMulBasicBmm(const FusedMatMulKernelArgs& args)
{
    static_assert(
        OPTYPE == F_OPTYPE_NONE || OPTYPE == F_OPTYPE_RELU || OPTYPE == F_OPTYPE_ADD || OPTYPE == F_OPTYPE_MUL,
        "unsupported basic BMM op type");
    static_assert(OPTYPE != F_OPTYPE_NONE || FULL_LOAD == MAT_MUL_NO_FULL_LOAD,
                  "empty op type only supports non-full-load BMM");
    constexpr uint64_t fusedOpType = GetFusedMatMulOpType<OPTYPE>();
    constexpr bool isAddMul = fusedOpType == OP_TYPE_ADD || fusedOpType == OP_TYPE_MUL;
    constexpr uint64_t fullLoadMode = FULL_LOAD == MAT_MUL_A_FULL_LOAD ? A_FULL_LOAD_MODE :
                                      FULL_LOAD == MAT_MUL_B_FULL_LOAD ? B_FULL_LOAD_MODE :
                                                                         MAT_MUL_NO_FULL_LOAD;
    static_assert(
        FULL_LOAD == MAT_MUL_NO_FULL_LOAD || FULL_LOAD == MAT_MUL_A_FULL_LOAD || FULL_LOAD == MAT_MUL_B_FULL_LOAD,
        "unsupported basic BMM full-load mode");
    static_assert(L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY, "basic BMM only supports on-the-fly output");

    // Non-full-load BMM and full-load BMM use different tiling structures.
    if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
        GET_TILING_DATA_WITH_STRUCT(FusedMatMulTilingData, tilingData, args.tilingGM);
        const auto& batchTilingData = tilingData.matMulTilingData;
        if constexpr (isAddMul) {
            MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2,
                                                           layout::RowMajor, FULL_LOAD, fusedOpType, INNER_PRECISE>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, args.x3GM, batchTilingData.matMulTilingData,
                batchTilingData.batchDimAll, batchTilingData.batchX3);
        } else {
            MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2,
                                              layout::RowMajor, fullLoadMode, fusedOpType>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM, batchTilingData.matMulTilingData,
                batchTilingData.batchDimAll);
        }
    } else {
        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, args.tilingGM);
        if constexpr (isAddMul) {
            MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2,
                                                           layout::RowMajor, FULL_LOAD, fusedOpType, INNER_PRECISE>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, args.x3GM, tilingData.matMulTilingData,
                tilingData.batchDimAll, tilingData.batchX3);
        } else {
            MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2,
                                              layout::RowMajor, fullLoadMode, fusedOpType>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM, tilingData.matMulTilingData,
                tilingData.batchDimAll);
        }
    }
}

template <int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t OPTYPE, int8_t INNER_PRECISE, typename LayoutX1,
          typename LayoutX2>
__aicore__ inline void FusedMatMulIterBatch(const FusedMatMulKernelArgs& args)
{
    static_assert(FULL_LOAD == MAT_MUL_NO_FULL_LOAD, "IterBatch only supports non-full-load output");
    static_assert(OPTYPE == F_OPTYPE_RELU || OPTYPE == F_OPTYPE_ADD || OPTYPE == F_OPTYPE_MUL,
                  "unsupported IterBatch op type");
    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, args.tilingGM);
    if constexpr (OPTYPE == F_OPTYPE_RELU) {
        constexpr MatMulL0C2Out outputMode = L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY ? MatMulL0C2Out::ON_THE_FLY :
                                                                                   MatMulL0C2Out::ND_FIXPIPE_1_2;
        static_assert(L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY || L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE,
                      "unsupported relu IterBatch output mode");
        BatchMatMulActIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2, layout::RowMajor,
                                      outputMode, OPTYPE>(args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM,
                                                          tilingData);
    } else {
        static_assert(L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE, "unsupported add/mul IterBatch output mode");
        BatchMatMulActIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2, layout::RowMajor,
                                      MatMulL0C2Out::ND_FIXPIPE_1_2, OPTYPE, INNER_PRECISE>(
            args.x1GM, args.x2GM, args.biasGM, args.yGM, args.x3GM, tilingData);
    }
}

template <int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t OPTYPE, int8_t INNER_PRECISE, typename LayoutX1,
          typename LayoutX2>
__aicore__ inline void FusedMatMulMergeBatch(const FusedMatMulKernelArgs& args)
{
    static_assert(FULL_LOAD == MAT_MUL_NO_FULL_LOAD, "MergeBatch only supports non-full-load output");
    static_assert(OPTYPE == F_OPTYPE_RELU || OPTYPE == F_OPTYPE_ADD || OPTYPE == F_OPTYPE_MUL,
                  "unsupported MergeBatch op type");
    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3MergeBatchBasicTilingData, tilingData, args.tilingGM);
    if constexpr (OPTYPE == F_OPTYPE_RELU) {
        static_assert(L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY, "unsupported relu MergeBatch output mode");
        BatchMatMulActMergeBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2, layout::RowMajor,
                                       OPTYPE>(args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM,
                                               tilingData);
    } else {
        static_assert(L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE, "unsupported add/mul MergeBatch output mode");
        BatchMatMulActMergeBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2, layout::RowMajor,
                                       OPTYPE, MERGE_BATCH_FIXPIPE_1V2, INNER_PRECISE>(
            args.x1GM, args.x2GM, args.biasGM, args.yGM, args.workspaceGM, tilingData, args.x3GM);
    }
}

template <int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t OPTYPE, typename layoutA, typename layoutB, typename layoutC>
__aicore__ inline void FusedMatMulTensorBmm(const FusedMatMulKernelArgs& args)
{
    static_assert(OPTYPE != F_OPTYPE_NONE || (FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY),
                  "empty op type only supports the basic non-full-load on-the-fly template");
    if constexpr (OPTYPE == F_OPTYPE_SCALE_ADD) {
        static_assert(FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE,
                      "Tensor scale_add requires non-full-load Fixpipe 1V2 output");
        GET_TILING_DATA_WITH_STRUCT(FusedMatMulTilingData, tilingData, args.tilingGM);
        FusedMatMulAdvanced::FusedMatMulWithScaleAddAswBasicKernel<DTYPE_X1>(args.x1GM, args.x2GM, args.x3GM, args.yGM,
                                                                             args.workspaceGM, tilingData);
    } else if constexpr (OPTYPE == F_OPTYPE_RELU || OPTYPE == F_OPTYPE_NONE) {
        static_assert(
            FULL_LOAD == MAT_MUL_NO_FULL_LOAD || FULL_LOAD == MAT_MUL_A_FULL_LOAD || FULL_LOAD == MAT_MUL_B_FULL_LOAD,
            "unsupported Tensor BMM full-load mode");
        static_assert(L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY, "Tensor BMM only supports on-the-fly output");
        if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
            GET_TILING_DATA_WITH_STRUCT(FusedMatMulTilingData, tilingData, args.tilingGM);
            const auto& batchTilingData = tilingData.matMulTilingData;
            MatmulV3Advanced::MatMulBasicKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                                MAT_MUL_NO_FULL_LOAD, OPTYPE>(
                args.x1GM, args.x2GM, args.biasGM, args.yGM, nullptr, batchTilingData.matMulTilingData,
                batchTilingData.batchDimAll);
        } else {
            GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, args.tilingGM);
            if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                MatmulV3Advanced::MatMulAL1FullLoadKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB,
                                                          layoutC, A_FULL_LOAD_MODE, OPTYPE>(
                    args.x1GM, args.x2GM, args.biasGM, args.yGM, nullptr, tilingData.matMulTilingData,
                    tilingData.batchDimAll);
            } else {
                MatmulV3Advanced::MatMulBL1FullLoadKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB,
                                                          layoutC, B_FULL_LOAD_MODE, MAT_MUL_ON_THE_FLY, OPTYPE>(
                    args.x1GM, args.x2GM, args.biasGM, args.yGM, nullptr, tilingData.matMulTilingData,
                    tilingData.batchDimAll);
            }
        }
    } else {
        static_assert(AscendC::Std::always_false_v<decltype(OPTYPE)>, "unsupported Tensor BMM op type");
    }
}
