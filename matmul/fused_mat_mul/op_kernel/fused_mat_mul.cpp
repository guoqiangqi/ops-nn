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
 * \file fused_mat_mul.cpp
 * \brief
 */

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 5102)
#include "../mat_mul_v3/mat_mul_v3_common.h"                                     // 鍏辨湁,BLOCK_SIZE绛夊畾涔?
#include "./arch35/fused_mat_mul_tilingkey.h"                                    // 鍏辨湁,tilingKey妯℃澘鍙傛暟
#include "../mat_mul_v3/arch35/mat_mul_tiling_data.h"                            // 鍏辨湁,tilingData瀹氫箟

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "./arch35/fused_mat_mul_tiling_data.h"                   // 3510鐙湁,FusedMatMulTilingData鐨勫畾涔?
#include "cmct/kernel/kernel_matmul_mix.h"                        // 3510鐙湁,KernelMatmulMix绫?
#include "cmct/kernel/kernel_matmul.h"                            // 3510鐙湁,KernelMatmul绫?
#include "cmct/kernel/kernel_matmul_iterbatch.h"                  // 娌℃湁鐢ㄥ埌,纭鍚庡彲鍒犻櫎
#include "cmct/kernel/kernel_matmul_mix_without_que.h"            // 娌℃湁鐢ㄥ埌,纭鍚庡彲鍒犻櫎
#include "../mat_mul_v3/arch35/mat_mul_streamk_basic_cmct.h"      // 3510鐙湁,浣庨樁API瀹炵幇,MM,streamK妯℃澘
#include "../mat_mul_v3/arch35/mat_mul_mix_basic_cmct.h"          // 3510鐙湁,浣庨樁API瀹炵幇,MM,MixWithoutQue妯℃澘
#include "./arch35/fused_mat_mul_gelu_basic_cmct.h"               // 3510鐙湁,浣庨樁API瀹炵幇,MM+GELU,MixWithoutQue妯℃澘
#include "../mat_mul_v3/arch35/mat_mul_fixpipe_opti_basic_cmct.h" // 3510鐙湁,浣庨樁API瀹炵幇,FixpipeOpti妯℃澘
#include "../mat_mul_v3/arch35/mat_mul_input_k_eq_zero_clear_output.h" // 3510鐙湁,K=0娓呴浂杈撳嚭
#include "./arch35/fused_mat_mul_input_k_eq_zero_copy_x3.h"       // 3510 K=0 add returns x3
#include "./arch35/fused_mat_mul_add_mul_basic_cmct.h"            // 3510鐙湁,浣庨樁API瀹炵幇,MM+ADD/MUL,MixWithoutQue fp32妯℃澘
#include "cmct/utils/precision_utils.h"                            // MmadOutType_t type trait
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#include "../batch_mat_mul_v3/arch35/batch_mat_mul_v3_asw_kernel_advanced.h" // 5102鐙湁,楂橀樁API瀹炵幇,BMM,aswt妯℃澘
#endif

#include "../batch_mat_mul_v3/arch35/batch_mat_mul_v3_iterbatch_basicapi_cmct.h" // 鍏辨湁,浣庨樁API瀹炵幇,BMM,iterbatch妯℃澘
#include "../mat_mul_v3/arch35/mat_mul_pingpong_basic_cmct.h"                    // 鍏辨湁,浣庨樁API瀹炵幇,MM/BMM,aswt妯℃澘
#include "../batch_mat_mul_v3/arch35/batch_mat_mul_v3_mergebatch_basicapi_cmct.h"

using namespace Cmct;
using namespace Gemm;
using namespace AscendC;

#ifndef DTYPE_BIAS
#define DTYPE_BIAS half
#endif

#ifndef FORMAT_FRACTAL_NZ
#define FORMAT_FRACTAL_NZ
#endif

#if defined(FORMAT_X1) && FORMAT_X1 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x1 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x1 = CubeFormat::ND;
#endif

#if defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x2 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x2 = CubeFormat::ND;
#endif

#if defined(FORMAT_Y) && FORMAT_Y == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_y = CubeFormat::NZ;
#else
constexpr CubeFormat format_y = CubeFormat::ND;
#endif

#if defined(FORMAT_X3) && FORMAT_X3 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x3 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x3 = CubeFormat::ND;
#endif

using L1TileShape = AscendC::Shape<_256, _256, _256>;
using L0TileShape = AscendC::Shape<_256, _256, _64>;

enum class FusionOpType : uint8_t
{
    ADD,
    MUL,
    GELU,
    GELU_ERF
};

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#define BMMV3_IMPL_CLASS_COMMON_TRNAS(transA, transB, templateClass, ...)                \
    do {                                                                                 \
        GET_TILING_DATA(tilingData, tilingGM);                                           \
        using cType = MatmulType<AscendC::TPosition::GM, format_y, DTYPE_Y>;             \
        using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_BIAS>; \
        TPipe pipe;                                                                      \
        using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, transA>;   \
        using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, transB>;   \
        templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                    \
        op.Init(x1GM, x2GM, yGM, biasGM, nullptr, user, &tilingData, &pipe);             \
        op.Process();                                                                    \
    } while (0)

__aicore__ inline constexpr MatmulConfig GetCfgRelu()
{
    auto cfg = MM_CFG_NO_PRELOAD;
    cfg.enableRelu = true;
    return cfg;
}

constexpr MatmulConfig MM_CFG_NO_PRELOAD_RELU = GetCfgRelu();
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
template <typename MatmulKernel, typename BlockMmadArgs, typename BlockEpilogueArgs>
__aicore__ void inline KernelFunc(
    const FusedMatMulTilingData& tilingData, const BlockMmadArgs& mmadArgs, const BlockEpilogueArgs& epilogueArgs,
    GM_ADDR workspaceGM)
{
    using Arguments = typename MatmulKernel::Arguments;
    using Params = typename MatmulKernel::Params;
    MatmulShape shape{tilingData.M, tilingData.N, tilingData.K, 1};
    Arguments args = {
        shape,       // problem shape
        mmadArgs,    // mmad args
        epilogueArgs // epilogue args
    };
    Params params = MatmulKernel::InitParams(args, workspaceGM);
    AscendC::TPipe tPipe;
    MatmulKernel op;
    op(params);
}

template <typename LayoutX1, typename LayoutX2>
__aicore__ void inline FusedEmptyMatMul(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR workspaceGM,
    const FusedMatMulTilingData& tilingData)
{
    using BlockMmad = Block::BlockMmadBuilder<
        DTYPE_X1, LayoutX1, DTYPE_X2, LayoutX2, DTYPE_Y, layout::RowMajor, DTYPE_BIAS, layout::RowMajor, L1TileShape,
        L0TileShape, IterateKScheduler, MatmulMultiBlockWithLayout<>>;
    using MmadArgs = typename BlockMmad::Arguments;
    MmadArgs mmadArgs{x1GM, x2GM, yGM, biasGM};

    using Epilogue = Block::BlockEpilogueEmpty;
    using EpilogueArgs = typename Epilogue::Arguments;
    EpilogueArgs epilogueArgs{};
    using MatmulKernel = Kernel::KernelMatmul<MatmulShape, BlockMmad, Epilogue, IterateKScheduler>;
    KernelFunc<MatmulKernel, MmadArgs, EpilogueArgs>(tilingData, mmadArgs, epilogueArgs, workspaceGM);
}

template <typename LayoutX1, typename LayoutX2, FusionOpType optype>
__aicore__ void inline FusedOneEleMatMul(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR workspaceGM,
    const FusedMatMulTilingData& tilingData)
{
    using MmadOutType = typename MmadOutType_t<DTYPE_Y>::type;
    using BlockMmad = Block::BlockMmadBuilder<
        DTYPE_X1, LayoutX1, DTYPE_X2, LayoutX2, MmadOutType, layout::RowMajorAlign, DTYPE_BIAS, layout::RowMajor,
        L1TileShape, L0TileShape, IterateKScheduler, MatmulMultiBlockWithLayout<>>;
    using MmadArgs = typename BlockMmad::Arguments;
    MmadArgs mmadArgs{x1GM, x2GM, yGM, biasGM};
    if constexpr (optype == FusionOpType::ADD) {
        using Epilogue = Block::BlockEpilogue<L0TileShape, DTYPE_Y, MmadOutType, Block::FusionAdd<MmadOutType, DTYPE_Y>>;
        using EpilogueArgs = typename Epilogue::Arguments;
        EpilogueArgs epilogueArgs{yGM, {x3GM}};
        using MatmulKernel = Kernel::KernelMatmulMix<MatmulShape, BlockMmad, Epilogue, IterateKScheduler>;
        KernelFunc<MatmulKernel, MmadArgs, EpilogueArgs>(tilingData, mmadArgs, epilogueArgs, workspaceGM);
    } else if constexpr (optype == FusionOpType::MUL) {
        using Epilogue = Block::BlockEpilogue<L0TileShape, DTYPE_Y, MmadOutType, Block::FusionMul<MmadOutType, DTYPE_Y>>;
        using EpilogueArgs = typename Epilogue::Arguments;
        EpilogueArgs epilogueArgs{yGM, {x3GM}};
        using MatmulKernel = Kernel::KernelMatmulMix<MatmulShape, BlockMmad, Epilogue, IterateKScheduler>;
        KernelFunc<MatmulKernel, MmadArgs, EpilogueArgs>(tilingData, mmadArgs, epilogueArgs, workspaceGM);
    }
}

#endif
template <
    int8_t API_LEVEL, int8_t TRANS_MODEL, int8_t BATCH_ITER_MODEL, int8_t MODEL, int8_t FULL_LOAD, int8_t L0C2OUT_MODEL,
    int8_t OPTYPE>
__global__ __aicore__ void fused_mat_mul(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    __gm__ uint8_t* user = AscendC::GetUserWorkspace(workspaceGM);

    constexpr bool aTran = (TRANS_MODEL == 1 || TRANS_MODEL == 3);
    constexpr bool bTran = (TRANS_MODEL == 2 || TRANS_MODEL == 3);
    using aLayout = std::conditional_t<aTran, layout::ColumnMajor, layout::RowMajor>;
    using bLayout = std::conditional_t<bTran, layout::ColumnMajor, layout::RowMajor>;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    REGISTER_TILING_DEFAULT(FusedMatMulTilingData);
    if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL) { // 鍩虹API
        if constexpr (OPTYPE == F_OPTYPE_NONE) { // opType=empty
            if constexpr (BATCH_ITER_MODEL == MAT_MUL_MERGE_BATCH) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3MergeBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActMergeBatchKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        F_OPTYPE_NONE>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_ITER_BATCH_SINGLE_BIAS) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor>(
                        x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ND_FIXPIPE_1_2>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH && MODEL == MAT_MUL_BASIC) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                    if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            A_FULL_LOAD_MODE, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            A_FULL_LOAD_MODE, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MatMulL0C2Out::ON_THE_FLY, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MatMulL0C2Out::ON_THE_FLY, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    }
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else {
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_16CAST32) { // 鏂板opType=16cast32鍦烘櫙 kernel鍚宱pType=empty
            if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    // 浠呮敮鎸?on the fly
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            A_FULL_LOAD_MODE, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                    MatMulStreamKActKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ON_THE_FLY, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                    MatMulStreamKActKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else {
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_RELU) { // Relu
            if constexpr (BATCH_ITER_MODEL == MAT_MUL_MERGE_BATCH) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3MergeBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActMergeBatchKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        F_OPTYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_ITER_BATCH_SINGLE_BIAS) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ON_THE_FLY, F_OPTYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ND_FIXPIPE_1_2, F_OPTYPE_RELU>(
                        x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH && MODEL == MAT_MUL_BASIC) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                    if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            A_FULL_LOAD_MODE, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    // 浠呮敮鎸?on the fly
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            A_FULL_LOAD_MODE, OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MatMulL0C2Out::ON_THE_FLY, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MatMulL0C2Out::ON_THE_FLY, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    }
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData,
                            tilingData.batchDimAll);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else {
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_GELU_ERF || OPTYPE == F_OPTYPE_GELU_TANH) { // Gelu
            if constexpr (MODEL == MAT_MUL_BASIC && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                          L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                // Gelu褰撳墠浠呮敮鎸丅ASIC妯℃澘
                GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                if constexpr (OPTYPE == F_OPTYPE_GELU_ERF) {
                    MatmulV3Advanced::MatMulGeluMixWithoutQueActKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajorAlign,
                        OP_TYPE_GELU_ERF>(x1GM, x2GM, biasGM, yGM, tilingData);
                } else {
                    MatmulV3Advanced::MatMulGeluMixWithoutQueActKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajorAlign,
                        OP_TYPE_GELU_TANH>(x1GM, x2GM, biasGM, yGM, tilingData);
                }
            } else {
                // 涓嶆敮鎸侀潪Basic
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_ADD) { // Add
            if constexpr (MODEL == MAT_MUL_K_EQUAL_ZERO && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                          L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                GET_TILING_DATA_WITH_STRUCT(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
                // K=0鏃讹紝MatMul缁撴灉涓?锛孉dd鍒嗘敮鐩存帴杩斿洖x3
                MatmulV3Advanced::MatMulInputKEqZeroCopyX3ToOutput<DTYPE_Y>(x3GM, yGM, tilingData);
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_ITER_BATCH_SINGLE_BIAS) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ND_FIXPIPE_1_2, F_OPTYPE_ADD>(x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY || L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
MatmulV3Advanced::MatMulAddMixWithoutQueActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD>(x1GM, x2GM, biasGM, yGM, user, tilingData, 0, x3GM);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulAddMixWithoutQueActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            A_FULL_LOAD_MODE>(x1GM, x2GM, biasGM, yGM, user, tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulAddMixWithoutQueActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE>(x1GM, x2GM, biasGM, yGM, user, tilingData, 0, x3GM);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                    MatMulStreamKActKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ON_THE_FLY, OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 1, x3GM);
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                    MatMulStreamKActKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 1, x3GM);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else { // 涓嶆敮鎸侀潪Basic銆丼TREAM_K
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_MUL) { // Mul
            if constexpr (MODEL == MAT_MUL_K_EQUAL_ZERO && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                          L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                TPipe pipe;
                GET_TILING_DATA_WITH_STRUCT(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
                // K=0鏃讹紝杈撳嚭鍏?
                MatmulV3Advanced::MatMulInputKEqZeroClearOutput(biasGM, yGM, tilingData);
            } else if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY || L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulMulMixWithoutQueActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD>(x1GM, x2GM, biasGM, yGM, user, tilingData, 0, x3GM);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            MAT_MUL_NO_FULL_LOAD, OP_TYPE_MUL>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulMulMixWithoutQueActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            A_FULL_LOAD_MODE>(x1GM, x2GM, biasGM, yGM, user, tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulMulMixWithoutQueActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE>(x1GM, x2GM, biasGM, yGM, user, tilingData, 0, x3GM);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<
                            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                            B_FULL_LOAD_MODE, OP_TYPE_MUL>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                    MatMulStreamKActKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ON_THE_FLY, OP_TYPE_MUL>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 1, x3GM);
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                    MatMulStreamKActKernel<
                        DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                        MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_MUL>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 1, x3GM);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else { // 涓嶆敮鎸侀潪Basic銆丼TREAM_K
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        }
    } else { // 楂橀樁API
        if constexpr (
            MODEL == MAT_MUL_K_EQUAL_ZERO &&
            (OPTYPE == F_OPTYPE_RELU || OPTYPE == F_OPTYPE_NONE || OPTYPE == F_OPTYPE_GELU_ERF ||
             OPTYPE == F_OPTYPE_GELU_TANH) &&
            FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
            TPipe pipe;
            GET_TILING_DATA_WITH_STRUCT(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulInputKEqZeroClearOutput(biasGM, yGM, tilingData);
        }
    }
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
    REGISTER_TILING_DEFAULT(BatchMatMulV3TilingData);
    if constexpr (OPTYPE == F_OPTYPE_RELU && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY && MODEL == MAT_MUL_BASIC) {
        if constexpr ( // high, aswt, from bmmv3
            API_LEVEL == MAT_MUL_HIGH_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
            BMMV3_IMPL_CLASS_COMMON_TRNAS(
                aTran, bTran, BatchMatMulV3Advanced::BatchMatMulAswKernel, BatchMatMulV3Advanced::BatchMatMulAswBlock,
                MM_CFG_NO_PRELOAD_RELU);
        } else if constexpr ( // basic, aswt, from bmmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor, MAT_MUL_NO_FULL_LOAD,
                OP_TYPE_RELU>(
                x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
        } else if constexpr ( // basic, aswt al1 fullload, from bmmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_A_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor, A_FULL_LOAD_MODE,
                OP_TYPE_RELU>(
                x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
        } else if constexpr ( // basic, aswt bl1 fullload, from bmmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor, B_FULL_LOAD_MODE,
                OP_TYPE_RELU>(
                x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
        } else if constexpr ( // basic, iterbatch, from bmmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_ITER_BATCH_SINGLE_BIAS) {
            GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
            BatchMatMulActIterBatchKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor, MatMulL0C2Out::ON_THE_FLY,
                F_OPTYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
        } else if constexpr ( // basic, aswt, from mmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor, MAT_MUL_NO_FULL_LOAD,
                OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
        } else if constexpr ( // basic, aswt al1 fullload, from mmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_A_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor, A_FULL_LOAD_MODE,
                OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
        } else if constexpr ( // basic, aswt bl1 fullload, from mmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor, B_FULL_LOAD_MODE,
                OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
        }
    }
#endif
}

#endif
