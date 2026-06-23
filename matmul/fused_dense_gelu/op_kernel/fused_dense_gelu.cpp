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
 * \file fused_dense_gelu.cpp
 * \brief
 */

#if defined(__DAV_C310__) || (__NPU_ARCH__ == 5102)
#include "./arch35/fused_mat_mul_tiling_data.h"
#include "./arch35/fused_mat_mul_tilingkey.h"
#include "cmct/kernel/kernel_matmul_mix_without_que.h"
#include "cmct/kernel/kernel_matmul_mix.h"
#include "cmct/kernel/kernel_matmul.h"
#include "../mat_mul_v3/arch35/mat_mul_tiling_data.h"
#include "../batch_mat_mul_v3/arch35/batch_mat_mul_v3_asw_kernel_advanced.h"
#include "../mat_mul_v3/arch35/mat_mul_pingpong_basic_cmct.h"
#include "../mat_mul_v3/arch35/mat_mul_streamk_basic_cmct.h"
#include "../mat_mul_v3/arch35/mat_mul_mix_basic_cmct.h"
#include "./arch35/fused_mat_mul_tilingkey.h"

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

#if (__NPU_ARCH__ == 5102)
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

#if defined(__DAV_C310__)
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
    using BlockMmad = Block::BlockMmadBuilder<
        DTYPE_X1, LayoutX1, DTYPE_X2, LayoutX2, DTYPE_Y, layout::RowMajorAlign, DTYPE_BIAS, layout::RowMajor,
        L1TileShape, L0TileShape, IterateKScheduler, MatmulMultiBlockWithLayout<>>;
    using MmadArgs = typename BlockMmad::Arguments;
    MmadArgs mmadArgs{x1GM, x2GM, yGM, biasGM};
    if constexpr (optype == FusionOpType::ADD) {
        using Epilogue = Block::BlockEpilogue<L0TileShape, DTYPE_Y, DTYPE_Y, Block::FusionAdd<DTYPE_Y, DTYPE_Y>>;
        using EpilogueArgs = typename Epilogue::Arguments;
        EpilogueArgs epilogueArgs{yGM, {x3GM}};
        using MatmulKernel = Kernel::KernelMatmulMix<MatmulShape, BlockMmad, Epilogue, IterateKScheduler>;
        KernelFunc<MatmulKernel, MmadArgs, EpilogueArgs>(tilingData, mmadArgs, epilogueArgs, workspaceGM);
    } else if constexpr (optype == FusionOpType::MUL) {
        using Epilogue = Block::BlockEpilogue<L0TileShape, DTYPE_Y, DTYPE_Y, Block::FusionMul<DTYPE_Y, DTYPE_Y>>;
        using EpilogueArgs = typename Epilogue::Arguments;
        EpilogueArgs epilogueArgs{yGM, {x3GM}};
        using MatmulKernel = Kernel::KernelMatmulMix<MatmulShape, BlockMmad, Epilogue, IterateKScheduler>;
        KernelFunc<MatmulKernel, MmadArgs, EpilogueArgs>(tilingData, mmadArgs, epilogueArgs, workspaceGM);
    }
}

template <typename LayoutX1, typename LayoutX2, Block::GeluApproxiMate mate>
__aicore__ void inline FusedGeluMatMul(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR workspaceGM,
    const FusedMatMulTilingData& tilingData)
{
    using BlockMmad = Block::BlockMmadBuilder<
        DTYPE_X1, LayoutX1, DTYPE_X2, LayoutX2, float, layout::RowMajorAlign, DTYPE_BIAS, layout::RowMajor, L1TileShape,
        L0TileShape, IterateKScheduler, MatmulMultiBlockWithLayout<>,
        Tile::TileCopy<Arch::Ascend910_95, Tile::CopyOutSplitMWithParams>>;
    using MmadArgs = typename BlockMmad::Arguments;
    MmadArgs mmadArgs{x1GM, x2GM, yGM, biasGM};
    using Epilogue = Block::BlockEpilogue<L0TileShape, DTYPE_Y, float, Block::FusionGelu<float, float, mate>>;
    using EpilogueArgs = typename Epilogue::Arguments;
    EpilogueArgs epilogueArgs{yGM, {nullptr}};
    using MatmulKernel = Kernel::KernelMatmulMix<MatmulShape, BlockMmad, Epilogue, IterateKScheduler>;
    KernelFunc<MatmulKernel, MmadArgs, EpilogueArgs>(tilingData, mmadArgs, epilogueArgs, workspaceGM);
}
#endif

#if defined(__DAV_C310__)
template <typename ALayout, typename BLayout, int8_t L0C2OUT_MODEL, int8_t OP_TYPE>
__aicore__ inline void RunStreamKAct(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR yGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
        MatMulStreamKActKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, ALayout, BLayout, layout::RowMajor,
            MatMulL0C2Out::ON_THE_FLY, OP_TYPE>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
        MatMulStreamKActKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, ALayout, BLayout, layout::RowMajor,
            MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
    } else {
        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
    }
}

template <typename ALayout, typename BLayout, int8_t MODEL, int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t OP_TYPE>
__aicore__ inline void RunBasicAct(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR yGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    if constexpr (MODEL == MAT_MUL_BASIC) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        MatmulV3Advanced::MatMulActKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, ALayout, BLayout, layout::RowMajor, FULL_LOAD, OP_TYPE>(
            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
    } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
        RunStreamKAct<ALayout, BLayout, L0C2OUT_MODEL, OP_TYPE>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingGM);
    } else {
        static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
    }
}

template <typename ALayout, typename BLayout, int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t OP_TYPE>
__aicore__ inline void RunBasicMix(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR tilingGM)
{
    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        MatmulV3Advanced::MatMulMixWithoutQueActKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, ALayout, BLayout, layout::RowMajor, FULL_LOAD, OP_TYPE>(
            x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
    } else {
        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
    }
}

template <typename ALayout, typename BLayout, int8_t MODEL, int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t OPTYPE>
__aicore__ inline void RunBasicApi(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    if constexpr (OPTYPE == F_OPTYPE_NONE) {
        RunBasicAct<ALayout, BLayout, MODEL, FULL_LOAD, L0C2OUT_MODEL, OP_TYPE_EMPTY>(
            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingGM);
    } else if constexpr (OPTYPE == F_OPTYPE_RELU) {
        RunBasicAct<ALayout, BLayout, MODEL, FULL_LOAD, L0C2OUT_MODEL, OP_TYPE_RELU>(
            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingGM);
    } else if constexpr (OPTYPE == F_OPTYPE_ADD) {
        RunBasicMix<ALayout, BLayout, FULL_LOAD, L0C2OUT_MODEL, OP_TYPE_ADD>(
            x1GM, x2GM, biasGM, x3GM, yGM, tilingGM);
    } else if constexpr (OPTYPE == F_OPTYPE_MUL) {
        RunBasicMix<ALayout, BLayout, FULL_LOAD, L0C2OUT_MODEL, OP_TYPE_MUL>(
            x1GM, x2GM, biasGM, x3GM, yGM, tilingGM);
    }
}

template <typename ALayout, typename BLayout, int8_t OPTYPE>
__aicore__ inline void RunAdvancedApi(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    GET_TILING_DATA(tilingData, tilingGM);
    if constexpr (OPTYPE == F_OPTYPE_GELU_ERF) {
        FusedGeluMatMul<ALayout, BLayout, Block::GeluApproxiMate::ERF>(
            x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingData);
    } else if constexpr (OPTYPE == F_OPTYPE_GELU_TANH) {
        FusedGeluMatMul<ALayout, BLayout, Block::GeluApproxiMate::TANH>(
            x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingData);
    }
}

template <int8_t API_LEVEL, int8_t TRANS_MODEL, int8_t MODEL, int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t OPTYPE>
__aicore__ inline void RunFusedDenseGeluDavC310(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    REGISTER_TILING_DEFAULT(FusedMatMulTilingData);
    constexpr bool aTran = (TRANS_MODEL == 1 || TRANS_MODEL == 3);
    constexpr bool bTran = (TRANS_MODEL == 2 || TRANS_MODEL == 3);
    using ALayout = std::conditional_t<aTran, layout::ColumnMajor, layout::RowMajor>;
    using BLayout = std::conditional_t<bTran, layout::ColumnMajor, layout::RowMajor>;

    if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL) {
        RunBasicApi<ALayout, BLayout, MODEL, FULL_LOAD, L0C2OUT_MODEL, OPTYPE>(
            x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingGM);
    } else {
        RunAdvancedApi<ALayout, BLayout, OPTYPE>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingGM);
    }
}
#endif

#if (__NPU_ARCH__ == 5102)
template <int8_t TRANS_MODEL, int8_t OPTYPE>
__aicore__ inline void RunFusedDenseGeluAscend5102(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR yGM, GM_ADDR tilingGM, __gm__ uint8_t* user)
{
    constexpr bool aTran = (TRANS_MODEL == 1 || TRANS_MODEL == 3);
    constexpr bool bTran = (TRANS_MODEL == 2 || TRANS_MODEL == 3);
    REGISTER_TILING_DEFAULT(BatchMatMulV3TilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if constexpr (OPTYPE == F_OPTYPE_RELU) {
        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3TilingData, tilingData, tilingGM);
        BMMV3_IMPL_CLASS_COMMON_TRNAS(
            aTran, bTran, BatchMatMulV3Advanced::BatchMatMulAswKernel, BatchMatMulV3Advanced::BatchMatMulAswBlock,
            MM_CFG_NO_PRELOAD_RELU);
    }
}
#endif

template <
    int8_t API_LEVEL, int8_t TRANS_MODEL, int8_t BATCH_ITER_MODEL, int8_t MODEL, int8_t FULL_LOAD,
    int8_t L0C2OUT_MODEL, int8_t OPTYPE>
__global__ __aicore__ void fused_dense_gelu(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    (void)BATCH_ITER_MODEL;
#if defined(__DAV_C310__)
    RunFusedDenseGeluDavC310<API_LEVEL, TRANS_MODEL, MODEL, FULL_LOAD, L0C2OUT_MODEL, OPTYPE>(
        x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingGM);
#endif

#if (__NPU_ARCH__ == 5102)
    __gm__ uint8_t* user = AscendC::GetUserWorkspace(workspaceGM);
    (void)x3GM;
    (void)workspaceGM;
    RunFusedDenseGeluAscend5102<TRANS_MODEL, OPTYPE>(x1GM, x2GM, biasGM, yGM, tilingGM, user);
#endif
}

#endif