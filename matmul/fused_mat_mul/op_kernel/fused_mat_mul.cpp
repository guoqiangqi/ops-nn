/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_mat_mul.cpp
 * \brief
 */

#if defined(__DAV_C310__)
#include "./arch35/fused_mat_mul_tilingkey.h"
#include "./arch35/fused_mat_mul_tiling_data.h"
#include "include/matmul/kernel/kernel_matmul_mix.h"
#include "include/matmul/kernel/kernel_matmul.h"

using namespace Act;
using namespace Gemm;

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

template <int8_t TRANS_MODEL, int8_t OPTYPE>
__global__ __aicore__ void fused_mat_mul(
    GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    __gm__ uint8_t* user = AscendC::GetUserWorkspace(workspaceGM);

    REGISTER_TILING_DEFAULT(FusedMatMulTilingData);
    GET_TILING_DATA(tilingData, tilingGM);

    constexpr bool aTran = (TRANS_MODEL == 1 || TRANS_MODEL == 3);
    constexpr bool bTran = (TRANS_MODEL == 2 || TRANS_MODEL == 3);

    using aLayout = std::conditional_t<aTran, layout::ColumnMajor, layout::RowMajor>;
    using bLayout = std::conditional_t<bTran, layout::ColumnMajor, layout::RowMajor>;

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if constexpr (OPTYPE == F_OPTYPE_NONE) {
        FusedEmptyMatMul<aLayout, bLayout>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingData);
    } else if constexpr (OPTYPE == F_OPTYPE_ADD) {
        FusedOneEleMatMul<aLayout, bLayout, FusionOpType::ADD>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingData);
    } else if constexpr (OPTYPE == F_OPTYPE_MUL) {
        FusedOneEleMatMul<aLayout, bLayout, FusionOpType::MUL>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingData);
    } else if constexpr (OPTYPE == F_OPTYPE_GELU_ERF) {
        FusedGeluMatMul<aLayout, bLayout, Block::GeluApproxiMate::ERF>(
            x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingData);
    } else if constexpr (OPTYPE == F_OPTYPE_GELU_TANH) {
        FusedGeluMatMul<aLayout, bLayout, Block::GeluApproxiMate::TANH>(
            x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingData);
    }
}

#endif