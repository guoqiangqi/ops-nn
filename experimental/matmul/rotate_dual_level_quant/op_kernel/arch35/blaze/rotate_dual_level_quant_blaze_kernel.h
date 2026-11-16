/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include "kernel_operator.h"
#include "../rotate_dual_level_quant_tiling_data.h"

#if __has_include("blaze/gemm/kernel/kernel_rotate_dual_level_quant.h") && \
                  __has_include("blaze/epilogue/block/block_epilogue_rotate_dual_level_quant_level0.h")
#define ROTATE_DUAL_LEVEL_QUANT_HAS_INNER_KERNEL 1
#include "blaze/gemm/kernel/kernel_rotate_dual_level_quant.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_rotate_quant.h"
#include "blaze/epilogue/block/block_epilogue_rotate_quant.h"
#include "blaze/epilogue/block/block_epilogue_rotate_dual_level_quant_level0.h"
#include "tensor_api/tensor.h"
#include "adv_api/matmul/matmul.h"
#else
#define ROTATE_DUAL_LEVEL_QUANT_HAS_INNER_KERNEL 0
#endif

namespace RotateDualLevelQuantNS {
struct RowMajor {};

constexpr bool INNER_KERNEL_AVAILABLE = ROTATE_DUAL_LEVEL_QUANT_HAS_INNER_KERNEL != 0;
static_assert(!DEVICE_KERNEL_IMPLEMENTED || INNER_KERNEL_AVAILABLE,
              "Install the RotateDualLevelQuant ops-tensor headers before enabling device execution");

template <class XType, class YType, class Level0ScaleType, class Level1ScaleType, class CLayout,
          bool EnableGrouped = false>
__aicore__ inline void RotateDualLevelQuantBlazeKernel(GM_ADDR xGM, GM_ADDR rotationGM, GM_ADDR alphaGM,
                                                       GM_ADDR groupListGM, GM_ADDR yGM, GM_ADDR level0ScaleGM,
                                                       GM_ADDR level1ScaleGM, GM_ADDR userWorkspaceGM,
                                                       const RotateDualLevelQuantTilingData& data)
{
    static_assert(AscendC::IsSameType<XType, half>::value || AscendC::IsSameType<XType, bfloat16_t>::value,
                  "RotateDualLevelQuant requires FP16/BF16 x and rotation");
    static_assert(AscendC::IsSameType<YType, fp4x2_e2m1_t>::value || AscendC::IsSameType<YType, fp8_e4m3fn_t>::value ||
                      AscendC::IsSameType<YType, fp8_e5m2_t>::value,
                  "RotateDualLevelQuant requires FP4_E2M1/FP8_E4M3FN/FP8_E5M2 output");
    static_assert(AscendC::IsSameType<Level0ScaleType, float>::value, "level0_scale must be FP32");
    static_assert(sizeof(Level1ScaleType) == 1, "level1_scale must use one-byte E8M0 storage");

#if ROTATE_DUAL_LEVEL_QUANT_HAS_INNER_KERNEL
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using AMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, XType, false>;
    using BMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, XType, false>;
    using CMatmulType = AscendC::MatmulType<AscendC::TPosition::VECIN, CubeFormat::ND, bfloat16_t>;
    using BiasMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, Level1ScaleType>;
    using Policy = Blaze::Gemm::BlockRotateQuant<Blaze::Gemm::KernelRotateQuant>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<Policy, AMatmulType, CLayout, BMatmulType, CLayout, CMatmulType,
                                                    CLayout, BiasMatmulType, CLayout>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerRotateQuant<ProblemShape, EnableGrouped>;
    using Level0Epilogue = Blaze::Epilogue::Block::BlockEpilogueRotateDualLevelQuantLevel0<YType>;
    using Level1Epilogue = Blaze::Epilogue::Block::BlockEpilogueRotateQuant<bfloat16_t, YType, Level1ScaleType>;
    using MatmulKernel = Blaze::Gemm::Kernel::RotateDualLevelQuantKernel<ProblemShape, BlockMmad, BlockScheduler,
                                                                         Level0Epilogue, Level1Epilogue>;
    static_assert(MX_WORKSPACE_BYTES >= Level1Epilogue::NORMALIZED_WORKSPACE_BYTES,
                  "NN tiling must reserve the complete MX workspace");
    static_assert(ROTATION_TILE_ROWS <= Level1Epilogue::MAX_NORMALIZED_ROWS,
                  "NN row tile exceeds the existing MX buffer capacity");

    typename MatmulKernel::Params params{};
    params.problemShape = ProblemShape{data.M, data.N, data.rotK, data.rotationMatricesPerGroup};
    auto& mm = params.mmadParams;
    mm.aGmAddr = xGM;
    mm.bGmAddr = rotationGM;
    mm.alphaGMAddr = alphaGM;
    mm.problemShape = params.problemShape;
    mm.blockL1 = ProblemShape{data.mL1, data.nL1, data.kL1, 1};
    mm.blockL0 = ProblemShape{data.baseM, data.baseN, data.baseK, 1};
    mm.b = data.rotationMatricesPerGroup;

    auto& scheduler = params.schParams;
    scheduler.mL1 = data.mL1;
    scheduler.nL1 = data.nL1;
    scheduler.kL1 = data.kL1;
    scheduler.baseM = data.baseM;
    scheduler.baseN = data.baseN;
    scheduler.baseK = data.baseK;
    scheduler.nKRatio = data.rotationBlocksPerRow;
    scheduler.hasAlpha = data.hasAlpha;
    if constexpr (EnableGrouped) {
        params.groupParams.groupListGmAddr = groupListGM;
        params.groupParams.groupNum = data.groupNum;
        params.groupParams.groupListType = data.groupListType;
    }

    auto& level0 = params.level0Params;
    level0.scaleGmAddr = level0ScaleGM;
    level0.scalesPerRow = data.level0ScalesPerRow;
    level0.tileRows = data.mL1;
    level0.rotK = data.rotK;
    level0.collectUbOffset = data.collectUbOffset;
    level0.level0ScaleUbOffset = data.level0ScaleUbOffset;

    auto& level1 = params.level1Params;
    level1.outGmAddr = yGM;
    level1.scaleGmAddr = level1ScaleGM;
    level1.problemShape = params.problemShape;
    level1.needClamp = false;
    level1.axis = data.axis;
    level1.roundMode = data.roundMode;
    level1.scaleAlg = data.scaleAlg;
    level1.dstTypeMax = data.dstTypeMax;
    level1.invDstTypeMax = data.invDstTypeMax;

    MatmulKernel kernel;
    kernel(params);
#else
    // The Host release gate rejects nonempty plans until the matching headers
    // have been installed, compiled and validated on A5.
    (void)xGM;
    (void)rotationGM;
    (void)alphaGM;
    (void)groupListGM;
    (void)yGM;
    (void)level0ScaleGM;
    (void)level1ScaleGM;
    (void)data;
#endif
    (void)userWorkspaceGM; // All intermediate results remain in per-AIV UB.
}
} // namespace RotateDualLevelQuantNS
