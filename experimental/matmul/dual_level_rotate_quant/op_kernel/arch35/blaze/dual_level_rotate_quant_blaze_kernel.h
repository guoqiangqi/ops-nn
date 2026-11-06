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
#include "../dual_level_rotate_quant_tiling_data.h"

// These four components are the proposed ops-tensor interface, documented in
// docs/dual_level_rotate_quant_kernel_contract.md. Keep the current tree buildable
// while that repository has not supplied them; never enable execution in that state.
#if __has_include("blaze/gemm/kernel/kernel_dual_level_rotate_quant.h") &&                           \
                  __has_include(                                                                     \
                      "blaze/gemm/block/block_mmad_dual_level_rotate_quant.h") &&                    \
                      __has_include("blaze/gemm/block/block_scheduler_dual_level_rotate_quant.h") && \
                                    __has_include("blaze/epilogue/block/block_epilogue_dual_level_rotate_quant.h")
#define DUAL_LEVEL_ROTATE_QUANT_HAS_INNER_KERNEL 1
#include "blaze/gemm/kernel/kernel_dual_level_rotate_quant.h"
#include "blaze/gemm/block/block_mmad_dual_level_rotate_quant.h"
#include "blaze/gemm/block/block_scheduler_dual_level_rotate_quant.h"
#include "blaze/epilogue/block/block_epilogue_dual_level_rotate_quant.h"
#include "tensor_api/tensor.h"
#include "adv_api/matmul/matmul.h"
#else
#define DUAL_LEVEL_ROTATE_QUANT_HAS_INNER_KERNEL 0
#endif

namespace DualLevelRotateQuantNS {
struct RowMajor {};

constexpr bool INNER_KERNEL_AVAILABLE = DUAL_LEVEL_ROTATE_QUANT_HAS_INNER_KERNEL != 0;
static_assert(!DEVICE_KERNEL_IMPLEMENTED || INNER_KERNEL_AVAILABLE,
              "Supply the four dual-level ops-tensor components before enabling device execution");

template <class YType>
__aicore__ inline constexpr float DestinationMax()
{
    if constexpr (AscendC::IsSameType<YType, fp4x2_e2m1_t>::value) {
        return 6.0f;
    } else if constexpr (AscendC::IsSameType<YType, fp8_e4m3fn_t>::value) {
        return 448.0f;
    } else {
        return 57344.0f;
    }
}

template <class XType, class YType, class Level0ScaleType, class Level1ScaleType, class CLayout,
          bool EnableGrouped = false>
__aicore__ inline void DualLevelRotateQuantBlazeKernel(GM_ADDR xGM, GM_ADDR rotationGM, GM_ADDR alphaGM,
                                                       GM_ADDR groupListGM, GM_ADDR yGM, GM_ADDR level0ScaleGM,
                                                       GM_ADDR level1ScaleGM, GM_ADDR userWorkspaceGM,
                                                       const DualLevelRotateQuantTilingData& data)
{
    static_assert(AscendC::IsSameType<XType, half>::value || AscendC::IsSameType<XType, bfloat16_t>::value,
                  "DualLevelRotateQuant requires FP16/BF16 x and rotation");
    static_assert(AscendC::IsSameType<YType, fp4x2_e2m1_t>::value || AscendC::IsSameType<YType, fp8_e4m3fn_t>::value ||
                      AscendC::IsSameType<YType, fp8_e5m2_t>::value,
                  "DualLevelRotateQuant requires FP4_E2M1/FP8_E4M3FN/FP8_E5M2 output");
    static_assert(AscendC::IsSameType<Level0ScaleType, float>::value, "level0_scale must be FP32");
    static_assert(sizeof(Level1ScaleType) == 1, "level1_scale must use one-byte E8M0 storage");

#if DUAL_LEVEL_ROTATE_QUANT_HAS_INNER_KERNEL
    // Existing Blaze fused kernels use FP32 on the SplitM wire. The new epilogue
    // must round to BF16 BEFORE clamp/amax, preserving RotateQuant's result domain.
    using CType = float;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using AMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, XType, false>;
    using BMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, XType, false>;
    using CMatmulType = AscendC::MatmulType<AscendC::TPosition::VECIN, CubeFormat::ND, CType>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmadDualLevelRotateQuant<AMatmulType, CLayout, BMatmulType, CLayout,
                                                                        CMatmulType, CLayout>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerDualLevelRotateQuant<ProblemShape, EnableGrouped>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueDualLevelRotateQuant<CType, YType, Level0ScaleType,
                                                                                    Level1ScaleType>;
    // A dedicated kernel is required: the existing KernelRotateQuant specialization
    // completes an epilogue for each K-wide rotation, before 512 columns are available.
    using MatmulKernel = Blaze::Gemm::Kernel::DualLevelRotateQuantKernel<ProblemShape, BlockMmad, BlockEpilogue,
                                                                         BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    Params params{};
    params.problemShape = ProblemShape{data.M, data.N, data.rotK, data.rotationMatricesPerGroup};
    params.mmadParams.aGmAddr = xGM;
    params.mmadParams.bGmAddr = rotationGM;
    params.mmadParams.problemShape = params.problemShape;
    params.mmadParams.blockL1 = ProblemShape{data.mL1, data.nL1, data.kL1, 1};
    params.mmadParams.blockL0 = ProblemShape{data.baseM, data.baseN, data.baseK, 1};
    params.mmadParams.rotationUbBytes = data.rotationUbBytes;
    params.mmadParams.aivNumRatio = data.aivNumRatio;

    auto& epilogue = params.epilogueParams;
    epilogue.outGmAddr = yGM;
    epilogue.level0ScaleGmAddr = level0ScaleGM;
    epilogue.level1ScaleGmAddr = level1ScaleGM;
    epilogue.alphaGmAddr = alphaGM;
    epilogue.problemShape = params.problemShape;
    epilogue.hasAlpha = data.hasAlpha;
    epilogue.axis = data.axis;
    epilogue.roundMode = data.roundMode;
    epilogue.scaleAlg = data.scaleAlg;
    epilogue.dstTypeMax = data.dstTypeMax;
    epilogue.invDstTypeMax = data.invDstTypeMax;
    // The output template is authoritative. dstTypeMax remains exclusive to level1.
    epilogue.level0MaxValue = DestinationMax<YType>();
    epilogue.level0InvMaxValue = 1.0f / DestinationMax<YType>();
    epilogue.level0BlockSize = data.level0BlockSize;
    epilogue.level1BlockSize = data.level1BlockSize;
    epilogue.level0ScalesPerRow = data.level0ScalesPerRow;
    epilogue.level1ScalePairsPerRow = data.level1ScalePairsPerRow;
    epilogue.level1ScalesPerRow = data.level1ScalesPerRow;
    epilogue.ubOffset = data.epilogueUbOffset;
    epilogue.ubBytes = data.epilogueUbBytes;

    auto& scheduler = params.schParams;
    scheduler.mL1 = data.mL1;
    scheduler.level0BlockSize = data.level0BlockSize;
    scheduler.level0ScalesPerRow = data.level0ScalesPerRow;
    scheduler.lastLevel0BlockSize = data.lastLevel0BlockSize;
    scheduler.rotationBlocksPerRow = data.rotationBlocksPerRow;
    scheduler.rotationMatricesPerGroup = data.rotationMatricesPerGroup;
    scheduler.usedCoreNum = data.usedCoreNum;
    // Preserve original M/N coordinates. Never flatten M*(N/K) before level0 reduction.
    if constexpr (EnableGrouped) {
        params.groupParams.groupListGmAddr = groupListGM;
        params.groupParams.groupNum = data.groupNum;
        params.groupParams.groupListType = data.groupListType;
    }
    params.workspaceGmAddr = userWorkspaceGM;
    params.workspaceBytes = data.userWorkspaceSize;
    params.aivNumRatio = data.aivNumRatio;

    MatmulKernel kernel;
    kernel(params);
#else
    // Host rejects nonempty execution. The namespace static_assert also prevents
    // enabling DEVICE_KERNEL_IMPLEMENTED while these dependencies are absent.
    (void)xGM;
    (void)rotationGM;
    (void)alphaGM;
    (void)groupListGM;
    (void)yGM;
    (void)level0ScaleGM;
    (void)level1ScaleGM;
    (void)userWorkspaceGM;
    (void)data;
#endif
}
} // namespace DualLevelRotateQuantNS
