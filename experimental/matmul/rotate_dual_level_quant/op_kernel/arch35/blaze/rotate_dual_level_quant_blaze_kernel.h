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

// CMake checks the explicit Tensor marker before including an incompatible legacy header.
#ifndef NN_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI
#define NN_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI 0
#endif

#if NN_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI == 4
#include "blaze/gemm/kernel/kernel_rotate_dual_level_quant.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/epilogue/block/block_epilogue_rotate_quant.h"
#include "blaze/epilogue/block/block_epilogue_rotate_dual_level_quant_level0.h"
#include "tensor_api/tensor.h"
#if !defined(BLAZE_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI) || BLAZE_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI != 4
#error "The selected Tensor header does not implement RotateDualLevelQuant pipeline ABI 4"
#endif
#endif

namespace RotateDualLevelQuantNS {
constexpr bool INNER_KERNEL_AVAILABLE = NN_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI == TILING_ABI_VERSION;
static_assert(!DEVICE_KERNEL_IMPLEMENTED || INNER_KERNEL_AVAILABLE,
              "Enable execution only with the matching Tensor Split-M/UBDB pipeline ABI");

template <class XType, class YType, class Level0ScaleType, class Level1ScaleType, bool EnableGrouped = false>
__aicore__ inline void RotateDualLevelQuantBlazeKernel(GM_ADDR xGM, GM_ADDR rotationGM, GM_ADDR alphaGM,
                                                       GM_ADDR groupListGM, GM_ADDR yGM, GM_ADDR level0ScaleGM,
                                                       GM_ADDR level1ScaleGM,
                                                       const RotateDualLevelQuantTilingData& data)
{
    static_assert(AscendC::IsSameType<XType, half>::value || AscendC::IsSameType<XType, bfloat16_t>::value,
                  "RotateDualLevelQuant requires matching FP16/BF16 x and rotation");
    static_assert(AscendC::IsSameType<YType, fp4x2_e2m1_t>::value || AscendC::IsSameType<YType, fp8_e4m3fn_t>::value ||
                      AscendC::IsSameType<YType, fp8_e5m2_t>::value,
                  "RotateDualLevelQuant requires MX FP4/FP8 output");
    static_assert(AscendC::IsSameType<Level0ScaleType, float>::value, "level0_scale must be FP32");
    static_assert(sizeof(Level1ScaleType) == 1, "level1_scale must use one-byte E8M0 storage");

#if NN_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI == 4
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using Layout = asc::te::nd_ext_layout_ptn;
    using Schedule = AscendC::Std::conditional_t<EnableGrouped, Blaze::Gemm::KernelGroupedMmadNoQuant,
                                                 Blaze::Gemm::KernelMmadMultiBlockTBMM>;
    // The kernel constructs original-row GM views and owns READY/ACK. The common
    // Block computes K-wide results and splits original rows without owning UBDB.
    using Policy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<Blaze::Gemm::ND_ALIG_1V2_FIXPIPE, 0, Schedule, 0, true>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<Policy, XType, Layout, XType, Layout, bfloat16_t, Layout, XType,
                                                    Layout>;
    using Level0Epilogue = Blaze::Epilogue::Block::BlockEpilogueRotateDualLevelQuantLevel0<YType>;
    using Level1Epilogue = Blaze::Epilogue::Block::BlockEpilogueRotateQuant<bfloat16_t, YType, Level1ScaleType>;
    // ABI 4 extension contract: the final template argument selects grouped scheduling.
    using MatmulKernel = Blaze::Gemm::Kernel::RotateDualLevelQuantKernel<ProblemShape, BlockMmad, Level0Epilogue,
                                                                         Level1Epilogue, EnableGrouped>;
    static_assert(MX_WORKSPACE_BYTES >= Level1Epilogue::NORMALIZED_WORKSPACE_BYTES,
                  "NN must reserve the complete normalized MX workspace");
    static_assert(MAX_ROWS_PER_AIV <= Level1Epilogue::MAX_NORMALIZED_ROWS,
                  "NN local-row capacity exceeds the normalized MX workspace");

    typename MatmulKernel::Params params{};
    params.problemShape = ProblemShape{data.M, data.N, data.rotK, data.rotationMatricesPerGroup};
    auto& mm = params.mmadParams;
    mm.aGmAddr = xGM;
    mm.bGmAddr = rotationGM;
    mm.oriK = data.rotK;
    mm.mL1 = data.mL1;
    mm.nL1 = mm.kL1 = data.rotK;
    mm.mL0 = data.baseM;
    mm.nL0 = data.baseN;
    mm.kL0 = data.baseK;
    mm.l1Stages = mm.l0cStages = ROTATION_BUFFER_COUNT;
    mm.splitM = data.splitM;
    mm.ubDB = 1;

    params.groupParams.groupListGmAddr = groupListGM;
    params.groupParams.groupNum = data.groupNum;
    params.groupParams.groupListType = data.groupListType;
    params.epiloguePipeline = {data.ubStageCount, data.ubWorkspaceStrideBytes};

    auto& level0 = params.level0Params;
    level0.scaleGmAddr = level0ScaleGM;
    level0.scalesPerRow = data.level0ScalesPerRow;
    level0.tileRows = data.maxRowsPerAiv;
    level0.rotK = data.rotK;
    level0.collectUbOffset = data.collectUbOffset;
    level0.level0ScaleUbOffset = data.level0ScaleUbOffset;
    if (data.hasAlpha != 0) {
        auto layout = asc::te::make_layout(asc::te::make_shape(1L), asc::te::make_stride(1L));
        auto alpha = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ bfloat16_t*>(alphaGM)), layout);
        level0.alpha = alpha[0];
        const float value = AscendC::Cast(level0.alpha);
        level0.needClamp = value > 0.0f && value < 1.0f;
    }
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
    // Metadata/empty builds do not include ABI 3. ACLNN/Host reject nonempty plans;
    // enabling the release gate without ABI 4 is a compile error above.
    (void)xGM;
    (void)rotationGM;
    (void)alphaGM;
    (void)groupListGM;
    (void)yGM;
    (void)level0ScaleGM;
    (void)level1ScaleGM;
    (void)data;
#endif
}
} // namespace RotateDualLevelQuantNS
