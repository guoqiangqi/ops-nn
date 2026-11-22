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

#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/epilogue/block/block_epilogue_rotate_quant.h"
#include "tensor_api/tensor.h"

namespace RotateDualLevelQuantNS {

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

    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using Layout = asc::te::nd_ext_layout_ptn;
    using SchedulerShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t, int64_t>;
    using BlockScheduler = AscendC::Std::conditional_t<EnableGrouped, Blaze::Gemm::Block::BlockSchedulerGmmNoQuant,
                                                       Blaze::Gemm::Block::BlockSchedulerMatmulBasic<SchedulerShape>>;
    // The common Block produces K-wide Split-M results and owns the Fixpipe slots.
    // The epilogue collects each slice before returning its input credit.
    using Policy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<
        Blaze::Gemm::ND_ALIG_1V2_FIXPIPE, Blaze::Gemm::OP_TYPE_FIXPIPE, Blaze::Gemm::KernelMmadRotateDualLevelQuant, 0>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<Policy, XType, Layout, XType, Layout, bfloat16_t, Layout, XType,
                                                    Layout>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueRotateQuant<
        bfloat16_t, YType, Level1ScaleType, Blaze::Epilogue::Fusion::DefaultFusion<YType, bfloat16_t>, true>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    static_assert(MatmulKernel::ENABLE_FIXPIPE, "RotateDualLevelQuant requires the Fixpipe epilogue execution path");
    static_assert(MX_WORKSPACE_BYTES >= BlockEpilogue::NORMALIZED_WORKSPACE_BYTES,
                  "NN must reserve the complete normalized MX workspace");
    static_assert(MAX_ROWS_PER_AIV <= BlockEpilogue::MAX_NORMALIZED_ROWS,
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
    mm.ubDB = static_cast<uint8_t>(data.ubDB);
    mm.ubPitchGran = data.ubPitchGran;

    auto& scheduler = params.schedulerParams;
    scheduler.baseM = data.mL1;
    // One scheduler tile covers a level0 block, produced in rotK-wide Cube slices.
    scheduler.baseN = data.level0BlockSize;
    if constexpr (EnableGrouped) {
        scheduler.groupType = 0;
        scheduler.groupNum = data.groupNum;
        scheduler.initialM = data.M;
        scheduler.singleX = scheduler.singleWeight = scheduler.singleY = true;
        scheduler.weightElementSize = sizeof(XType);
        scheduler.groupListType = data.groupListType;
        params.groupListGmAddr = groupListGM;
    } else {
        scheduler.mL1 = scheduler.baseM;
        scheduler.nL1 = scheduler.baseN;
        scheduler.kL1 = scheduler.baseK = data.rotK;
        scheduler.mTailCnt = scheduler.nTailCnt = 1;
    }

    auto& level0 = params.epilogueParams.level0;
    level0.scaleGmAddr = level0ScaleGM;
    level0.scalesPerRow = data.level0ScalesPerRow;
    level0.tileRows = data.maxRowsPerAiv;
    level0.rotK = data.rotK;
    level0.workspaceBase = data.fixpipeReceiveBytes;
    const uint32_t pitchGran = mm.ubPitchGran == 0 ? static_cast<uint32_t>(asc::te::c0_element<bfloat16_t>) :
                                                     mm.ubPitchGran;
    level0.inputPitch = Blaze::Gemm::CeilAlign<uint32_t>(mm.nL0, pitchGran);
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
    auto& level1 = params.epilogueParams.mx;
    level1.outGmAddr = yGM;
    level1.scaleGmAddr = level1ScaleGM;
    level1.problemShape = params.problemShape;
    level1.needClamp = false;
    level1.axis = data.axis;
    level1.roundMode = data.roundMode;
    level1.scaleAlg = data.scaleAlg;
    level1.dstTypeMax = data.dstTypeMax;
    level1.invDstTypeMax = data.invDstTypeMax;
    level1.ubDB = data.ubDB;
    level1.splitM = data.splitM != 0;
    MatmulKernel kernel;
    kernel(params);
}
} // namespace RotateDualLevelQuantNS
