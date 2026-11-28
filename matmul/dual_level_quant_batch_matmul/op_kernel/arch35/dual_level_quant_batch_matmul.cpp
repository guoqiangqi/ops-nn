/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file dual_level_quant_batch_matmul.cpp
 * \brief
 */

#include "../dual_level_quant_batch_matmul_tiling_data.h"
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ == 9201)
#include "dual_level_quant_batch_matmul_basic_block_controller.h"
#endif

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ == 3510)
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/gemm/block/block_mmad_qgmm_mx.h"
#include "blaze/epilogue/block/block_epilogue_dual_level_scale.h"
#include "blaze/gemm/kernel/kernel_qbmm_mx_dual_level.h"

namespace DualLevelQuantBatchMatmul::Arch35 {
template <class AType, class BType, class OutType, class LayoutA, class LayoutB, class LayoutC>
struct DualLevelQuantBatchMatmulBlaze {
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using Policy = Blaze::Gemm::QbmmDualLevelScaleMx;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, AType, LayoutA, BType, LayoutB, OutType, LayoutC, float, LayoutC>;
    using Epilogue = Blaze::Epilogue::Block::BlockEpilogueDualLevelScale<OutType>;
    using Scheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, 0, LayoutA, LayoutB, AType>;
    using Kernel = Blaze::Gemm::Kernel::DualLevelQuantBatchMatmulKernel<ProblemShape, Mmad, Epilogue, Scheduler>;
    using Params = typename Kernel::Params;

    static __aicore__ inline Params MakeParams(const DualLevelQuantBatchMatmulBasicTilingData& tiling,
        GM_ADDR x1, GM_ADDR x2, GM_ADDR scaleA0, GM_ADDR scaleA1, GM_ADDR scaleB0, GM_ADDR scaleB1,
        GM_ADDR bias, GM_ADDR y)
    {
        Params params{};
        params.problemShape = ProblemShape{tiling.mSize, tiling.nSize, tiling.kSize, 1L};
        params.mmadParams.aGmAddr = x1;
        params.mmadParams.bGmAddr = x2;
        params.mmadParams.scaleAGmAddr = scaleA1;
        params.mmadParams.scaleBGmAddr = scaleB1;
        // The shared MMAD address structure also carries output/bias, but the producer never consumes them.
        params.mmadParams.cGmAddr = y;
        params.mmadParams.biasGmAddr = tiling.hasBias ? bias : nullptr;
        params.schParams = {tiling.mL1Size, tiling.nL1Size, tiling.mTailTile, tiling.nTailTile,
                            tiling.mBaseTailSplitCnt, tiling.nBaseTailSplitCnt,
                            tiling.mTailMain, tiling.nTailMain};
        params.epilogueParams = {
            reinterpret_cast<__gm__ float*>(scaleA0), reinterpret_cast<__gm__ float*>(scaleB0),
            reinterpret_cast<__gm__ float*>(tiling.hasBias ? bias : nullptr),
            reinterpret_cast<__gm__ OutType*>(y), tiling.nSize, tiling.mL1Size, tiling.nL1Size,
            static_cast<int64_t>(Blaze::Gemm::CeilDiv(static_cast<uint64_t>(tiling.kSize), Kernel::LEVEL0_K))};
        return params;
    }
};

} // namespace DualLevelQuantBatchMatmul::Arch35
#endif
#include "../dual_level_quant_batch_matmul_tiling_key.h"

template <int SOC_VERSION_TYPE, int SUB_SOC_VERSION_TYPE, int TEMPLATE_CUSTOM, int LEVEL1_QUANT_TYPE,
          int LEVEL0_QUANT_TYPE, bool TRANS_A, bool TRANS_B, bool HAS_BIAS, bool IS_WEIGHT_NZ>
__global__ __aicore__ void dual_level_quant_batch_matmul(GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Level0Scale,
    GM_ADDR x1Level1Scale, GM_ADDR x2Level0Scale, GM_ADDR x2Level1Scale, GM_ADDR bias, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    static_assert((SOC_VERSION_TYPE == DLQBMM_SOC_MIX_AIC_1_2 && TEMPLATE_CUSTOM == DLQBMM_TEMPLATE_BLAZE) ||
                  (SOC_VERSION_TYPE == DLQBMM_SOC_MIX_AIC_1_1 && TEMPLATE_CUSTOM == DLQBMM_TEMPLATE_CUBEBOUND));
    static_assert(!TRANS_A && TRANS_B && IS_WEIGHT_NZ);
    if constexpr (SOC_VERSION_TYPE == DLQBMM_SOC_MIX_AIC_1_1) {
        // Preserve the original 9201 entry behavior.
        if (workspace == nullptr) {
            return;
        }
    }
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(DualLevelQuantBatchMatmulBasicTilingData);
    GET_TILING_DATA_WITH_STRUCT(DualLevelQuantBatchMatmulBasicTilingData, tilingDataIn, tiling);
    if constexpr (SOC_VERSION_TYPE == DLQBMM_SOC_MIX_AIC_1_2) {
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ == 3510)
        using Implementation = DualLevelQuantBatchMatmul::Arch35::DualLevelQuantBatchMatmulBlaze<
            DTYPE_X1, DTYPE_X2, DTYPE_Y,
            asc::te::nd_ext_layout_ptn, asc::te::zn_layout_ptn, asc::te::nd_ext_layout_ptn>;
        const auto params = Implementation::MakeParams(tilingDataIn,
            x1, x2, x1Level0Scale, x1Level1Scale, x2Level0Scale, x2Level1Scale,
            HAS_BIAS ? bias : nullptr, y);
        typename Implementation::Kernel kernel;
        kernel(params);
#else
        static_assert(SOC_VERSION_TYPE != DLQBMM_SOC_MIX_AIC_1_2, "Blaze requires the 3510 target");
#endif
    } else {
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ == 9201)
        DualLevelQuantBatchMatmul::Arch35::DualLevelQuantBatchMatmulBasicBlockController<
            DTYPE_X1, DTYPE_X2, DTYPE_X1_LEVEL1_SCALE, DTYPE_X1_LEVEL0_SCALE,
            DTYPE_X2_LEVEL1_SCALE, DTYPE_X2_LEVEL0_SCALE, DTYPE_BIAS, DTYPE_Y,
            false, true, HAS_BIAS, false> op;
        op.Init(x1, x2, x1Level0Scale, x1Level1Scale, x2Level0Scale, x2Level1Scale, bias, y, &tilingDataIn);
        op.Process();
#else
        static_assert(SOC_VERSION_TYPE != DLQBMM_SOC_MIX_AIC_1_1, "The original path requires the 9201 target");
#endif
    }
}
