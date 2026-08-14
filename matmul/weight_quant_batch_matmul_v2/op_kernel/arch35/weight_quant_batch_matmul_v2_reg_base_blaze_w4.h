/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_reg_base_blaze_w4.h
 * \brief Blaze adapter for the RegBase A16W4 ND per-group branch.
 */
#pragma once

#include "blaze/gemm/block/block_mmad_weight_prologue_per_group_w4.h"
#include "blaze/gemm/block/block_scheduler_weight_quant_per_group.h"
#include "blaze/gemm/kernel/kernel_matmul_mix_weight_prologue_per_group_w4.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "tensor_api/tensor.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, bool weightNz = false>
class WeightQuantBatchMatmulV2RegBaseBlazeW4Kernel {
public:
    static_assert(!aTrans, "RegBase A16W4 ND per-group Blaze kernel does not support transposed A");
    static_assert(!weightNz, "RegBase A16W4 per-group Blaze kernel requires ND weight");
    static_assert(antiQuantType == QuantType::PER_GROUP,
                  "RegBase A16W4 Blaze kernel supports per-group antiquantization only");
    static_assert(AscendC::Std::is_same_v<wType, AscendC::int4b_t>,
                  "RegBase A16W4 Blaze kernel requires INT4 weight");

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale,
        GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
        const wqbmmv2_tiling::WeightQuantBatchMatmulV2RegBaseTilingDataParams* tilingData)
    {
        x_ = x;
        weight_ = weight;
        antiquantScale_ = antiquantScale;
        antiquantOffset_ = antiquantOffset;
        bias_ = bias;
        y_ = y;
        tiling_ = tilingData;
        (void)quantScale;
        (void)quantOffset;
        (void)workspace;
    }

    __aicore__ inline void Process() const
    {
        if (tiling_ == nullptr || tiling_->groupSize == 0U || tiling_->kBubSize == 0U || tiling_->nBubSize == 0U ||
            tiling_->cubeNumBlocksM == 0U || tiling_->cubeNumBlocksN == 0U ||
            tiling_->matmulTiling.baseM == 0U || tiling_->matmulTiling.baseN == 0U ||
            tiling_->matmulTiling.baseK == 0U || tiling_->matmulTiling.stepKa == 0U ||
            tiling_->matmulTiling.stepKb == 0U) {
            return;
        }
        using LayoutA = AscendC::Te::NDExtLayoutPtn;
        using LayoutB = AscendC::Std::conditional_t<
            bTrans, AscendC::Te::DNExtLayoutPtn, AscendC::Te::NDExtLayoutPtn>;
        using LayoutC = AscendC::Te::NDExtLayoutPtn;
        using LayoutBias = AscendC::Te::NDExtLayoutPtn;
        using DispatchPolicy = Blaze::Gemm::MatmulWithWeightQuantPerGroupW4;
        using BlockMmad = Blaze::Gemm::Block::BlockMmad<
            DispatchPolicy, xType, LayoutA, wType, LayoutB, yType, LayoutC, biasType, LayoutBias>;
        using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t>;
        using Scheduler = Blaze::Gemm::Block::BlockSchedulerWeightQuantPerGroup;
        using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, void, Scheduler>;

        const uint64_t aBufferCount = Blaze::Gemm::Max(
            1UL, Blaze::Gemm::Min(static_cast<uint64_t>(tiling_->AL1Pingpong), static_cast<uint64_t>(2U)));
        const uint64_t bBufferCount = Blaze::Gemm::Max(
            1UL, Blaze::Gemm::Min(static_cast<uint64_t>(tiling_->BL1Pingpong), static_cast<uint64_t>(2U)));
        const uint64_t kAL1Size =
            static_cast<uint64_t>(tiling_->matmulTiling.stepKa) * tiling_->matmulTiling.baseK;
        const uint64_t kBL1Size =
            static_cast<uint64_t>(tiling_->matmulTiling.stepKb) * tiling_->matmulTiling.baseK;

        typename BlockMmad::Params mmadParams{};
        mmadParams.aGmAddr = x_;
        mmadParams.cGmAddr = y_;
        mmadParams.biasGmAddr = bias_;
        mmadParams.baseM = tiling_->matmulTiling.baseM;
        mmadParams.baseN = tiling_->matmulTiling.baseN;
        mmadParams.baseK = tiling_->matmulTiling.baseK;
        mmadParams.kAL1Size = kAL1Size;
        mmadParams.kBL1Size = kBL1Size;
        mmadParams.aBufferCount = aBufferCount;
        mmadParams.bBufferCount = bBufferCount;
        mmadParams.hasBias = tiling_->matmulTiling.isBias != 0U;

        typename Kernel::BlockPrologue::Params prologueParams{};
        prologueParams.bGmAddr = weight_;
        prologueParams.scaleGmAddr = antiquantScale_;
        prologueParams.offsetGmAddr = antiquantOffset_;
        prologueParams.kSize = tiling_->kSize;
        prologueParams.nSize = tiling_->nSize;
        prologueParams.groupSize = tiling_->groupSize;
        prologueParams.kBubSize = tiling_->kBubSize;
        prologueParams.nBubSize = tiling_->nBubSize;
        prologueParams.hasOffset = hasAntiQuantOffset;

        typename Scheduler::Params schedulerParams{};
        schedulerParams.mSize = tiling_->mSize;
        schedulerParams.nSize = tiling_->nSize;
        schedulerParams.kSize = tiling_->kSize;
        schedulerParams.baseM = tiling_->matmulTiling.baseM;
        schedulerParams.baseN = tiling_->matmulTiling.baseN;
        schedulerParams.baseK = tiling_->matmulTiling.baseK;
        schedulerParams.kAL1Size = kAL1Size;
        schedulerParams.kBL1Size = kBL1Size;
        schedulerParams.mCoreCount = tiling_->cubeNumBlocksM;
        schedulerParams.nCoreCount = tiling_->cubeNumBlocksN;
        schedulerParams.aBufferCount = aBufferCount;
        schedulerParams.bBufferCount = bBufferCount;
        schedulerParams.iterateOrder = tiling_->matmulTiling.iterateOrder;

        typename Kernel::Params params{};
        params.problemShape = ProblemShape{
            static_cast<int64_t>(tiling_->mSize), static_cast<int64_t>(tiling_->nSize),
            static_cast<int64_t>(tiling_->kSize)};
        params.mmadParams = mmadParams;
        params.prologueParams = prologueParams;
        params.schedulerParams = schedulerParams;
        Kernel{}(params);
    }

private:
    GM_ADDR x_{nullptr};
    GM_ADDR weight_{nullptr};
    GM_ADDR antiquantScale_{nullptr};
    GM_ADDR antiquantOffset_{nullptr};
    GM_ADDR bias_{nullptr};
    GM_ADDR y_{nullptr};
    const wqbmmv2_tiling::WeightQuantBatchMatmulV2RegBaseTilingDataParams* tiling_{nullptr};
};

} // namespace WeightQuantBatchMatmulV2::Arch35
