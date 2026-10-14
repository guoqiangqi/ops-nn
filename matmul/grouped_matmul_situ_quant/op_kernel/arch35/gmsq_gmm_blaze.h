/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file gmsq_gmm_blaze.h
 * \brief Stage-1 of grouped_matmul_situ_quant: optional INT4->INT8 weight preprocessing followed by
 *        the ops-tensor Blaze fixpipe-quant GMM, writing gmmOut (BF16) into the user workspace.
 *
 * Assembly ported from ops/gmm/grouped_matmul arch35 gmm_s8s4_perchannel_tensor_api.h
 * (InvokeGmmS8S4TensorApi). Differences from the source template:
 *   - YType is fixed to bfloat16_t (stage-2 K3 kernel expects a BF16 GMM output).
 *   - Weight layout is FRACTAL_NZ. The compatibility input is legacy C0=64 INT4 KN-NZ
 *     (inputTransposedNz=false / inputNzC032=false); the low-latency input is already
 *     expanded standard C0=32 INT8 NZ and bypasses preprocessing.
 *   - Symmetric per-channel quantization (deqScale [E,1,N] uint64, fp32 scale in the low
 *     32 bits, KGroupCount=1): quantMode=PERCHANNEL_MODE and withOffset=false; the row-sum
 *     preprocessing stage of the source template is therefore dropped.
 *   - The final Blaze epilogue writes to gmmOut inside the user workspace instead of the
 *     operator output; the epilogue outGmAddr points at workspace + gmmOutOffsetBytes.
 */
#pragma once

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "blaze/gemm/kernel/kernel_qgmm_mix_fixpipe_quant.h"
#include "gmsq_int4_weight_to_int8_preprocess.h"
#include "grouped_matmul_situ_quant_tiling_data.h"

namespace GMSQ {

// The upstream tail-split scheduler tries to occupy otherwise idle Cube cores by
// splitting the last group's final tile down to very small M fragments.  That is
// useful when a group still contains several original tiles, but the arch35
// FixPipe path has shown precision failures when the *entire* last group is one
// original tile and an earlier group has rotated its start core (for example
// MxN = 8x64, 16x64, or 44x256).  Keep the upstream scheduling for normal/
// multi-tile groups and suppress only this degenerate second-level split.  The
// original tile is still computed, just by one core.
class GmsqBlockScheduler : public Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit {
public:
    using Base = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
    using ProblemShape = Base::ProblemShape;

    __aicore__ inline GmsqBlockScheduler(int32_t baseM, int32_t baseN, int32_t baseK)
        : Base(baseM, baseN, baseK), baseM_(baseM), baseN_(baseN)
    {}

    __aicore__ inline void UpdateBaseM(uint32_t baseM)
    {
        baseM_ = static_cast<int32_t>(baseM);
        Base::UpdateBaseM(baseM);
    }

    __aicore__ inline void UpdateNextProblem(const ProblemShape &problemShape)
    {
        problemM_ = asc::te::get<Blaze::Gemm::MNK_M>(problemShape);
        problemN_ = asc::te::get<Blaze::Gemm::MNK_N>(problemShape);
        Base::UpdateNextProblem(problemShape);
    }

    __aicore__ inline void UpdateTailTile()
    {
        const int64_t mTiles = CeilDivPositive(problemM_, static_cast<int64_t>(baseM_));
        const int64_t nTiles = CeilDivPositive(problemN_, static_cast<int64_t>(baseN_));
        if (mTiles * nTiles <= 1) {
            return;
        }
        Base::UpdateTailTile();
    }

private:
    __aicore__ inline static int64_t CeilDivPositive(int64_t value, int64_t divisor)
    {
        return value > 0 && divisor > 0 ? (value + divisor - 1) / divisor : 0;
    }

    int64_t problemM_{0};
    int64_t problemN_{0};
    int32_t baseM_{1};
    int32_t baseN_{1};
};

template <typename YType>
__aicore__ inline void InvokeGmmSituQuantStage1(GM_ADDR x, GM_ADDR weight, GM_ADDR deqScale, GM_ADDR perTokenScale,
                                                GM_ADDR groupList, GM_ADDR userWorkspace,
                                                const GroupedMatmulSituQuantTilingData *tilingData,
                                                AscendC::TPipe *pipe)
{
    using LayoutB = AscendC::Te::NZLayoutPtn;                 // weight: FRACTAL_NZ
    using LayoutA = AscendC::Te::NDExtLayoutPtn;              // x: ND int8
    using LayoutC = AscendC::Te::NDExtLayoutPtn;              // gmmOut: ND BF16 (workspace)
    using LayoutBias = AscendC::Te::NDExtLayoutPtn;
    using BTypeTuple = AscendC::Std::tuple<int8_t, uint64_t>; // B data + uint64 FixPipe scale
    using DispatchPolicy =
        Blaze::Gemm::MatmulWithScaleFixpipeQuant<0UL, false, Blaze::Gemm::KernelGroupedMmadWithScaleFixpipeQuant>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, int8_t, LayoutA, BTypeTuple, LayoutB, half,
                                                    LayoutC, int32_t, LayoutBias>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpiloguePerTokenScale<YType, half>;
    using BlockScheduler = GmsqBlockScheduler;
    using ProblemShape = typename BlockMmad::ProblemShape;
    using TensorApiKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename TensorApiKernel::Params;

    const auto &mm = tilingData->gmm;
    const auto &pre = tilingData->pre;
    GM_ADDR expandedWeight = pre.weightPreExpanded != 0U ? weight : userWorkspace + pre.expandedWeightOffsetBytes;
    GM_ADDR tileWorkspace = userWorkspace + pre.tileWorkspaceOffsetBytes;
    GM_ADDR gmmOut = userWorkspace + pre.gmmOutOffsetBytes;

    // Compatibility path: expand packed INT4 C0=64 NZ on every invocation.
    // The low-latency path accepts model-load-time pre-expanded INT8 C0=32 NZ
    // and enters the Tensor API kernel directly.
    if (pre.weightPreExpanded == 0U) {
        using WeightPreprocess = GMSQ::INT4_PREPROCESS::Int4WeightToInt8Preprocess<LayoutB>;
        typename WeightPreprocess::Params weightParams{};
        weightParams.weightGmAddr = reinterpret_cast<GM_ADDR>(weight);
        weightParams.workspaceGmAddr = expandedWeight;
        weightParams.groupListGmAddr = reinterpret_cast<GM_ADDR>(groupList);
        weightParams.groupNum = mm.groupNum;
        weightParams.n = static_cast<uint64_t>(mm.n);
        weightParams.k = static_cast<uint64_t>(mm.k);
        weightParams.groupListType = mm.groupListType;
        // Business weight is the legacy C0=64 KN-NZ int4 layout: neither the
        // special ENK-NZ transposed form nor the A5 int4pack C0=32 carrier.
        weightParams.inputTransposedNz = false;
        weightParams.inputNzC032 = false;
        WeightPreprocess weightPreprocess;
        weightPreprocess(weightParams, pipe);

        AscendC::SyncAll<false>();
        pipe->Reset();
    }

    Params params{};
    params.mmadParams.aGmAddr = reinterpret_cast<GM_ADDR>(x);
    params.mmadParams.bGmAddr = expandedWeight;
    params.mmadParams.cGmAddr = tileWorkspace;
    params.mmadParams.scaleBGmAddr = reinterpret_cast<GM_ADDR>(deqScale);
    params.epilogueParams.workspaceGmAddr = tileWorkspace;
    params.epilogueParams.perTokenScaleGmAddr = perTokenScale;
    params.epilogueParams.offsetGmAddr = nullptr;       // symmetric quantization
    params.epilogueParams.xRowSumGmAddr = nullptr;      // no row-sum correction
    params.epilogueParams.outGmAddr = gmmOut;           // stage-2 reads this BF16 buffer
    params.epilogueParams.n = mm.n;
    params.epilogueParams.baseM = mm.baseM;
    params.epilogueParams.baseN = mm.baseN;
    params.epilogueParams.withOffset = false;
    params.groupListGmAddr = groupList;
    params.gmmParams.groupNum = mm.groupNum;
    params.gmmParams.m = mm.m;
    params.gmmParams.n = mm.n;
    params.gmmParams.k = mm.k;
    params.gmmParams.baseM = mm.baseM;
    params.gmmParams.baseN = mm.baseN;
    params.gmmParams.baseK = mm.baseK;
    params.gmmParams.quantGroupSize = mm.quantGroupSize; // = k (KGroupCount = 1)
    params.gmmParams.quantMode = mm.quantMode;           // PERCHANNEL_MODE
    params.gmmParams.kAL1 = mm.kAL1;
    params.gmmParams.kBL1 = mm.kBL1;
    params.gmmParams.nBufferNum = mm.nBufferNum;
    params.gmmParams.dbL0C = mm.dbL0C;
    params.gmmParams.groupListType = mm.groupListType;
    {
        TensorApiKernel kernel;
        kernel(params);
    }
}

} // namespace GMSQ
