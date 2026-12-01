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

// Restrict a launch of the standard TBMM loop to one wave when its AIVs retain
// slices across the peer-maximum exchange. All coordinates come from the V2 scheduler.
template <class Shape>
class RotationWaveScheduler : public Blaze::Gemm::Block::BlockSchedulerMatmulBasic<Shape, 0, false, true, true> {
    using Parent = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<Shape, 0, false, true, true>;

public:
    struct Params : Parent::Params {
        int64_t firstTask = 0;
        bool singleWave = false;
    };
    __aicore__ inline RotationWaveScheduler(const Shape& shape, const Params& p)
        : Parent(shape, p), first_(p.firstTask), singleWave_(p.singleWave)
    {}
    __aicore__ inline int64_t GetBlockNums()
    {
        const int64_t remaining = Parent::GetBlockNums() - first_;
        return singleWave_ ? Blaze::Gemm::Min<int64_t>(remaining, AscendC::GetBlockNum()) : remaining;
    }
    template <bool TransB, class BType>
    __aicore__ inline auto GetBlockShape(int64_t task)
    {
        return Parent::template GetBlockShape<TransB, BType>(first_ + task);
    }
    __aicore__ inline auto GetBlockCoord(int64_t task) { return Parent::GetBlockCoord(first_ + task); }

private:
    int64_t first_;
    bool singleWave_;
};

__aicore__ inline int64_t CoveredRows(GM_ADDR groupList, const RotateDualLevelQuantTilingData& data)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(static_cast<int64_t>(data.groupNum)),
                                       asc::te::make_stride(1L));
    auto groups = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ int64_t*>(groupList)), layout);
    int64_t end = 0;
    const bool cumulative = data.groupListType == 0;
    for (uint32_t g = 0; g < data.groupNum; ++g) {
        const int64_t value = groups[g];
        if (value < (cumulative ? end : 0) || value > (cumulative ? data.M : data.M - end)) {
            break;
        }
        end = cumulative ? value : end + value;
    }
    return end;
}

template <class XType, class YType, class Level0ScaleType, class Level1ScaleType, bool EnableGrouped>
__aicore__ inline void RotateDualLevelQuantBlazeKernel(GM_ADDR xGM, GM_ADDR rotationGM, GM_ADDR alphaGM,
                                                       GM_ADDR groupListGM, GM_ADDR yGM, GM_ADDR level0ScaleGM,
                                                       GM_ADDR level1ScaleGM, GM_ADDR workspace,
                                                       const RotateDualLevelQuantTilingData& data)
{
    static_assert(AscendC::IsSameType<XType, half>::value || AscendC::IsSameType<XType, bfloat16_t>::value,
                  "RotateDualLevelQuant requires matching FP16/BF16 x and rotation");
    static_assert(AscendC::IsSameType<YType, fp4x2_e2m1_t>::value || AscendC::IsSameType<YType, fp8_e4m3fn_t>::value ||
                      AscendC::IsSameType<YType, fp8_e5m2_t>::value,
                  "RotateDualLevelQuant requires MX FP4/FP8 output");
    static_assert(AscendC::IsSameType<Level0ScaleType, float>::value, "level0_scale must be FP32");
    static_assert(sizeof(Level1ScaleType) == 1, "level1_scale must use one-byte E8M0 storage");

    constexpr uint64_t L0COutModel = Blaze::Gemm::ND_ALIG_1V2_FIXPIPE;
    using TbmmProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t, int64_t>;
    using GroupedProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = AscendC::Std::conditional_t<EnableGrouped, GroupedProblemShape, TbmmProblemShape>;
    using Layout = asc::te::nd_ext_layout_ptn;
    using TbmmScheduler = RotationWaveScheduler<TbmmProblemShape>;
    using BlockScheduler = AscendC::Std::conditional_t<EnableGrouped, Blaze::Gemm::Block::BlockSchedulerGmmNoQuant,
                                                       TbmmScheduler>;
    using KernelSchedule = AscendC::Std::conditional_t<EnableGrouped, Blaze::Gemm::KernelGroupedMmadNoQuant,
                                                       Blaze::Gemm::KernelMmadMultiBlockTBMM>;
    constexpr uint64_t NON_CONTIGUOUS_TYPE = EnableGrouped ?
                                                 0 :
                                                 static_cast<uint64_t>(
                                                     Blaze::Gemm::NoContiguousType::NON_CONTIGUOUS_TYPE_PERM_X1);
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<L0COutModel, Blaze::Gemm::OP_TYPE_QUANT,
                                                                    KernelSchedule, NON_CONTIGUOUS_TYPE>;
    // Both paths retain FP32 Cube accumulation followed by a BF16 intermediate result.
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, XType, Layout, XType, Layout, bfloat16_t, Layout,
                                                    XType, Layout>;
    using Base = Blaze::Epilogue::Block::BlockEpilogueRotateQuant<
        bfloat16_t, YType, Level1ScaleType, Blaze::Epilogue::Fusion::DefaultFusion<YType, bfloat16_t>, true>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueRotateQuantTiles<
        Base, AscendC::IsSameType<XType, half>::value>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    static_assert(MatmulKernel::ENABLE_QUANT, "RotateDualLevelQuant requires the quantization epilogue execution path");
    static_assert(MX_WORKSPACE_BYTES >= BlockEpilogue::NORMALIZED_WORKSPACE_BYTES,
                  "NN must reserve the complete normalized MX workspace");
    static_assert(MAX_ROWS_PER_AIV <= BlockEpilogue::MAX_NORMALIZED_ROWS,
                  "NN local-row capacity exceeds the normalized MX workspace");

    bfloat16_t alpha{0.0f};
    bool needClamp = false;
    if (data.hasAlpha != 0) {
        auto layout = asc::te::make_layout(asc::te::make_shape(1L), asc::te::make_stride(1L));
        auto alphaTensor = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ bfloat16_t*>(alphaGM)), layout);
        alpha = alphaTensor[0];
        const float value = AscendC::Cast(alpha);
        needClamp = value > 0.0f && value < 1.0f;
    }

    using Mode = Blaze::Epilogue::Block::RotateQuantTileMode;
    const Mode mode = data.quantSchedule == QuantSchedule::Local ?
                          Mode::Local :
                          (data.quantSchedule == QuantSchedule::Exchange ? Mode::Exchange : Mode::Workspace);
    typename BlockEpilogue::PendingTile pending{};
    const uint32_t maximaOffset = data.fixpipeReceiveBytes + data.level0ScaleUbOffset + data.level0ScaleUbBytes;
    const typename BlockEpilogue::Params epilogueParams{
        {{yGM,
          level1ScaleGM,
          {data.M, data.N, data.rotK, data.rotationMatricesPerGroup},
          bfloat16_t{0.0f},
          false,
          data.axis,
          data.roundMode,
          data.scaleAlg,
          data.dstTypeMax,
          data.invDstTypeMax,
          data.ubDB,
          true},
         {level0ScaleGM, data.level0ScalesPerRow, data.quantRows, data.rotK, data.fixpipeReceiveBytes, data.rotK, 0,
          data.level0ScaleUbOffset, alpha, needClamp}},
        {mode, workspace, data.maxRowsPerAiv, maximaOffset, &pending}};
    using Params = typename MatmulKernel::Params;
    constexpr bool SPLIT_M = true;
    MatmulKernel kernel;
    if constexpr (EnableGrouped) {
        // GMM keeps the original shape and resolves each group through its scheduler.
        const int64_t initialM = data.rotationMatricesPerGroup == 1 ?
                                     static_cast<int64_t>(data.M) * data.rotationBlocksPerRow :
                                     data.M;
        Params params{{data.M, data.N, data.rotK, data.rotationMatricesPerGroup}, // problemShape
                      {xGM, rotationGM, nullptr, nullptr, groupListGM, nullptr, data.rotK, data.mL1, data.rotK,
                       data.rotK, data.baseM, data.rotK, data.baseK, 2, 2, static_cast<uint64_t>(SPLIT_M),
                       static_cast<uint8_t>(data.ubDB), 0, 0}, // mmParams
                      epilogueParams,
                      {static_cast<int32_t>(data.mL1), static_cast<int32_t>(data.rotK), 1, 1, 1, 1, 0, data.groupNum,
                       initialM, true, true, true, false, false, static_cast<uint32_t>(sizeof(XType)),
                       static_cast<uint32_t>(data.groupListType), BlockScheduler::MatrixView::BatchTransposedA,
                       SPLIT_M},                                                                  // schedulerParams
                      {data.groupNum, 0, static_cast<uint32_t>(data.groupListType), 1, 1, 1, 0}}; // gmmParams
        kernel(params);
    } else {
        // Shared rotation folds feature slices into M; independent rotations use batch.
        const int64_t effectiveM = data.rotationMatricesPerGroup == 1 ?
                                       static_cast<int64_t>(data.M) * (data.N / data.rotK) :
                                       data.M;
        Params params{{effectiveM, data.rotK, data.rotK, data.rotationMatricesPerGroup, 1}, // problemShape
                      {xGM, rotationGM, nullptr, nullptr, nullptr, nullptr, data.rotK, data.mL1, data.rotK, data.rotK,
                       data.baseM, data.rotK, data.baseK, 2, 2, static_cast<uint64_t>(SPLIT_M),
                       static_cast<uint8_t>(data.ubDB), 0, 0}, // mmadParams
                      epilogueParams,
                      // Preserve the Host tile boundaries without additional tail splitting.
                      {{data.mL1, data.rotK, data.rotK, 0, 0, 0, 1, 1, 1, 1}}}; // schParams
        if (mode == Mode::Exchange) {
            params.schParams.singleWave = true;
            for (uint64_t first = 0; first < data.taskCount; first += data.usedCoreNum) {
                pending = {};
                params.schParams.firstTask = first;
                kernel(params);
                if ASCEND_IS_AIV {
                    // Every AIV, including idle lanes, publishes its MTE3 writes before any peer reads.
                    constexpr uint16_t peerMaxFlag = 8;
                    AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(peerMaxFlag);
                    AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(peerMaxFlag);
                    const auto previous = asc_get_saturation_strategy();
                    asc_set_saturation_strategy(asc_override_strategy::USE_API);
                    BlockEpilogue epilogue;
                    epilogue.Init(epilogueParams);
                    epilogue.FinishExchange(pending);
                    asc_set_saturation_strategy(previous);
                }
            }
            return;
        }
        kernel(params);
    }
    if (mode == Mode::Workspace) {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<false>();
        if ASCEND_IS_AIV {
            const auto previous = asc_get_saturation_strategy();
            asc_set_saturation_strategy(asc_override_strategy::USE_API);
            BlockEpilogue epilogue;
            epilogue.Init(epilogueParams);
            int64_t rows = data.M;
            if constexpr (EnableGrouped) {
                rows = CoveredRows(groupListGM, data);
            }
            const uint32_t lane = Blaze::Gemm::GetCurrentBlockIdx() * AIV_NUM_RATIO + AscendC::GetSubBlockIdx();
            epilogue.FinishWorkspace(rows, lane, data.usedCoreNum * AIV_NUM_RATIO);
            asc_set_saturation_strategy(previous);
        }
    }
}
} // namespace RotateDualLevelQuantNS
