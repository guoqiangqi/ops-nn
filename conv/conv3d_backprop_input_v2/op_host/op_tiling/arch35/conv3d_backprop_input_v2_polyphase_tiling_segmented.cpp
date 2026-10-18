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
 * \file conv3d_backprop_input_v2_polyphase_tiling_segmented.cpp
 * \brief Polyphase segmented tiling.
 */

#include "conv3d_backprop_input_v2_polyphase_tiling_common.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace Polyphase {

bool SegmentedProduct(uint64_t left, uint64_t right, uint64_t& result)
{
    if (right != 0U && left > UINT64_MAX / right) {
        return false;
    }
    result = left * right;
    return true;
}

uint64_t SegmentedCost(uint64_t left, uint64_t right)
{
    uint64_t result = 0U;
    return SegmentedProduct(left, right, result) ? result : UINT64_MAX;
}

bool IsSegmentedDepthwise(const Conv3dBpInputV2RunInfo& run, bool bias)
{
    if (bias || !IsDepthwise(run) || run.batch_n < 1 || run.groups < 1 || run.dedy_w < 1 || run.dedx_w < 1 ||
        run.kernel_w < 1 || run.stride_w < 1 || run.stride_w > PHASE_MAX_STRIDE || run.dilation_w != 1 ||
        run.pad_l < 0 || run.pad_r < 0) {
        return false;
    }
    const int64_t wi = run.dedy_w;
    const int64_t kw = run.kernel_w;
    const int64_t stride = run.stride_w;
    if (wi - 1 > (INT64_MAX - kw) / stride) {
        return false;
    }
    const int64_t extent = (wi - 1) * stride + kw;
    if (run.pad_l >= extent || run.pad_r >= extent - run.pad_l || extent - run.pad_l - run.pad_r != run.dedx_w) {
        return false;
    }
    // Byte offsets and scalar signed halo coordinates are checked separately from ranking costs.
    uint64_t nc = 0U;
    uint64_t elements = 0U;
    if (!SegmentedProduct(run.batch_n, run.groups, nc)) {
        return false;
    }
    for (uint64_t width : {static_cast<uint64_t>(run.dedy_w), static_cast<uint64_t>(run.dedx_w)}) {
        if (!SegmentedProduct(nc, width, elements) || elements > static_cast<uint64_t>(INT64_MAX) / sizeof(uint16_t)) {
            return false;
        }
    }
    return SegmentedProduct(run.groups, run.kernel_w, elements) &&
           elements <= static_cast<uint64_t>(INT64_MAX) / sizeof(uint16_t);
}

bool SegmentedFits(const Conv3dBpInputV2RunInfo& run, const Resources& resources, uint64_t m, uint64_t cap)
{
    if (m < CUBE_BLOCK || m > MAX_BASE_M || m % CUBE_BLOCK != 0U || cap == 0U || cap > SEGMENT_CAPACITY) {
        return false;
    }
    const uint64_t a1 = BF16_ROW_BYTES * (m + cap - 1U);
    const uint64_t b1 = (DOUBLE_BUFFER * FRACTAL_BYTES) * cap;
    const uint64_t l0a = DOUBLE_BUFFER * Ops::Base::CeilAlign<uint64_t>(BF16_ROW_BYTES * m * cap, L0_AB_ALIGN);
    const uint64_t l0b = DOUBLE_BUFFER * Ops::Base::CeilAlign<uint64_t>(FRACTAL_BYTES * cap, L0_AB_ALIGN);
    const uint64_t l0c = Ops::Base::CeilAlign<uint64_t>(FP32_ROW_BYTES * m, L0_C_ALIGN);
    const uint64_t row = Ops::Base::CeilAlign<uint64_t>(static_cast<uint64_t>(run.stride_w) * m, VECTOR_BF16);
    const uint64_t aiv0 = DOUBLE_BUFFER * (BF16_ROW_BYTES * run.stride_w * m + DW_ROW_BYTES * row);
    const uint64_t aiv1 = (FILTER_PACK_BUFFERS * FRACTAL_BYTES) * cap + VECTOR_BYTES;
    const uint64_t ub = std::min(resources.ub, SEGMENTED_UB_BYTES);
    return a1 + b1 <= resources.l1 && l0a <= resources.l0a && l0b <= resources.l0b && l0c <= resources.l0c &&
           aiv0 <= ub && aiv1 <= ub && static_cast<uint64_t>(run.stride_w) * CUBE_BLOCK * m <= GATHER_INDEX_LIMIT;
}

uint64_t SegmentedPhaseBoundary(uint64_t stride, uint64_t active, uint64_t pad, uint64_t groups, uint64_t group)
{
    if (group == 0U) {
        return 0U;
    }
    if (group == groups) {
        return stride;
    }
    const uint64_t ordinal = Ops::Base::CeilDiv(group * active, groups);
    if (active == stride) {
        return ordinal;
    }
    const uint64_t first = (stride - pad % stride) % stride;
    const uint64_t wrapped = first + active > stride ? first + active - stride : 0U;
    return ordinal < wrapped ? ordinal : first + ordinal - wrapped;
}

bool SegmentedParallelFits(const Conv3dBpInputV2RunInfo& run, const Resources& resources, const Plan& plan,
                           uint64_t width)
{
    const uint64_t m = plan.baseM;
    const uint64_t pitch = Ops::Base::CeilAlign<uint64_t>(width, CUBE_BLOCK);
    const uint64_t row = Ops::Base::CeilAlign<uint64_t>(m * pitch, VECTOR_BF16);
    return SegmentedFits(run, resources, m, plan.ka) && width != 0U && width <= static_cast<uint64_t>(run.stride_w) &&
           CUBE_BLOCK * m * width <= GATHER_INDEX_LIMIT &&
           DOUBLE_BUFFER * (BF16_ROW_BYTES * width * m + DW_ROW_BYTES * row) <=
               std::min(resources.ub, SEGMENTED_UB_BYTES);
}

void RefineSegmentedParallel(const Conv3dBpInputV2RunInfo& run, const Resources& resources, Plan& plan)
{
    const uint64_t stride = run.stride_w;
    const uint64_t active = std::min(static_cast<uint64_t>(run.kernel_w), stride);
    uint64_t tasks = 0U;
    if (active < MIN_PARALLEL_PHASES || static_cast<uint64_t>(run.dedx_w) <= stride ||
        !SegmentedProduct(plan.mDim, plan.nDim, tasks) || !SegmentedProduct(tasks, run.batch_n, tasks) || tasks == 0U ||
        resources.cores / tasks < MIN_PHASE_GROUPS) {
        return;
    }
    const uint64_t limit = std::min(active, resources.cores / tasks);
    bool found = false;
    std::array<uint64_t, PHASE_GROUP_RANK_SIZE> best{};
    for (uint64_t groups = MIN_PHASE_GROUPS; groups <= limit; ++groups) {
        uint64_t width = 0U;
        uint64_t previous = 0U;
        for (uint64_t group = 1U; group <= groups; ++group) {
            const uint64_t boundary = SegmentedPhaseBoundary(stride, active, run.pad_l, groups, group);
            width = std::max(width, boundary - previous);
            previous = boundary;
        }
        if (!SegmentedParallelFits(run, resources, plan, width)) {
            continue;
        }
        const std::array<uint64_t, PHASE_GROUP_RANK_SIZE> rank{
            Ops::Base::CeilDiv(active, groups), Ops::Base::CeilAlign<uint64_t>(width, CUBE_BLOCK), groups};
        if (!found || rank < best) {
            found = true;
            best = rank;
            plan.phaseGroups = static_cast<uint32_t>(groups);
            plan.phaseWidth = static_cast<uint32_t>(width);
            plan.coreNum = static_cast<uint32_t>(tasks * groups);
        }
    }
}

void SetDepthwiseSegmentedPlan(uint64_t m, uint64_t cap, uint64_t mDim, uint64_t nDim, uint64_t cores, Plan& plan)
{
    plan = Plan{};
    plan.segmentedDepthwise = true;
    plan.baseM = m;
    plan.baseK = CUBE_BLOCK * cap;
    plan.singleCoreM = m;
    plan.mDim = mDim;
    plan.nDim = nDim;
    plan.coreNum = cores;
    plan.ka = cap;
    plan.residency = ONE_PHASE;
    SetSegments(plan.baseK, plan.baseK, plan);
}

uint64_t CountDepthwiseSegments(const Conv3dBpInputV2RunInfo& run, uint64_t m, uint64_t cap)
{
    const uint64_t stride = run.stride_w;
    const uint64_t padPhase = static_cast<uint64_t>(run.pad_l) % stride;
    uint64_t segments = 0U;
    for (uint64_t r = 0U; r < std::min(stride, static_cast<uint64_t>(run.dedx_w)); ++r) {
        const uint64_t k0 = (r + padPhase) % stride;
        if (k0 < static_cast<uint64_t>(run.kernel_w)) {
            const uint64_t q = 1U + (static_cast<uint64_t>(run.kernel_w) - 1U - k0) / stride;
            segments += Ops::Base::CeilDiv(std::min(q, static_cast<uint64_t>(run.dedy_w) + m - 1U), cap);
        }
    }
    return segments;
}

bool BuildSegmentedDepthwise(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan)
{
    if (!IsSegmentedDepthwise(run, bias) || resources.cores == 0U) {
        return false;
    }
    const uint64_t stride = run.stride_w;
    const uint64_t width = Ops::Base::CeilDiv<uint64_t>(run.dedx_w, stride);
    const uint64_t nDim = Ops::Base::CeilDiv<uint64_t>(run.groups, CUBE_BLOCK);
    const uint64_t maxQ = Ops::Base::CeilDiv<uint64_t>(run.kernel_w, stride);
    bool found = false;
    std::array<uint64_t, DEPTHWISE_RANK_SIZE> best{};
    for (uint64_t m = CUBE_BLOCK; m <= MAX_BASE_M; m += CUBE_BLOCK) {
        const uint64_t cap = std::min({maxQ, static_cast<uint64_t>(run.dedy_w) + m - 1U,
                                       static_cast<uint64_t>(SEGMENT_CAPACITY), resources.l0a / (FP32_ROW_BYTES * m),
                                       resources.l0b / (DOUBLE_BUFFER * FRACTAL_BYTES)});
        if (!SegmentedFits(run, resources, m, cap)) {
            continue;
        }
        const uint64_t mDim = Ops::Base::CeilDiv(width, m);
        uint64_t tasks = 0U;
        if (mDim > UINT32_MAX || nDim > UINT32_MAX || !SegmentedProduct(nDim, mDim, tasks) ||
            !SegmentedProduct(tasks, run.batch_n, tasks) || tasks == 0U) {
            continue;
        }
        const uint64_t cores = std::min(tasks, resources.cores);
        const uint64_t waves = Ops::Base::CeilDiv(tasks, cores);
        const uint64_t segments = CountDepthwiseSegments(run, m, cap);
        const uint64_t work = SegmentedCost(tasks, segments);
        const std::array<uint64_t, DEPTHWISE_RANK_SIZE> rank{
            SegmentedCost(waves, segments),
            SegmentedCost(waves, stride * m),
            SegmentedCost(work, FRACTAL_BYTES * m * cap),
            SegmentedCost(work, BF16_ROW_BYTES * (m + cap - 1U) + DW_SEGMENT_TRANSFER_BYTES * cap),
            tasks,
            UINT64_MAX - m};
        if (!found || rank < best) {
            found = true;
            best = rank;
            SetDepthwiseSegmentedPlan(m, cap, mDim, nDim, cores, plan);
        }
    }
    if (found) {
        RefineSegmentedParallel(run, resources, plan);
    }
    return found;
}

bool SegmentedPlanContract(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, const Plan& plan)
{
    if (plan.phaseGroups > 1U) {
        uint64_t baseTasks = 0U;
        if (!SegmentedProduct(plan.mDim, plan.nDim, baseTasks) ||
            !SegmentedProduct(baseTasks, run.batch_n, baseTasks)) {
            return false;
        }
        Plan serial = plan;
        serial.phaseGroups = 1U;
        serial.phaseWidth = 0U;
        serial.coreNum = static_cast<uint32_t>(std::min(baseTasks, resources.cores));
        if (!SegmentedPlanContract(run, bias, resources, serial)) {
            return false;
        }
        RefineSegmentedParallel(run, resources, serial);
        return serial.phaseGroups == plan.phaseGroups && serial.phaseWidth == plan.phaseWidth &&
               serial.coreNum == plan.coreNum;
    }
    uint64_t tasks = 0U;
    return IsSegmentedDepthwise(run, bias) && plan.mode == Mode::PHASED && !plan.coarse && !plan.persistL0 &&
           plan.residency == ONE_PHASE && plan.baseN == CUBE_BLOCK && plan.baseK == CUBE_BLOCK * plan.ka &&
           plan.fullK == plan.baseK && plan.kSegments == 1U && plan.kTail == plan.baseK &&
           plan.singleCoreM == plan.baseM && SegmentedFits(run, resources, plan.baseM, plan.ka) &&
           plan.mDim ==
               Ops::Base::CeilDiv<uint64_t>(Ops::Base::CeilDiv<uint64_t>(run.dedx_w, run.stride_w), plan.baseM) &&
           plan.nDim == Ops::Base::CeilDiv<uint64_t>(run.groups, CUBE_BLOCK) &&
           SegmentedProduct(plan.mDim, plan.nDim, tasks) && SegmentedProduct(tasks, run.batch_n, tasks) &&
           plan.coreNum != 0U && plan.coreNum == std::min(tasks, resources.cores);
}

bool IsExpandedDense(const Conv3dBpInputV2RunInfo& run, bool bias)
{
    if (!bias || run.groups != 1 || IsDepthwise(run) || run.batch_n < 1 || run.dedy_w < 1 || run.dedx_w < 1 ||
        run.dedy_cout < 1 || run.dedy_cout > MAX_CHANNELS || run.dedx_cin < 1 || run.dedx_cin > MAX_CHANNELS ||
        run.stride_w < 1 || run.stride_w > PHASE_MAX_STRIDE || run.kernel_w < 1 || run.kernel_w % run.stride_w != 0 ||
        run.dilation_w != 1 || run.pad_l < 0 || run.pad_r < 0) {
        return false;
    }
    const int64_t wi = run.dedy_w;
    const int64_t kw = run.kernel_w;
    const int64_t stride = run.stride_w;
    if (wi - 1 > (INT64_MAX - kw) / stride) {
        return false;
    }
    const int64_t extent = (wi - 1) * stride + kw;
    if (run.pad_l >= extent || run.pad_r >= extent - run.pad_l || extent - run.pad_l - run.pad_r != run.dedx_w) {
        return false;
    }
    uint64_t elements = 0U;
    for (const auto& shape :
         {std::array<uint64_t, TENSOR_EXTENT_COUNT>{static_cast<uint64_t>(run.batch_n),
                                                    static_cast<uint64_t>(run.dedy_cout), static_cast<uint64_t>(wi)},
          std::array<uint64_t, TENSOR_EXTENT_COUNT>{static_cast<uint64_t>(run.batch_n),
                                                    static_cast<uint64_t>(run.dedx_cin),
                                                    static_cast<uint64_t>(run.dedx_w)},
          std::array<uint64_t, TENSOR_EXTENT_COUNT>{static_cast<uint64_t>(run.dedy_cout),
                                                    static_cast<uint64_t>(run.dedx_cin), static_cast<uint64_t>(kw)}}) {
        if (!SegmentedProduct(shape[0], shape[1], elements) ||
            !SegmentedProduct(elements, shape[TENSOR_WIDTH_AXIS], elements) ||
            elements > static_cast<uint64_t>(INT64_MAX) / sizeof(uint16_t)) {
            return false;
        }
    }
    return true;
}

bool DenseSegmentedFits(const Resources& resources, uint64_t m, uint64_t channels, uint64_t cap, uint64_t baseK,
                        uint64_t phases)
{
    const uint64_t a1 = Ops::Base::CeilAlign<uint64_t>(BF16_BYTES * channels * (m + cap - 1U), DATA_BLOCK_BYTES);
    const uint64_t b1 = BF16_BYTES * channels * cap * CUBE_BLOCK;
    const uint64_t row = m * CUBE_BLOCK;
    const uint64_t bank = Ops::Base::CeilAlign<uint64_t>(
        PHASE_BYTES * phases * CUBE_BLOCK * m + BF16_BYTES * CUBE_BLOCK * row + CUBE_BLOCK * sizeof(float),
        DATA_BLOCK_BYTES);
    const uint64_t ub = std::min(resources.ub, SEGMENTED_UB_BYTES);
    return (m == DENSE_TILE_M || m == CUBE_BLOCK) && channels != 0U && channels <= MAX_CHANNELS &&
           channels % CUBE_BLOCK == 0U && cap != 0U && cap <= SEGMENT_CAPACITY && baseK != 0U && baseK <= MAX_MMAD_K &&
           phases != 0U && phases <= DENSE_PHASE_GROUP && a1 + DOUBLE_BUFFER * b1 <= resources.l1 &&
           BUFFERED_BF16_BYTES * m * baseK <= resources.l0a &&
           BUFFERED_BF16_BYTES * CUBE_BLOCK * baseK <= resources.l0b && FP32_BYTES * m * CUBE_BLOCK <= resources.l0c &&
           b1 <= ub && DOUBLE_BUFFER * bank + Ops::Base::CeilAlign<uint64_t>(BF16_BYTES * row, DATA_BLOCK_BYTES) <= ub;
}

void SetDenseSegmentedPlan(uint64_t m, uint64_t baseK, uint64_t channels, uint64_t cap, uint64_t stride, uint64_t mDim,
                           uint64_t nDim, uint64_t dDim, uint64_t phases, uint64_t tasks, const Resources& resources,
                           Plan& plan)
{
    plan = Plan{};
    plan.segmentedDense = true;
    plan.baseM = static_cast<uint32_t>(m);
    plan.singleCoreM = plan.baseM;
    plan.baseK = static_cast<uint32_t>(baseK);
    plan.channels = static_cast<uint32_t>(channels);
    plan.ka = static_cast<uint32_t>(cap);
    plan.kb = static_cast<uint32_t>(stride);
    plan.mDim = static_cast<uint32_t>(mDim);
    plan.nDim = static_cast<uint32_t>(nDim);
    plan.phaseGroups = static_cast<uint32_t>(dDim);
    plan.phaseWidth = static_cast<uint32_t>(phases);
    plan.coreNum = static_cast<uint32_t>(std::min(tasks, resources.cores));
    plan.residency = ONE_PHASE;
}

bool BuildSegmentedDense(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan)
{
    if (!IsExpandedDense(run, bias) || resources.cores == 0U) {
        return false;
    }
    const uint64_t channels = Ops::Base::CeilAlign<uint64_t>(run.dedy_cout, CUBE_BLOCK);
    const uint64_t stride = run.stride_w;
    const uint64_t phases = std::min(stride, static_cast<uint64_t>(DENSE_PHASE_GROUP));
    const uint64_t dDim = Ops::Base::CeilDiv(std::min(stride, static_cast<uint64_t>(run.dedx_w)), phases);
    const uint64_t nDim = Ops::Base::CeilDiv<uint64_t>(run.dedx_cin, CUBE_BLOCK);
    const uint64_t width = Ops::Base::CeilDiv<uint64_t>(run.dedx_w, stride);
    for (uint64_t m : {DENSE_TILE_M, CUBE_BLOCK}) {
        const uint64_t kLimit = std::min({static_cast<uint64_t>(MAX_MMAD_K), resources.l0a / (BUFFERED_BF16_BYTES * m),
                                          resources.l0b / (BUFFERED_BF16_BYTES * CUBE_BLOCK)});
        for (uint64_t cap = std::min<uint64_t>(run.kernel_w / stride, SEGMENT_CAPACITY); cap != 0U; --cap) {
            const uint64_t channelTile = std::min(channels, kLimit / (CUBE_BLOCK * cap) * CUBE_BLOCK);
            const uint64_t baseK = channelTile * cap;
            if (!DenseSegmentedFits(resources, m, channels, cap, baseK, phases)) {
                continue;
            }
            const uint64_t mDim = Ops::Base::CeilDiv(width, m);
            uint64_t tasks = 0U;
            if (mDim > UINT32_MAX || !SegmentedProduct(mDim, nDim, tasks) || !SegmentedProduct(tasks, dDim, tasks) ||
                !SegmentedProduct(tasks, run.batch_n, tasks) || tasks == 0U) {
                return false;
            }
            SetDenseSegmentedPlan(m, baseK, channels, cap, stride, mDim, nDim, dDim, phases, tasks, resources, plan);
            return SetSegments(channels * cap, baseK, plan);
        }
    }
    return false;
}

bool DenseSegmentedPlanContract(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources,
                                const Plan& plan)
{
    Plan expected{};
    return BuildSegmentedDense(run, bias, resources, expected) && plan.mode == Mode::PHASED &&
           !plan.segmentedDepthwise && !plan.coarse && !plan.persistL0 && plan.enlarge == 1U &&
           plan.residency == expected.residency && plan.baseM == expected.baseM && plan.baseN == expected.baseN &&
           plan.baseK == expected.baseK && plan.singleCoreM == expected.singleCoreM &&
           plan.channels == expected.channels && plan.ka == expected.ka && plan.kb == expected.kb &&
           plan.mDim == expected.mDim && plan.nDim == expected.nDim && plan.phaseGroups == expected.phaseGroups &&
           plan.phaseWidth == expected.phaseWidth && plan.coreNum == expected.coreNum && plan.fullK == expected.fullK &&
           plan.kSegments == expected.kSegments && plan.kTail == expected.kTail;
}

} // namespace Polyphase
} // namespace Conv
} // namespace NN
} // namespace Ops
