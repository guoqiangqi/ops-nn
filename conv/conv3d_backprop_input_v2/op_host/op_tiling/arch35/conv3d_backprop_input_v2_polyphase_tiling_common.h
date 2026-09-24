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
 * \file conv3d_backprop_input_v2_polyphase_tiling_common.h
 * \brief Shared Polyphase tiling limits, plan and internal entry points.
 */

#ifndef CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_COMMON_H
#define CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_COMMON_H

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <util/math_util.h>
#include "conv3d_backprop_input_v2_polyphase_tiling.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace Polyphase {

using Ops::NN::Conv::Conv3dBpInputV2RunInfo;
using Ops::NN::Conv::PlatformInfo;

constexpr uint32_t CUBE_BLOCK = 16U;
constexpr uint32_t AIV_PER_AIC = 2U;
constexpr uint32_t MAX_CORES = 36U;
constexpr uint32_t DATA_BLOCK_BYTES = 32U;
constexpr uint32_t VECTOR_BYTES = 256U;
constexpr uint32_t MAX_LOAD_WIDTH = 65535U;
constexpr uint32_t MAX_MMAD_K = 4095U;
constexpr uint8_t ALL_PHASES = 1U;
constexpr uint8_t ONE_PHASE = 2U;
constexpr uint8_t VERSION = 2U;
constexpr uint8_t BIAS_FLAG = 1U;
constexpr uint8_t DENSE_FLAG = 2U;
constexpr uint8_t PERSIST_L0_FLAG = 8U;
constexpr uint8_t DUAL_AIV_FLAG = 16U;
constexpr uint8_t SEGMENTED_DEPTHWISE_FLAG = 32U;
constexpr uint8_t SEGMENTED_PARALLEL_FLAG = 64U;
constexpr uint32_t SEGMENT_CAPACITY = 64U;
constexpr uint8_t SEGMENTED_DENSE_FLAG = 128U;
constexpr uint64_t SEGMENTED_UB_BYTES = 221184U;
constexpr size_t TRANSPOSE_OUTPUT_PADDING_INDEX = 5U;

constexpr uint32_t DOUBLE_BUFFER = 2U;
constexpr uint32_t FILTER_PACK_BUFFERS = 2U;
constexpr uint32_t MIN_GROUP_ENLARGE = 2U;
constexpr uint32_t BF16_BYTES = sizeof(uint16_t);
constexpr uint32_t FP32_BYTES = sizeof(float);
constexpr uint32_t BUFFERED_BF16_BYTES = DOUBLE_BUFFER * BF16_BYTES;
constexpr uint32_t MAC_OPERATIONS = 2U;
constexpr uint32_t TENSOR_EXTENT_COUNT = 3U;
constexpr uint32_t TENSOR_WIDTH_AXIS = 2U;
constexpr uint32_t BF16_ROW_BYTES = CUBE_BLOCK * BF16_BYTES;
constexpr uint32_t FP32_ROW_BYTES = CUBE_BLOCK * FP32_BYTES;
constexpr uint32_t FRACTAL_BYTES = CUBE_BLOCK * CUBE_BLOCK * BF16_BYTES;
constexpr uint32_t DW_ROW_BYTES = (CUBE_BLOCK + 1U) * BF16_BYTES;
constexpr uint32_t PHASE_BYTES = FP32_BYTES + BF16_BYTES;
constexpr uint32_t DW_SEGMENT_TRANSFER_BYTES = 4U * FRACTAL_BYTES + BF16_ROW_BYTES;
constexpr uint32_t VECTOR_BF16 = VECTOR_BYTES / BF16_BYTES;
constexpr uint32_t VECTOR_FP32 = VECTOR_BYTES / FP32_BYTES;
constexpr uint32_t GATHER_COLUMNS = VECTOR_BF16 / CUBE_BLOCK;
constexpr uint32_t L0_AB_ALIGN = 512U;
constexpr uint32_t L0_C_ALIGN = 1024U;
constexpr uint32_t C0_BITS = 4U;
constexpr uint32_t MAX_CHANNELS = 768U;
constexpr uint32_t MAX_BASE_M = 256U;
constexpr uint32_t DIRECT_UB_BYTES = 253952U;
constexpr uint32_t DIRECT_MAX_M = 16384U;
constexpr uint32_t DIRECT_MAX_N = 1024U;
constexpr uint32_t DIRECT_MAX_WIDTH = 65520U;
constexpr uint32_t DIRECT_MAX_STRIDE = 64U;
constexpr uint32_t PHASE_MAX_STRIDE = 63U;
constexpr uint32_t NDDMA_UB_STRIDE_BITS = 20U;
constexpr uint32_t NDDMA_GM_STRIDE_BITS = 40U;
constexpr uint32_t GATHER_INDEX_LIMIT = static_cast<uint32_t>(UINT16_MAX) + 1U;
constexpr uint32_t MIN_PARALLEL_PHASES = 8U;
constexpr uint32_t MIN_PHASE_GROUPS = 2U;
constexpr uint32_t DENSE_PHASE_GROUP = 8U;
constexpr uint32_t DENSE_TILE_M = 32U;
constexpr uint32_t STRICT_DW_STRIDE = 2U;
constexpr uint32_t STRICT_DW_KERNEL = 12U;
constexpr uint32_t STRICT_DENSE_CHANNEL_RATIO = 2U;
constexpr uint32_t STRICT_DENSE_TAPS = 2U;
constexpr uint32_t FULL_TAP_MIN_STRIDE = 2U;
constexpr uint32_t FULL_TAP_MAX_STRIDE = 5U;
constexpr uint32_t INTERLEAVE_STRIDE = 2U;
constexpr uint32_t ORIGINAL_RANK_SIZE = 12U;
constexpr uint32_t DEPTHWISE_RANK_SIZE = 6U;
constexpr uint32_t PHASE_GROUP_RANK_SIZE = 3U;
constexpr uint32_t REFINE_RATIO_DENOMINATOR = 4U;
constexpr uint32_t REFINE_MAX_OVERHEAD_NUMERATOR = 5U;
constexpr uint32_t COMPUTE_RESIDENT_CHANNEL_BLOCKS = 48U;
constexpr uint32_t BOUNDED_DIRECT_CHANNEL_BLOCKS = 6U;
constexpr uint32_t BOUNDED_DIRECT_OUTPUT_WIDTH = 16384U;
constexpr uint32_t CONV_DIMENSIONS = 5U;
constexpr uint32_t PROTOCOL_SIZE = 4U;
constexpr uint32_t VERSION_INDEX = 0U;
constexpr uint32_t MODE_INDEX = 1U;
constexpr uint32_t RESIDENCY_INDEX = 2U;
constexpr uint32_t FLAGS_INDEX = 3U;
constexpr uint32_t A_FULL = 1U;
constexpr uint32_t B_FULL = 2U;
constexpr uint32_t AB_FULL = A_FULL | B_FULL;
constexpr uint32_t RESIDENCY_CHOICES = AB_FULL + 1U;
constexpr int32_t TILING_PRIORITY = 95;
// Existing cost-model coefficients, preserved to keep candidate ordering unchanged.
constexpr long double MODEL_CUBE_THROUGHPUT = 8192.0L;
constexpr long double MODEL_TRANSFER_THROUGHPUT = 128.0L;
constexpr long double MODEL_EPILOGUE_THROUGHPUT = 64.0L;
constexpr long double MODEL_TRANSFER_SETUP = 8.0L;
constexpr long double MODEL_K_TILE_SETUP = 2.0L;
constexpr long double MODEL_BF16_BYTES = 2.0L;
constexpr long double MODEL_MAC_OPERATIONS = 2.0L;
constexpr long double MODEL_FP32_BYTES = 4.0L;
constexpr long double MODEL_PACK_OPERATIONS = 14.0L;
constexpr long double MODEL_PACK_SETUP = 32.0L;
constexpr long double GROUP_REFINE_MAX_COST_RATIO = 0.95L;
constexpr uint32_t MODEL_VECTOR_SETUP = 6U;
constexpr uint32_t MODEL_BIAS_SETUP = 2U;
constexpr uint32_t MODEL_TAP_SETUP = 5U;
constexpr uint32_t MODEL_PHASE_SETUP = 8U;
constexpr uint32_t MODEL_GROUP_TRANSFER_SETUP = 8U;
constexpr uint32_t MODEL_TASK_SETUP = 16U;

enum class Mode : uint8_t {
    PHASED = 0U,
    DIRECT_DENSE = 2U,
};

struct Resources {
    uint64_t cores = 0U;
    uint64_t l1 = 0U;
    uint64_t l0a = 0U;
    uint64_t l0b = 0U;
    uint64_t l0c = 0U;
    uint64_t ub = 0U;
};

struct Plan {
    Mode mode = Mode::PHASED;
    uint32_t baseM = 0U;
    uint32_t baseN = CUBE_BLOCK;
    uint32_t baseK = 0U;
    uint32_t singleCoreM = 0U;
    uint32_t mDim = 0U;
    uint32_t nDim = 0U;
    uint32_t coreNum = 0U;
    uint32_t fullK = 0U;
    uint32_t kSegments = 0U;
    uint32_t kTail = 0U;
    uint32_t channels = 0U;
    uint32_t ka = 0U;
    uint32_t kb = 0U;
    uint32_t enlarge = 1U;
    uint8_t residency = 0U;
    bool persistL0 = false;
    bool segmentedDepthwise = false;
    uint32_t phaseGroups = 1U;
    uint32_t phaseWidth = 0U;
    bool segmentedDense = false;
};

inline bool SetSegments(uint64_t fullK, uint64_t baseK, Plan& plan)
{
    if (fullK == 0U || baseK == 0U || fullK > UINT32_MAX || baseK > UINT32_MAX) {
        return false;
    }
    const uint64_t segments = Ops::Base::CeilDiv(fullK, baseK);
    const uint64_t tail = fullK - (segments - 1U) * baseK;
    if (segments > UINT32_MAX || tail == 0U || tail > baseK) {
        return false;
    }
    plan.fullK = static_cast<uint32_t>(fullK);
    plan.kSegments = static_cast<uint32_t>(segments);
    plan.kTail = static_cast<uint32_t>(tail);
    return true;
}

inline bool IsDepthwise(const Conv3dBpInputV2RunInfo& run)
{
    return run.groups == run.dedy_cout && run.groups == run.dedx_cin;
}

inline bool IsStrictDepthwise(const Conv3dBpInputV2RunInfo& run, bool bias)
{
    return !bias && IsDepthwise(run) && run.stride_w == STRICT_DW_STRIDE && run.kernel_w == STRICT_DW_KERNEL &&
           run.dilation_w == 1 && run.pad_l == 0 && run.pad_r == 0;
}

inline bool IsStrictDense(const Conv3dBpInputV2RunInfo& run)
{
    return run.groups == 1 && run.dedy_cout % static_cast<int32_t>(CUBE_BLOCK) == 0 &&
           run.dedy_cout == STRICT_DENSE_CHANNEL_RATIO * run.dedx_cin && run.stride_w >= FULL_TAP_MIN_STRIDE &&
           run.stride_w <= FULL_TAP_MAX_STRIDE && run.kernel_w == STRICT_DENSE_TAPS * run.stride_w &&
           run.dilation_w == 1 && run.pad_l == 0 && run.pad_r == 0;
}

// Admission boundaries calibrated on the validated 32-core corpus, not latency equations.
constexpr uint32_t LEGACY_SMALL_CHANNELS = 32U;
constexpr uint32_t LEGACY_FANOUT_CHANNELS = 256U;
constexpr uint32_t LEGACY_MAX_TAPS_PER_STRIDE = 2U;
constexpr uint32_t LEGACY_HIGH_STRIDE = 32U;
constexpr uint32_t LEGACY_SMALL_INPUT_ROWS = 32U;
constexpr uint32_t LEGACY_SMALL_OUTPUT_ROWS = 128U;
constexpr uint32_t LEGACY_PARALLEL_STRIDE_LIMIT = 40U;
constexpr uint32_t LEGACY_AMORTIZED_TAPS = 4U;
constexpr uint32_t LEGACY_AMORTIZED_TILES = 2U;
constexpr uint32_t LEGACY_HALF_CHANNELS = CUBE_BLOCK / 2U;
constexpr uint32_t LEGACY_SMALL_M = 32U;
constexpr uint32_t LEGACY_MAX_SMALL_M_ITERATIONS = 16U;
constexpr uint32_t LEGACY_DENSE_PHASE_LIMIT = 4U;
constexpr uint8_t LEGACY_FULL_KERNEL_MODE = 0U;

enum class LegacyPreference : uint8_t { NONE, FULL_FILTER, TILED_FILTER };

inline uint64_t LegacyPhaseTaps(const Conv3dBpInputV2RunInfo& run)
{
    const uint64_t kernelW = static_cast<uint64_t>(run.kernel_w);
    const uint64_t strideW = static_cast<uint64_t>(run.stride_w);
    return kernelW / strideW + (kernelW % strideW != 0U);
}

inline LegacyPreference DirectLegacyPreference(const Conv3dBpInputV2RunInfo& run, uint64_t cores)
{
    const uint64_t inputChannels = static_cast<uint64_t>(run.dedy_cout / run.groups);
    const uint64_t outputChannels = static_cast<uint64_t>(run.dedx_cin / run.groups);
    const bool fewTaps = LegacyPhaseTaps(run) <= LEGACY_MAX_TAPS_PER_STRIDE;
    if (inputChannels <= LEGACY_SMALL_CHANNELS && outputChannels >= LEGACY_FANOUT_CHANNELS &&
        run.dedy_w >= CUBE_BLOCK && fewTaps) {
        return LegacyPreference::TILED_FILTER;
    }
    const bool multipleWaves = static_cast<uint64_t>(run.batch_n) > cores / static_cast<uint64_t>(run.groups) &&
                               inputChannels <= CUBE_BLOCK && outputChannels <= LEGACY_SMALL_CHANNELS;
    const bool sparseScan = run.stride_w >= LEGACY_HIGH_STRIDE && run.dedy_w >= CUBE_BLOCK && fewTaps &&
                            std::min(inputChannels, outputChannels) <= CUBE_BLOCK;
    const bool smallMatrix = run.stride_w > 1 && run.kernel_w <= run.stride_w &&
                             run.dedy_w <= LEGACY_SMALL_INPUT_ROWS && run.dedx_w <= LEGACY_SMALL_OUTPUT_ROWS &&
                             inputChannels <= LEGACY_SMALL_CHANNELS && outputChannels <= LEGACY_SMALL_CHANNELS &&
                             inputChannels % CUBE_BLOCK == 0U && outputChannels % CUBE_BLOCK == 0U;
    return multipleWaves || sparseScan || smallMatrix ? LegacyPreference::FULL_FILTER : LegacyPreference::NONE;
}

inline bool PreferSegmentedLegacy(const Conv3dBpInputV2RunInfo& run, const Plan& plan)
{
    const uint64_t kernelW = static_cast<uint64_t>(run.kernel_w);
    const uint64_t strideW = static_cast<uint64_t>(run.stride_w);
    const uint64_t channelTail = static_cast<uint64_t>(run.dedx_cin) % CUBE_BLOCK;
    const bool multipleTiles = run.batch_n >= LEGACY_AMORTIZED_TILES || run.dedx_cin > CUBE_BLOCK;
    const bool tapAmortized = LegacyPhaseTaps(run) >= LEGACY_AMORTIZED_TAPS && multipleTiles;
    const bool parallelSetup = plan.phaseGroups > 1U && strideW <= LEGACY_PARALLEL_STRIDE_LIMIT && !tapAmortized;
    const bool sparseOutput = run.dedy_w >= CUBE_BLOCK && strideW >= LEGACY_HIGH_STRIDE && kernelW < CUBE_BLOCK &&
                              run.dedx_cin >= CUBE_BLOCK;
    const bool underfilledChannels = run.dedx_cin <= LEGACY_HALF_CHANNELS && kernelW > 1U && run.dedy_w >= CUBE_BLOCK;
    const bool raggedPhase = plan.phaseGroups > 1U && kernelW > strideW && kernelW - strideW < strideW &&
                             channelTail != 0U && channelTail <= LEGACY_HALF_CHANNELS;
    const bool tinyOutput = run.dedx_w < CUBE_BLOCK && tapAmortized;
    return parallelSetup || sparseOutput || underfilledChannels || raggedPhase || tinyOutput;
}

inline LegacyPreference GetLegacyPreference(const Conv3dBpInputV2RunInfo& run, const Plan& plan, uint64_t cores)
{
    if (plan.mode == Mode::DIRECT_DENSE) {
        return plan.enlarge == 1U ? DirectLegacyPreference(run, cores) : LegacyPreference::NONE;
    }
    if (plan.segmentedDepthwise) {
        return PreferSegmentedLegacy(run, plan) ? LegacyPreference::FULL_FILTER : LegacyPreference::NONE;
    }
    if (plan.segmentedDense || plan.residency != ONE_PHASE) {
        return LegacyPreference::NONE;
    }
    const uint64_t iterations = (static_cast<uint64_t>(plan.singleCoreM) - 1U) / plan.baseM + 1U;
    const bool depthwiseSetup = IsDepthwise(run) && plan.baseM <= LEGACY_SMALL_M &&
                                iterations > LEGACY_MAX_SMALL_M_ITERATIONS;
    const bool denseSetup = !IsDepthwise(run) && plan.baseM <= CUBE_BLOCK && run.stride_w > LEGACY_DENSE_PHASE_LIMIT;
    return depthwiseSetup || denseSetup ? LegacyPreference::FULL_FILTER : LegacyPreference::NONE;
}

bool BuildOriginal(const Conv3dBpInputV2RunInfo& run, const Resources& resources, bool dense, Plan& plan);
bool BuildTransposeOnePhase(const Conv3dBpInputV2RunInfo& run, const Resources& resources, bool dense, Plan& plan);
uint64_t DirectDenseTasks(const Conv3dBpInputV2RunInfo& run, uint64_t mDim, uint64_t nDim, uint64_t enlarge = 1U);
bool BuildDirectDense(const Conv3dBpInputV2RunInfo& run, const Resources& resources, Plan& plan);
void RefineDirectDenseGroups(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan);
bool DirectDenseGroupsFit(const Conv3dBpInputV2RunInfo& run, const Resources& resources, const Plan& plan);
bool AdmitDirectDenseMultiWave(const Conv3dBpInputV2RunInfo& run);
bool BuildSegmentedDepthwise(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan);
bool BuildSegmentedDense(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan);
bool SegmentedPlanContract(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, const Plan& plan);
bool DenseSegmentedPlanContract(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources,
                                const Plan& plan);

} // namespace Polyphase
} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_COMMON_H
