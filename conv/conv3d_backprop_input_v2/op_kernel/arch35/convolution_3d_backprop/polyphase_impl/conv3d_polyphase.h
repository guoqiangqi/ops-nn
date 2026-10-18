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
 * \file conv3d_polyphase.h
 * \brief Shared one-dimensional Polyphase implementation and operator entry points.
 */
#ifndef CONV3D_POLYPHASE_H
#define CONV3D_POLYPHASE_H

#include <cstdint>
#include "kernel_operator.h"
#include "op_common/op_kernel/math_util.h"
#include "op_common/op_kernel/platform_util.h"
#include "conv_bp_input_sub_func_polyphase_data_move.h"

namespace AscendC {

constexpr uint8_t POLYPHASE_SYNC_MODE = 4U;
// AIC flag 16 + bank addresses AIV1 flag bank in sync mode 4.
constexpr uint8_t POLYPHASE_AIV1_FLAG_BASE = 16U;
constexpr uint8_t POLYPHASE_VERSION = 2U;
constexpr uint8_t POLYPHASE_MODE_PHASED = 0U;
constexpr uint8_t POLYPHASE_MODE_DIRECT_DENSE = 2U;
constexpr uint8_t POLYPHASE_ALL_PHASE_B1 = 1U;
constexpr uint8_t POLYPHASE_ONE_PHASE_B1 = 2U;
constexpr uint8_t POLYPHASE_BIAS_FLAG = 1U;
constexpr uint8_t POLYPHASE_DENSE_FLAG = 2U;
constexpr uint8_t POLYPHASE_COARSE_FLAG = 4U;
constexpr uint8_t POLYPHASE_PERSIST_L0_FLAG = 8U;
constexpr uint8_t POLYPHASE_DUAL_AIV_FLAG = 16U;
constexpr uint8_t POLYPHASE_SEGMENTED_DEPTHWISE_FLAG = 32U;
constexpr uint8_t POLYPHASE_SEGMENTED_PARALLEL_FLAG = 64U;
constexpr uint8_t POLYPHASE_SEGMENTED_DENSE_FLAG = 128U;
constexpr uint32_t POLYPHASE_C0 = Convolution3DBackpropFunc::PolyphaseDataMove::C0;
constexpr uint32_t POLYPHASE_VECTOR_BF16 = Ops::Base::GetVRegSize() / sizeof(bfloat16_t);
constexpr uint32_t POLYPHASE_DATA_BLOCK_BYTES = Ops::Base::GetUbBlockSize();

// Protocol bytes and full-residency bits shared with the host serializer.
constexpr uint32_t POLYPHASE_VERSION_INDEX = 0U;
constexpr uint32_t POLYPHASE_MODE_INDEX = 1U;
constexpr uint32_t POLYPHASE_RESIDENCY_INDEX = 2U;
constexpr uint32_t POLYPHASE_FLAGS_INDEX = 3U;
constexpr uint8_t POLYPHASE_A_FULL = 1U;
constexpr uint8_t POLYPHASE_B_FULL = 2U;
constexpr uint8_t POLYPHASE_AB_FULL = POLYPHASE_A_FULL | POLYPHASE_B_FULL;
constexpr uint32_t POLYPHASE_DOUBLE_BUFFER = 2U;
constexpr uint32_t POLYPHASE_AIV_PER_AIC = 2U;
// The filter packer keeps separate raw ND and packed NZ buffers.
constexpr uint32_t POLYPHASE_FILTER_PACK_BUFFERS = 2U;
constexpr uint32_t POLYPHASE_BF16_BYTES = sizeof(bfloat16_t);
constexpr uint32_t POLYPHASE_FP32_BYTES = sizeof(float);
constexpr uint32_t POLYPHASE_C0_BITS = 4U;
constexpr uint32_t POLYPHASE_FRACTAL_ELEMENTS = POLYPHASE_C0 * POLYPHASE_C0;
constexpr uint32_t POLYPHASE_FRACTAL_BYTES = POLYPHASE_FRACTAL_ELEMENTS * POLYPHASE_BF16_BYTES;
constexpr uint32_t POLYPHASE_BF16_ROW_BYTES = POLYPHASE_C0 * POLYPHASE_BF16_BYTES;
constexpr uint32_t POLYPHASE_FP32_ROW_BYTES = POLYPHASE_C0 * POLYPHASE_FP32_BYTES;
constexpr uint32_t POLYPHASE_DW_ROW_BYTES = (POLYPHASE_C0 + 1U) * POLYPHASE_BF16_BYTES;
constexpr uint32_t POLYPHASE_PHASE_BYTES = POLYPHASE_FP32_BYTES + POLYPHASE_BF16_BYTES;
constexpr uint32_t POLYPHASE_VECTOR_BYTES = Ops::Base::GetVRegSize();
constexpr uint32_t POLYPHASE_VECTOR_FP32 = POLYPHASE_VECTOR_BYTES / POLYPHASE_FP32_BYTES;
constexpr uint32_t POLYPHASE_FP32_BLOCK = POLYPHASE_DATA_BLOCK_BYTES / POLYPHASE_FP32_BYTES;
constexpr uint32_t POLYPHASE_GATHER_COLUMNS = POLYPHASE_VECTOR_BF16 / POLYPHASE_C0;
constexpr uint32_t POLYPHASE_COARSE_CHANNELS = 32U;
constexpr uint32_t POLYPHASE_L0_AB_ALIGN = 512U;
constexpr uint32_t POLYPHASE_L0_C_ALIGN = 1024U;
constexpr uint32_t POLYPHASE_WORD_BITS = 32U;
constexpr uint32_t POLYPHASE_BUFFERED_BF16_BYTES = POLYPHASE_DOUBLE_BUFFER * POLYPHASE_BF16_BYTES;
constexpr uint32_t POLYPHASE_NDDMA_2D = 2U;
constexpr uint32_t POLYPHASE_NDDMA_3D = 3U;
constexpr uint32_t POLYPHASE_NDDMA_4D = 4U;
constexpr uint32_t POLYPHASE_NDDMA_UB_STRIDE_BITS = 20U;
constexpr uint32_t POLYPHASE_NDDMA_GM_STRIDE_BITS = 40U;
constexpr uint32_t POLYPHASE_GATHER_INDEX_LIMIT = static_cast<uint32_t>(UINT16_MAX) + 1U;
// These are the existing DAV-3510 wire-validation limits; host checks actual resources.
constexpr uint32_t POLYPHASE_MAX_CHANNELS = 768U;
constexpr uint32_t POLYPHASE_MAX_BASE_M = 256U;
constexpr uint32_t POLYPHASE_MAX_SEGMENT_TAPS = 64U;
constexpr uint32_t POLYPHASE_MAX_PHASE_STRIDE = 63U;
constexpr uint32_t POLYPHASE_MAX_DIRECT_STRIDE = 64U;
constexpr uint32_t POLYPHASE_MAX_DIRECT_M = 16384U;
constexpr uint32_t POLYPHASE_MAX_DIRECT_N = 1024U;
constexpr uint32_t POLYPHASE_MAX_DIRECT_WIDTH = 65520U;
constexpr uint32_t POLYPHASE_MAX_MMAD_K = 4095U;
constexpr uint32_t POLYPHASE_L1_BYTES = 524288U;
constexpr uint32_t POLYPHASE_L0_AB_BYTES = 65536U;
constexpr uint32_t POLYPHASE_L0_C_BYTES = 262144U;
constexpr uint32_t POLYPHASE_DIRECT_UB_BYTES = 253952U;
constexpr uint32_t POLYPHASE_SEGMENTED_UB_BYTES = 221184U;
constexpr uint32_t POLYPHASE_MIN_PARALLEL_PHASES = 8U;
constexpr uint32_t POLYPHASE_MIN_PHASE_GROUPS = 2U;
constexpr uint32_t POLYPHASE_DENSE_PHASE_GROUP = 8U;
constexpr uint32_t POLYPHASE_DENSE_TILE_M = 32U;
constexpr uint32_t POLYPHASE_INTERLEAVE_STRIDE = 2U;
constexpr uint32_t POLYPHASE_GATHER_STRIDE3 = 3U;
constexpr uint32_t POLYPHASE_GATHER_STRIDE4 = 4U;
constexpr uint32_t POLYPHASE_GATHER_STRIDE5 = 5U;
constexpr event_t POLYPHASE_FILTER_EVENT = static_cast<event_t>(2U);
constexpr event_t POLYPHASE_DIRECT_L1_EVENT = static_cast<event_t>(7U);
constexpr uint32_t POLYPHASE_GROUP_PACK_REQUEST = 3U;
constexpr uint32_t POLYPHASE_GROUP_PACK_READY = 4U;
constexpr uint32_t POLYPHASE_OUTPUT_STORE_DONE = 2U;

struct PolyphaseMemoryLayout {
    uint64_t a1Bytes = 0U;
    uint64_t phaseB1Bytes = 0U;
    uint64_t b1BankBytes = 0U;
    uint64_t phaseBf16OffsetBytes = 0U;
    uint64_t outputOffsetBytes = 0U;
    uint64_t biasOffsetBytes = 0U;
    uint64_t indexOffsetBytes = 0U;
    uint64_t outputBankPitchBytes = 0U;
};

__aicore__ inline uint64_t PolyphaseAlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

struct PolyphaseWorkGeometry {
    uint32_t batchIdx = 0;
    uint32_t nStart = 0;
    uint32_t curN = 0;
    uint64_t uStart = 0;
    uint32_t curJ = 0;
    uint32_t localA1W = 0;
    int64_t xStart = 0;
};

class Conv3dPolyphaseBase {
public:
    using T = bfloat16_t;
    using L0cT = float;
    using DataMove = Convolution3DBackpropFunc::PolyphaseDataMove;

    __aicore__ inline Conv3dPolyphaseBase() = default;

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y,
                                const Conv3DBackpropInputArch35TilingData& tilingData, GM_ADDR bias = nullptr)
    {
        tiling_ = &tilingData;
        initValid_ = IsTilingProtocolValid(bias != nullptr);
        if (!initValid_) {
            return;
        }
        filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(filter));
        dedyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dedy));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        if (bias != nullptr) {
            biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias));
        }
    }

protected:
    // Filter is AIV1: it also stores the second output slice in dual-AIV DIRECT_DENSE.
    enum class PolyphaseRole { CUBE, OUTPUT, FILTER };

    enum class PhasedStrategy {
        ALL_PHASE,          // All filter phases reside in B1.
        ONE_PHASE,          // One filter phase resides in B1.
        COARSE,             // Load the filter by channel chunks and reuse it across phases.
        SERIAL_DEPTHWISE,   // Split taps into segments; process all phases within one task.
        PARALLEL_DEPTHWISE, // Split taps into segments and distribute phase groups across cores.
        DENSE_SEGMENTED     // Dense computation with tap segments and phase groups.
    };

    struct PhasedCoreState {
        uint64_t filterSegmentOrdinal = 0U;
        uint64_t denseKTileOrdinal = 0U;
        uint32_t fullTapKTileOrdinal = 0U;
        uint32_t outputTileOrdinal = 0U;
        uint32_t filterPhaseOrdinal = 0U;
        uint32_t cachedBatch;
        bool filterInitialized = false;
        bool outputInitialized = false;
    };

    struct PhasedTaskDescriptor {
        PolyphaseWorkGeometry geometry;
        uint32_t phaseGroup;
        uint64_t round;
        uint64_t rounds;
    };

    struct PhaseSegment {
        uint64_t first;
        uint32_t length;
        uint32_t bank;
        int64_t xStart;
    };

#include "conv_bp_input_sub_func_polyphase_utils.h"
#include "conv_bp_input_sub_func_polyphase_transform.h"
#include "conv_bp_input_sub_func_polyphase_pipeline.h"
#include "conv_bp_input_sub_func_polyphase_direct_dense.h"
#include "conv_bp_input_sub_func_polyphase_depthwise_segmented.h"
#include "conv_bp_input_sub_func_polyphase_dense_segmented.h"

    const Conv3DBackpropInputArch35TilingData* tiling_ = nullptr;
    GlobalTensor<T> filterGm_;
    GlobalTensor<T> dedyGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> biasGm_;
    PolyphaseMemoryLayout memoryLayout_;
    bool initValid_ = false;
};

// The DX host emits only full-tap PHASED plans (dense or strict depthwise).
class Conv3dDxOneDimWTilePolyphase : public Conv3dPolyphaseBase {
public:
    __aicore__ inline Conv3dDxOneDimWTilePolyphase() = default;

    __aicore__ inline void Process()
    {
        if (!initValid_ || tiling_->reserved[POLYPHASE_MODE_INDEX] != POLYPHASE_MODE_PHASED ||
            (tiling_->reserved[POLYPHASE_FLAGS_INDEX] & ~POLYPHASE_DENSE_FLAG) != 0U) {
            return;
        }
        ProcessDxPhased();
    }
};

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
// Transpose has two task frameworks: DIRECT_DENSE and PHASED.
class Conv3dTransposeOneDimWTilePolyphase : public Conv3dPolyphaseBase {
public:
    __aicore__ inline Conv3dTransposeOneDimWTilePolyphase() = default;

    __aicore__ inline void Process()
    {
        if (!initValid_) {
            return;
        }
        if ASCEND_IS_AIC_SCALAR {
            ProcessRole<PolyphaseRole::CUBE>();
        }
        if ASCEND_IS_AIV_SCALAR {
            if (GetSubBlockIdx() == 0U) {
                ProcessRole<PolyphaseRole::OUTPUT>();
            } else {
                ProcessRole<PolyphaseRole::FILTER>();
            }
        }
    }

private:
#include "conv_bp_input_sub_func_polyphase_transpose_phased.h"
};
#endif

} // namespace AscendC

#endif // CONV3D_POLYPHASE_H
