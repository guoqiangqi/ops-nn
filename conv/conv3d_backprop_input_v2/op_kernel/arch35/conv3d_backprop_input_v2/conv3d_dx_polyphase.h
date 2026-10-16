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
 * \file conv3d_dx_polyphase.h
 * Conv3DTransposeV2 one-dimensional polyphase kernel.
 */
#ifndef CONV3D_DX_POLYPHASE_H
#define CONV3D_DX_POLYPHASE_H

#include <cstdint>
#include "kernel_operator.h"
#include "op_common/op_kernel/math_util.h"
#include "op_common/op_kernel/platform_util.h"
#include "../convolution_3d_backprop/impl/conv_bp_input_sub_func_load_gm_to_l1.h"
#include "../convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c_fixpipe.h"
#include "../convolution_3d_backprop/impl/conv_bp_input_sub_func_vector_intrinsics.h"

namespace AscendC {

constexpr uint8_t POLYPHASE_SYNC_MODE = 4U;
constexpr uint8_t POLYPHASE_FLAG_ID_MAX = 16U;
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
constexpr uint8_t POLYPHASE_KNOWN_FLAGS = 255U;
constexpr uint32_t POLYPHASE_C0 = 16U;
constexpr uint32_t POLYPHASE_VECTOR_BF16 = Ops::Base::GetVRegSize() / sizeof(bfloat16_t);
constexpr uint32_t POLYPHASE_DATA_BLOCK_BYTES = Ops::Base::GetUbBlockSize();
constexpr NdDmaConfig POLYPHASE_NDDMA_CONFIG = {false};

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

class Conv3dDxOneDimWTilePolyphase {
public:
    using T = bfloat16_t;
    using L0cT = float;

    __aicore__ inline Conv3dDxOneDimWTilePolyphase() = default;

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y,
                                const Conv3DBackpropInputArch35TilingData& tilingData, GM_ADDR bias = nullptr,
                                GM_ADDR workspace = nullptr)
    {
        tiling_ = &tilingData;
        const uint8_t version = tilingData.reserved[0];
        const uint8_t mode = tilingData.reserved[1];
        const uint8_t residency = tilingData.reserved[2];
        const uint8_t flags = tilingData.reserved[3];
        const bool hasBias = (flags & POLYPHASE_BIAS_FLAG) != 0U;
        const bool dense = (flags & POLYPHASE_DENSE_FLAG) != 0U;
        const bool coarse = (flags & POLYPHASE_COARSE_FLAG) != 0U;
        const bool persistL0 = (flags & POLYPHASE_PERSIST_L0_FLAG) != 0U;
        const bool dualAiv = (flags & POLYPHASE_DUAL_AIV_FLAG) != 0U;
        const bool segmentedDepthwise = (flags & POLYPHASE_SEGMENTED_DEPTHWISE_FLAG) != 0U;
        const bool parallelDepthwise = (flags & POLYPHASE_SEGMENTED_PARALLEL_FLAG) != 0U;
        const bool segmentedDense = (flags & POLYPHASE_SEGMENTED_DENSE_FLAG) != 0U;
        const bool common = version == POLYPHASE_VERSION && (flags & ~POLYPHASE_KNOWN_FLAGS) == 0U &&
                            hasBias == (bias != nullptr) &&
                            tilingData.isBiasFullLoad == static_cast<uint32_t>(hasBias) &&
                            tilingData.enableFullLoad == residency;
        const bool phased = mode == POLYPHASE_MODE_PHASED && !dualAiv && !segmentedDepthwise && !parallelDepthwise &&
                            !segmentedDense &&
                            (residency == POLYPHASE_ALL_PHASE_B1 || residency == POLYPHASE_ONE_PHASE_B1) &&
                            (!coarse || dense) &&
                            (!persistL0 || (!dense && !coarse && !hasBias && residency == POLYPHASE_ALL_PHASE_B1));
        const bool directDense = mode == POLYPHASE_MODE_DIRECT_DENSE && dense && !coarse && !persistL0 &&
                                 !segmentedDepthwise && !parallelDepthwise && !segmentedDense && residency <= 3U;
        const bool segmented = segmentedDepthwise && mode == POLYPHASE_MODE_PHASED &&
                               flags == POLYPHASE_SEGMENTED_DEPTHWISE_FLAG && residency == POLYPHASE_ONE_PHASE_B1 &&
                               SegmentedInitValid();
        const bool parallel = parallelDepthwise && mode == POLYPHASE_MODE_PHASED &&
                              flags == (POLYPHASE_SEGMENTED_DEPTHWISE_FLAG | POLYPHASE_SEGMENTED_PARALLEL_FLAG) &&
                              residency == POLYPHASE_ONE_PHASE_B1 && SegmentedParallelInitValid();
        const bool denseSegmented = segmentedDense && mode == POLYPHASE_MODE_PHASED &&
                                    flags ==
                                        (POLYPHASE_SEGMENTED_DENSE_FLAG | POLYPHASE_BIAS_FLAG | POLYPHASE_DENSE_FLAG) &&
                                    residency == POLYPHASE_ONE_PHASE_B1 && DenseSegmentedInitValid();
        initValid_ = common && (phased || directDense || segmented || parallel || denseSegmented);
        if (!initValid_) {
            return;
        }
        filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(filter));
        dedyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dedy));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        if (bias != nullptr) {
            biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias));
        }
        (void)workspace;
    }

    __aicore__ inline void Process()
    {
        if (!initValid_) {
            return;
        }
        switch (tiling_->reserved[1]) {
            case POLYPHASE_MODE_PHASED:
                if ((tiling_->reserved[3] & POLYPHASE_SEGMENTED_DENSE_FLAG) != 0U) {
                    ProcessDenseSegmented();
                } else if ((tiling_->reserved[3] & POLYPHASE_SEGMENTED_DEPTHWISE_FLAG) != 0U) {
                    if ((tiling_->reserved[3] & POLYPHASE_SEGMENTED_PARALLEL_FLAG) != 0U) {
                        ProcessSegmentedParallel();
                    } else {
                        ProcessSegmentedDepthwise();
                    }
                } else if ((tiling_->reserved[3] & POLYPHASE_PERSIST_L0_FLAG) != 0U) {
                    ProcessPhased<true>();
                } else {
                    ProcessPhased<false>();
                }
                break;
            case POLYPHASE_MODE_DIRECT_DENSE:
                if ((tiling_->reserved[3] & POLYPHASE_DUAL_AIV_FLAG) != 0U) {
                    DirectDenseProcess<true>();
                } else {
                    DirectDenseProcess<false>();
                }
                break;
            default:
                break;
        }
    }

private:
#include "../convolution_3d_backprop/impl/conv_bp_input_sub_func_polyphase_pipeline.h"
#include "../convolution_3d_backprop/impl/conv_bp_input_sub_func_polyphase_direct_dense.h"
#include "../convolution_3d_backprop/impl/conv_bp_input_sub_func_polyphase_depthwise_segmented.h"
#include "../convolution_3d_backprop/impl/conv_bp_input_sub_func_polyphase_dense_segmented.h"

    const Conv3DBackpropInputArch35TilingData* tiling_ = nullptr;
    GlobalTensor<T> filterGm_;
    GlobalTensor<T> dedyGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> biasGm_;
    PolyphaseMemoryLayout memoryLayout_;
    bool initValid_ = false;
};

} // namespace AscendC

#endif // CONV3D_DX_POLYPHASE_H
