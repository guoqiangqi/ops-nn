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
 * \file x2_pergroup_l1_layout.h
 * \brief Pure L1 storage calculation for the Host-selected loading mode.
 */
#pragma once
#include "../utils/qbmm_x2_pergroup_load_mode.h"
#if defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
#include "../utils/common_utils.h"
#else
#include "../../op_host/math_util_nn.h"
#endif

namespace Cmct {
namespace Gemm {
namespace Block {

struct X2PerGroupL1LayoutParams {
    uint64_t m, k, baseM, baseN, kAL1, kBL1, groupCount;
    uint64_t aC0, bC0, elementsPerByte;
    bool transB;
    X2PerGroupLoadMode loadMode;
};

struct X2PerGroupL1Layout {
    uint64_t alignedM, alignedN;
    uint64_t aElements, bElements;
    uint64_t bOffset, scaleOffset, bufferStride;

#if defined(__CCE_AICORE__)
    __aicore__
#endif
    static inline X2PerGroupL1Layout Calculate(const X2PerGroupL1LayoutParams& p)
    {
        constexpr uint64_t cubeBlock = 16UL;
        constexpr uint64_t dataBlock = 32UL;
        const bool streaming = p.loadMode == X2PerGroupLoadMode::NO_FULL_LOAD;
        const bool bResident = p.loadMode == X2PerGroupLoadMode::B_FULL_LOAD;
        X2PerGroupL1Layout result;
        result.alignedM = Align(p.baseM, cubeBlock);
        result.alignedN = Align(p.baseN, cubeBlock);
        result.aElements = result.alignedM * Align((streaming || bResident) ? p.kAL1 : p.k,
                                                  bResident ? dataBlock : p.aC0);
        result.bElements = Align(p.baseN, p.transB ? cubeBlock : p.bC0) *
                           Align(streaming ? p.kBL1 : p.k, p.bC0);
        const uint64_t aSlotBytes = Align(result.aElements * sizeof(int8_t), dataBlock);
        result.bOffset = aSlotBytes * (bResident ? 2UL : 1UL);
        result.scaleOffset = Align(result.bOffset + CeilDiv(result.bElements, p.elementsPerByte), dataBlock);
        const uint64_t scaleRows = streaming ? 1UL : p.groupCount;
        result.bufferStride = Align(
            result.scaleOffset + scaleRows * result.alignedN * sizeof(uint64_t), dataBlock);
        if (bResident) {
            // Only A uses this ping/pong stride; B and scales have fixed offsets.
            result.bufferStride = aSlotBytes;
        }
        return result;
    }

private:
#if defined(__CCE_AICORE__)
    __aicore__
#endif
    static inline uint64_t CeilDiv(uint64_t value, uint64_t divisor)
    {
#if defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
        return Cmct::Gemm::CeilDiv(value, divisor);
#else
        return ops::CeilDiv(value, divisor);
#endif
    }

#if defined(__CCE_AICORE__)
    __aicore__
#endif
    static inline uint64_t Align(uint64_t value, uint64_t alignment)
    {
#if defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
        return Cmct::Gemm::Align(value, alignment);
#else
        return ops::CeilAlign(value, alignment);
#endif
    }
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
