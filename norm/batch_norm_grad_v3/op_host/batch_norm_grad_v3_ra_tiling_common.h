/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef BATCH_NORM_GRAD_V3_RA_TILING_COMMON_H
#define BATCH_NORM_GRAD_V3_RA_TILING_COMMON_H

#include <algorithm>
#include <cstdint>
#include "batch_norm_grad_v3_tiling.h"

// Shared calculations only: this header does not select or register a template.
namespace optiling {
namespace Bngv3RA {
constexpr int64_t BASIC_FACTOR = 64;
constexpr int64_t ULONG_BIT_LEN = 64;
constexpr int64_t FLOAT_BYTE_NUMBER = 4;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t TWO = 2;
constexpr int64_t THREE = 3;

inline int64_t RARecomputeBytesPerChannel(int64_t rDim, int64_t rFactor)
{
    int64_t blockCount = Ops::Base::CeilDiv(rDim, rFactor);
    int64_t cacheCount = blockCount <= 1 ? 1 : ULONG_BIT_LEN - __builtin_clzl(blockCount - 1);
    return FLOAT_BYTE_NUMBER * DOUBLE_BUFFER * (THREE * rFactor + THREE + TWO * cacheCount);
}

inline void CalcRARecomputeLoopFactors(int64_t blockFactor, int64_t rDim, uint64_t ubSize, int64_t& aFactor,
                                       int64_t& aFactorAligned, int64_t& rFactor)
{
    if (blockFactor <= BASIC_FACTOR || rDim < BASIC_FACTOR) {
        return;
    }
    constexpr int64_t MIN_R_FACTOR = 16;
    int64_t maxChannels = static_cast<int64_t>(ubSize) / RARecomputeBytesPerChannel(rDim, MIN_R_FACTOR);
    maxChannels = maxChannels / BASIC_FACTOR * BASIC_FACTOR;
    if (maxChannels < BASIC_FACTOR) {
        return;
    }
    // Keep a whole core's channels together when possible; otherwise split only
    // after filling the UB budget at the minimum binary-reduction row count.
    aFactor = std::min(blockFactor, maxChannels);
    aFactorAligned = Ops::Base::CeilAlign(aFactor, BASIC_FACTOR);
    while (rFactor > MIN_R_FACTOR &&
           aFactorAligned * RARecomputeBytesPerChannel(rDim, rFactor) > static_cast<int64_t>(ubSize)) {
        rFactor /= TWO;
    }
}

inline int64_t CalcRAFullLoadALoopFactor(int64_t blockFactor, int64_t rDim, int64_t binaryRows, int64_t dtypeSize,
                                         int64_t weightDtypeSize, uint64_t blockSize, uint64_t ubSize,
                                         int64_t& loopFactorAligned, int64_t vectorChannels = 0)
{
    int64_t loopFactor = 0;
    loopFactorAligned = 0;
    for (int64_t factor = 1; factor <= blockFactor; ++factor) {
        int64_t factorAligned = static_cast<int64_t>(
                                    Ops::Base::CeilDiv(static_cast<uint64_t>(factor * dtypeSize), blockSize) *
                                    blockSize) /
                                dtypeSize;
        int64_t totalBytes = rDim * factorAligned * dtypeSize * DOUBLE_BUFFER * THREE +
                             factorAligned * FLOAT_BYTE_NUMBER * DOUBLE_BUFFER * TWO +
                             factorAligned * weightDtypeSize * DOUBLE_BUFFER * THREE +
                             binaryRows * factorAligned * FLOAT_BYTE_NUMBER * TWO;
        if (static_cast<uint64_t>(totalBytes) > ubSize) {
            break;
        }
        loopFactor = factor;
        loopFactorAligned = factorAligned;
    }
    // Prefer full fp32 vectors when a narrower vector-aligned tile needs no
    // extra C loops. This is a performance choice after the exact UB check.
    if (vectorChannels > 0 && loopFactor < blockFactor) {
        int64_t vectorFactor = loopFactor / vectorChannels * vectorChannels;
        if (vectorFactor > 0 &&
            Ops::Base::CeilDiv(blockFactor, vectorFactor) == Ops::Base::CeilDiv(blockFactor, loopFactor)) {
            loopFactor = vectorFactor;
            loopFactorAligned = static_cast<int64_t>(
                                    Ops::Base::CeilDiv(static_cast<uint64_t>(loopFactor * dtypeSize), blockSize) *
                                    blockSize) /
                                dtypeSize;
        }
    }
    return loopFactor;
}

inline bool RecomputeWorkingSetExceedsL2(gert::TilingContext* context, int64_t rows, int64_t channels,
                                         int64_t inputBytes, uint64_t liveFeatureArrays = 3)
{
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr || rows <= 0 || channels <= 0 || inputBytes <= 0 || liveFeatureArrays == 0) {
        return false;
    }
    uint64_t l2Bytes = 0;
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2Bytes);
    return l2Bytes > 0 && static_cast<uint64_t>(rows) > l2Bytes /
                                                            (liveFeatureArrays * static_cast<uint64_t>(inputBytes)) /
                                                            static_cast<uint64_t>(channels);
}

} // namespace Bngv3RA
} // namespace optiling
#endif
