/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_compile_info.h
 * \brief
 */
#ifndef __OP_HOST_QUANT_BATCH_MATMUL_V4_COMPILE_INFO_H__
#define __OP_HOST_QUANT_BATCH_MATMUL_V4_COMPILE_INFO_H__
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

struct QuantBatchMatmulV4CompileInfo {
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0cSize;
    uint64_t l0aSize;
    uint64_t l0bSize;
    uint32_t workspaceNum;
    uint32_t aivNum;
    uint32_t aicNum;
    bool supportL0c2Out;
    bool supportL12BtBf16;
    bool supportMmadS8S4;
    platform_ascendc::SocVersion socVersion;
    double coreFreqGHz = 1.65;
    double vectorFreqGHz = 1.65;
    // Aggregate chip bandwidth, in bytes per Cube clock cycle, not per core.
    double hbmBytesPerCycle = 0.0;
    double l2BytesPerCycle = 0.0;
    // Bits 0..4: core count, Cube frequency, Vector frequency, HBM rate, L2 rate.
    uint32_t platformModelFallbackMask = 0x1fU;
};

namespace qbmmv4_platform {
inline double ReadPositivePlatformValue(fe::PlatFormInfos* platformInfo, const char* section, const char* key,
                                        double fallback, uint32_t fallbackBit, uint32_t& fallbackMask)
{
    std::string text;
    if (platformInfo != nullptr && platformInfo->GetPlatformRes(section, key, text) && !text.empty()) {
        char* end = nullptr;
        errno = 0;
        const double value = std::strtod(text.c_str(), &end);
        if (errno == 0 && end != text.c_str() && *end == '\0' && std::isfinite(value) && value > 0.0) {
            return value;
        }
    }
    fallbackMask |= fallbackBit;
    return fallback;
}

inline void InitPlatformModel(fe::PlatFormInfos* platformInfo, QuantBatchMatmulV4CompileInfo& info)
{
    info.platformModelFallbackMask = 0U;
    const double fallbackCores = info.aicNum > 0U ? info.aicNum : 32.0;
    double cores = ReadPositivePlatformValue(platformInfo, "SoCInfo", "ai_core_cnt", fallbackCores,
                                             1U, info.platformModelFallbackMask);
    if (cores > std::numeric_limits<uint32_t>::max() || std::floor(cores) != cores) {
        cores = fallbackCores;
        info.platformModelFallbackMask |= 1U;
    }
    info.coreFreqGHz = ReadPositivePlatformValue(platformInfo, "AICoreSpec", "cube_freq", 1650.0,
                                                 2U, info.platformModelFallbackMask) / 1000.0;
    info.vectorFreqGHz = ReadPositivePlatformValue(platformInfo, "VectorCoreSpec", "vec_freq",
                                                   info.coreFreqGHz * 1000.0, 4U,
                                                   info.platformModelFallbackMask) / 1000.0;
    const double hbmRate = ReadPositivePlatformValue(platformInfo, "AICoreMemoryRates", "ddr_rate", 31.0,
                                                    8U, info.platformModelFallbackMask);
    const double l2Rate = ReadPositivePlatformValue(platformInfo, "AICoreMemoryRates", "l2_rate", 100.0,
                                                   16U, info.platformModelFallbackMask);
    info.hbmBytesPerCycle = cores * hbmRate;
    info.l2BytesPerCycle = cores * l2Rate;
    if (!std::isfinite(info.hbmBytesPerCycle)) {
        info.hbmBytesPerCycle = cores * 31.0;
        info.platformModelFallbackMask |= 8U;
    }
    if (!std::isfinite(info.l2BytesPerCycle)) {
        info.l2BytesPerCycle = cores * 100.0;
        info.platformModelFallbackMask |= 16U;
    }
}
} // namespace qbmmv4_platform

} // namespace optiling
#endif // __OP_HOST_QUANT_BATCH_MATMUL_V4_COMPILE_INFO_H__
