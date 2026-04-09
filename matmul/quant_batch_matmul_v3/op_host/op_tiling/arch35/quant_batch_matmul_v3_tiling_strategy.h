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
 * \file quant_batch_matmul_v3_tiling_strategy.h
 * \brief
 */
#ifndef __OP_HOST_QUANT_BATCH_MATMUL_V3_STRATEGY_H__
#define __OP_HOST_QUANT_BATCH_MATMUL_V3_STRATEGY_H__

#include <cstdint>
#include <map>
#include <vector>

#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace strategy {
constexpr int32_t MX_BASIC_API_ASW = 1L;
constexpr int32_t ITER_BATCH = 2L;
constexpr int32_t PERBLOCK_BASIC_API_ASW = 3L;
constexpr int32_t CUBE_BASIC_API_ASW = 4L;
constexpr int32_t MIX_ASW = 5L;
constexpr int32_t CUBE_ASW = 6L;

static const std::map<NpuArch, std::vector<int32_t>> QuantBatchMatmulV3PrioritiesMap = {
    {NpuArch::DAV_3510,
     {strategy::MX_BASIC_API_ASW, strategy::PERBLOCK_BASIC_API_ASW, strategy::CUBE_BASIC_API_ASW, strategy::CUBE_ASW,
      strategy::MIX_ASW}},
    {NpuArch::DAV_RESV, {strategy::ITER_BATCH, strategy::CUBE_ASW}},
};

inline std::vector<int32_t> GetQuantBatchMatmulV3Priorities(NpuArch npuArch)
{
    std::vector<int32_t> priorities = {};
    if (QuantBatchMatmulV3PrioritiesMap.find(npuArch) != QuantBatchMatmulV3PrioritiesMap.end()) {
        priorities = QuantBatchMatmulV3PrioritiesMap.at(npuArch);
    }
    return priorities;
}
} // namespace strategy
} // namespace optiling

#endif // __OP_HOST_QUANT_BATCH_MATMUL_V3_STRATEGY_H__
