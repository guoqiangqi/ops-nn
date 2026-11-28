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

#include <algorithm>
#include "op_common/op_host/util/math_util.h"
#include "../../../op_kernel/arch35/fused_gate_matmul_sigmoid_mul_kernel_tiling_key.h"

namespace optiling::fused_gate_matmul_sigmoid_mul::strategy {
constexpr int32_t BASE = 0;
constexpr uint32_t DECODE_MAX_M = 56;
constexpr uint32_t DECODE_ROWS_PER_CORE = 8;
constexpr uint32_t MAX_BASE_M = 64;

struct CoreTiling {
    uint32_t usedCoreNum;
    uint32_t baseM;
    uint32_t cvStages;
};

inline CoreTiling GetCoreTiling(uint32_t m, uint32_t coreNum)
{
    using Ops::Base::CeilDiv;
    const uint32_t decodeRows = m <= DECODE_MAX_M ? DECODE_ROWS_PER_CORE : 1U;
    const uint32_t usedCoreNum = std::min(coreNum, CeilDiv(m, decodeRows));
    const uint32_t maxRowsPerCore = CeilDiv(m, usedCoreNum);
    const uint32_t tileCount = CeilDiv(maxRowsPerCore, MAX_BASE_M);
    // Balance the tiles on the core with the most rows. All cores differ by at most one row.
    const uint32_t baseM = CeilDiv(maxRowsPerCore, tileCount);
    return {usedCoreNum, baseM, tileCount == 1 ? FGM_SINGLE_STAGE : FGM_DOUBLE_STAGE};
}
} // namespace optiling::fused_gate_matmul_sigmoid_mul::strategy
