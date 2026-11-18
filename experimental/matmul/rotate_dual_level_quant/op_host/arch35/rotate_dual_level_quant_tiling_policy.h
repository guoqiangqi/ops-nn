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
#include <limits>
#include "../../op_kernel/arch35/rotate_dual_level_quant_tiling_data.h"

namespace RotateDualLevelQuantNS {
// SDK-independent arithmetic shared by the Host implementation and resource checks.
struct KernelResources {
    uint32_t aicNum;
    uint64_t l1Size;
    uint64_t l0ASize;
    uint64_t l0BSize;
    uint64_t l0CSize;
    uint64_t ubSize;
};

inline uint64_t CeilDivPositive(uint64_t value, uint64_t divisor) { return value / divisor + (value % divisor != 0); }

inline uint64_t FixpipeReceiveBytes(uint64_t rows, uint64_t pitch)
{
    const uint64_t bytes = rows * pitch * sizeof(uint16_t) + FIXPIPE_READ_GUARD_BYTES;
    return CeilDivPositive(bytes, UB_ALIGNMENT_BYTES) * UB_ALIGNMENT_BYTES;
}

inline uint64_t QuantWorkspaceBytes(uint64_t rows)
{
    const uint64_t bytes = MX_WORKSPACE_BYTES + rows * LEVEL0_BLOCK_SIZE * sizeof(uint16_t) + COLLECT_READ_GUARD_BYTES +
                           rows * LEVEL0_SCALE_ROW_BYTES;
    return CeilDivPositive(bytes, UB_ALIGNMENT_BYTES) * UB_ALIGNMENT_BYTES;
}

inline bool SelectKernelTiling(const KernelResources& resources, RotateDualLevelQuantTilingData& data)
{
    const uint64_t k = data.rotK;
    if (resources.aicNum == 0 || resources.ubSize > std::numeric_limits<uint32_t>::max() || data.M == 0 ||
        data.N == 0 || (k != 32 && k != 64 && k != 128 && k != 256) || data.N % k != 0) {
        return false;
    }
    const uint64_t inputPitch = CeilDivPositive(k, FIXPIPE_ROW_PITCH_GRAN) * FIXPIPE_ROW_PITCH_GRAN;
    // The common Fixpipe Block keeps two L0B stages, including for K=256.
    const uint64_t maxBaseK = resources.l0BSize / (ROTATION_BUFFER_COUNT * k * sizeof(uint16_t));
    const uint64_t baseK = std::min(k, maxBaseK / CUBE_ALIGNMENT * CUBE_ALIGNMENT);
    if (baseK == 0) {
        return false;
    }
    const uint64_t level0Columns = CeilDivPositive(data.N, LEVEL0_BLOCK_SIZE);
    const uint64_t targetRows = CeilDivPositive(
                                    CeilDivPositive(static_cast<uint64_t>(data.M) * level0Columns, resources.aicNum),
                                    CUBE_ALIGNMENT) *
                                CUBE_ALIGNMENT;
    uint64_t selectedRows = 0;
    for (uint64_t rows = CUBE_ALIGNMENT; rows <= MAX_ROWS_PER_AIV * AIV_NUM_RATIO; rows += CUBE_ALIGNMENT) {
        const uint64_t localRows = CeilDivPositive(rows, AIV_NUM_RATIO);
        const bool fits = ROTATION_BUFFER_COUNT * (rows * k + k * k) * sizeof(uint16_t) <= resources.l1Size &&
                          ROTATION_BUFFER_COUNT * rows * baseK * sizeof(uint16_t) <= resources.l0ASize &&
                          ROTATION_BUFFER_COUNT * rows * k * sizeof(float) <= resources.l0CSize &&
                          FixpipeReceiveBytes(localRows, inputPitch) + QuantWorkspaceBytes(localRows) <=
                              resources.ubSize;
        if (fits && rows <= targetRows) {
            selectedRows = rows;
        }
    }
    if (selectedRows == 0) {
        return false;
    }

    const uint64_t localRows = CeilDivPositive(selectedRows, AIV_NUM_RATIO);
    const uint64_t receiveBytes = FixpipeReceiveBytes(localRows, inputPitch);
    const uint64_t workspaceBytes = QuantWorkspaceBytes(localRows);
    const uint64_t privateEnd = receiveBytes + workspaceBytes;
    const uint64_t tasks = CeilDivPositive(data.M, selectedRows) * level0Columns;
    const uint32_t cores = data.groupMode ? resources.aicNum :
                                            static_cast<uint32_t>(std::min<uint64_t>(resources.aicNum, tasks));
    // Select the row tile from single-slot capacity first. Do not shrink it just to enable UBDB.
    // Even one 512-column task can produce several K-wide Fixpipe chunks.
    const bool hasMultipleFixpipeResults = data.groupMode || data.N > data.rotK || tasks > cores;
    const uint32_t ubDB = hasMultipleFixpipeResults && privateEnd <= resources.ubSize / 2 ? 2 : 1;
    data.aivNumRatio = AIV_NUM_RATIO;
    data.splitM = 1;
    data.mL1 = data.baseM = static_cast<uint32_t>(selectedRows);
    data.nL1 = data.baseN = data.kL1 = data.rotK;
    data.baseK = static_cast<uint32_t>(baseK);
    data.maxRowsPerAiv = static_cast<uint32_t>(localRows);
    data.ubDB = ubDB;
    data.ubPitchGran = FIXPIPE_ROW_PITCH_GRAN;
    data.fixpipeReceiveBytes = static_cast<uint32_t>(receiveBytes);
    data.quantWorkspaceBytes = static_cast<uint32_t>(workspaceBytes);
    data.mxWorkspaceBytes = MX_WORKSPACE_BYTES;
    data.collectUbOffset = data.mxWorkspaceBytes;
    data.collectUbBytes = static_cast<uint32_t>(localRows * LEVEL0_BLOCK_SIZE * sizeof(uint16_t) +
                                                COLLECT_READ_GUARD_BYTES);
    data.level0ScaleUbOffset = data.collectUbOffset + data.collectUbBytes;
    data.level0ScaleUbBytes = static_cast<uint32_t>(localRows * LEVEL0_SCALE_ROW_BYTES);
    data.totalUbBytes = static_cast<uint32_t>(ubDB == 2 ? std::max(privateEnd, resources.ubSize / 2 + receiveBytes) :
                                                          privateEnd);
    data.usedCoreNum = cores;
    data.taskCount = data.groupMode ? 0 : tasks;
    data.userWorkspaceSize = 0;
    return true;
}
} // namespace RotateDualLevelQuantNS
