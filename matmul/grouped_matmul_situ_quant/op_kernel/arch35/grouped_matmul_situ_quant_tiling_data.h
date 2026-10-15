/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant_tiling_data.h
 * \brief Tiling data layout shared by the host tiling function and the arch35 kernel of
 *        grouped_matmul_situ_quant.
 *
 * MX-only layout: stage-1 MXFP8 x MXFP4 GMM, workspace bookkeeping and
 * stage-2 SituMxQuant.  The stage-2 DTO is reused from the standalone A5
 * baseline so its M/N grid and UB batching contract stay identical.
 */
#pragma once

#include <cstdint>
#include "quant/situ_mx_quant/op_kernel/arch35/situ_mx_quant_tiling_data.h"

namespace GMSQ {

#pragma pack(push, 8)
// Public contract of ops-tensor's MX A8W4 weight-prologue component.
struct GmsqMxGmmTiling {
    uint32_t groupNum = 0;
    uint32_t coreNum = 0;
    uint64_t kSize = 0;
    uint64_t nSize = 0;
    uint8_t cubeNumBlocksN = 0;
    uint8_t reserved0[3] = {0};
    uint32_t mainBlockSize = 0;
    uint64_t mainBlockCount = 0;
    uint16_t firstTailBlockSize = 0;
    uint16_t secondTailBlockSize = 0;
    uint16_t firstTailBlockCount = 0;
    uint16_t secondTailBlockCount = 0;
    uint16_t baseM = 0;
    uint16_t reserved1 = 0;
    uint32_t groupListType = 0;
    uint32_t hasBias = 0;
};

// Offsets are relative to the user workspace returned by GetUserWorkspace().
struct GmsqWorkspaceParams {
    uint32_t coreNum = 0;  // AIC count (blockDim of the mixed kernel)
    uint32_t aivNum = 0;   // AIV count (stage-2 worker pool)
    uint64_t gmmOutOffsetBytes = 0;
    uint64_t userWorkspaceSizeBytes = 0;
};

struct GroupedMatmulSituQuantTilingData {
    GmsqMxGmmTiling mxGmm;
    GmsqWorkspaceParams workspace;
    SituMxQuantTilingData situMx;
};
#pragma pack(pop)

} // namespace GMSQ
