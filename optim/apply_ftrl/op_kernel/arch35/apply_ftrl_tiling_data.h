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
 * \file apply_ftrl_tiling_data.h
 * \brief ApplyFtrl TilingData structure (arch35 / Ascend950).
 *
 * Plain C++ struct (atvoss EleBaseTilingDataV2 removed as part of the
 * RegBase hand-written rewrite). The dtype dimension is encoded by the
 * (D_T_VAR) TilingKey via ASCENDC_TPL_SEL_PARAM, so no dtype field is stored
 * here.
 *
 * Tiling strategy (host apply_ftrl_tiling.cpp):
 *   1. Multi-core split: blockFactor = CeilAlign(CeilDiv(total, coreNum),
 *      blockAlignElem) so neighbouring cores never trample each other's GM. The
 *      block alignment is derived from the vector-register width (GetVecRegLen),
 *      not a literal.
 *   2. UB split: ubFactor = per-UB-iteration element count, aligned to the
 *      register-derived granularity ubAlignElem = GetVecRegLen()/sizeof(fp32).
 */

#ifndef APPLY_FTRL_TILING_DATA_H
#define APPLY_FTRL_TILING_DATA_H

#include <cstdint>

struct ApplyFtrlTilingData {
    // Total number of elements in var/accum/linear/grad (all share one shape).
    int64_t totalElements = 0;
    // Number of elements handled by one core (aligned up to the register-derived
    // blockAlignElem; see host apply_ftrl_tiling.cpp).
    int64_t blockFactor = 0;
    // Number of elements processed per UB iteration.
    int64_t ubFactor = 0;
    // Bytes reserved for the fused Power sharedTmpBuffer. Computed on the host
    // from the documented Power tiling API (GetPowerTmpBufferFactorSize):
    //   powTmpBytes = maxLiveNodeCount * (Power span = 2*ubFactor) * sizeof(float)
    //                 + extraBuffer
    // The kernel InitBuffers exactly this many bytes and passes the buffer to the
    // sharedTmpBuffer Power overload, so the Power temporary space is explicitly
    // reserved (never implicitly popped from leftover UB) and sized for a single,
    // non-chunked (peak-performance) Power pass.
    int64_t powTmpBytes = 0;
};

#endif // APPLY_FTRL_TILING_DATA_H
