/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef APPLY_FTRL_LAUNCH_H
#define APPLY_FTRL_LAUNCH_H

// ============================================================================
// Shared host-side launch contract for ApplyFtrl kernel-direct.
//   * ApplyFtrlDtype           — dtype selector for the 3 device entries.
//   * BuildApplyFtrlEleTiling  — single-core UB-split tiling POD builder (host).
//   * ApplyFtrlDirectLaunch    — thin C ABI over the <<<>>> dispatch. Defined in
//                                op_host/apply_ftrl_launch.asc (bisheng), so plain
//                                C++ consumers (pybind adapter) can drive the NPU
//                                kernel WITHOUT the bisheng launch syntax. It copies
//                                the host tiling struct to device, dispatches the
//                                dtype entry on `stream`, synchronizes, and frees the
//                                device tiling buffer before returning.
// ============================================================================

#include <cstdint>
#include <cstring>
#include "apply_ftrl_tiling_data.h"

enum ApplyFtrlDtype {
    APPLY_FTRL_FP32 = 0,
    APPLY_FTRL_FP16 = 1,
    APPLY_FTRL_BF16 = 2,
};

// Single-core (blockNum=1), one-or-more UB tiles. Mirrors the host tiling that the
// production ApplyFtrl RegBase kernel consumes; kept in one place for CLI + adapter.
inline void BuildApplyFtrlEleTiling(ApplyFtrlOpTiling::ApplyFtrlEleTiling& tiling, uint32_t n, uint32_t ubFormer)
{
    memset(&tiling, 0, sizeof(tiling));
    int64_t loop = (ubFormer == 0) ? 1 : (static_cast<int64_t>(n) + ubFormer - 1) / ubFormer;
    int64_t tail = static_cast<int64_t>(n) - (loop - 1) * static_cast<int64_t>(ubFormer);
    tiling.dim0 = n;
    tiling.coreNum = 1;
    tiling.ubFormer = static_cast<int32_t>(ubFormer);
    tiling.blockFormer = n;
    tiling.blockNum = 1;
    tiling.ubLoopOfFormerBlock = loop;
    tiling.ubLoopOfTailBlock = loop;
    tiling.ubTailOfFormerBlock = tail;
    tiling.ubTailOfTailBlock = tail;
    tiling.elemNum = n;
    tiling.scheMode = 0;
}

#ifdef __cplusplus
extern "C" {
#endif

// Dispatch the ApplyFtrl device kernel for the given dtype on `stream`.
//   dtypeCode : ApplyFtrlDtype (fp32/fp16/bf16)
//   d*        : DEVICE pointers (var/accum/linear/grad + 4 scalars + var_out)
//   hTiling   : HOST pointer to a filled ApplyFtrlEleTiling; copied to device internally
//   blockNum  : grid dim (1 for single-core full-load)
//   stream    : aclrtStream (nullptr = default stream)
// Returns 0 on success, non-zero acl error otherwise. Blocks until the launch
// completes (stream synchronized) so callers may read back the in-place results.
int ApplyFtrlDirectLaunch(int dtypeCode, void* dVar, void* dAccum, void* dLinear, void* dGrad, void* dLr, void* dL1,
                          void* dL2, void* dLrPow, void* dVarOut, const void* hTiling, uint64_t tilingBytes,
                          uint32_t blockNum, void* stream);

#ifdef __cplusplus
}
#endif

#endif // APPLY_FTRL_LAUNCH_H
