/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// in_training_update_v2_package/op_host/arch35/in_training_update_v2_tiling_arch35.h
// =============================================================================
//
// ROLE: Tiling compile-time info header for arch35 (Ascend 950 series).
//   This header defines the INTrainingUpdateV2CompileInfo struct that is used during
//   tiling preparation. The struct carries platform information (core count,
//   UB size) from the TilingPrepareForINTrainingUpdateV2 function to the tiling
//   runtime. This info is read-only during tiling and is set during the
//   graph compilation phase.
//
//   The arch35 directory indicates this is for the daVinci arch 3.5 which
//   corresponds to the Ascend 950 series NPU.
//
// CONTENTS:
//   - INTrainingUpdateV2CompileInfo struct — compile-time platform info carrier
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : INTrainingUpdateV2   — struct name prefix
//   snake_case   : in_training_update_v2  — filename
//   UPPER_SNAKE  : IN_TRAINING_UPDATE_V2  — header guard (used here)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   INTrainingUpdateV2CompileInfo → FooBarCompileInfo     (struct name)
//   IN_TRAINING_UPDATE_V2 → FOO_BAR                         (header guard)
//   in_training_update_v2 → foo_bar                         (filename)
//   arch35 → appropriate arch directory for target hardware
//   optiling namespace: keep (standard CANN tiling namespace)
//
// =============================================================================

#ifndef OPS_MATH_SCALE_OP_HOST_ARCH35_IN_TRAINING_UPDATE_V2_TILING_ARCH35_H
#define OPS_MATH_SCALE_OP_HOST_ARCH35_IN_TRAINING_UPDATE_V2_TILING_ARCH35_H

// Include the tiling data struct definition — this is shared between
// host-side tiling and device-side kernel (same struct, different compilation).
#include "../../op_kernel/arch35/in_training_update_v2_tiling_struct.h"

namespace optiling {

// ---------------------------------------------------------------------------
// INTrainingUpdateV2CompileInfo — platform information for tiling compile phase
//
// This struct is populated by TilingPrepareForINTrainingUpdateV2() with platform
// hardware information (number of AIV cores, UB memory size). It is then
// passed to the tiling function so it can make decisions about data
// partitioning and parallelism.
//
// Fields:
//   coreNum — number of available AIV (AI Vector) cores on the NPU
//   ubSize  — size of Unified Buffer (UB) in bytes per core
//             UB is the fast on-chip memory used for kernel computation
//
// To create FooBar: rename to FooBarCompileInfo.
//   Most operators need the same fields (coreNum, ubSize).
//   Add fields here if your operator needs additional compile-time info.
// ---------------------------------------------------------------------------
struct INTrainingUpdateV2CompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

} // namespace optiling

#endif
