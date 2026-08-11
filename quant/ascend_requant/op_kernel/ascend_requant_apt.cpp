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
// ascend_requant_package/op_kernel/ascend_requant_apt.cpp
// =============================================================================
//
// ROLE: Ascend C kernel entry point for AscendRequant.
//   This file contains the __global__ kernel function that runs on the NPU.
//   It is the bridge between the CANN runtime and the kernel implementation:
//
//   1. Receives GM_ADDR pointers for inputs, outputs, workspace, and tiling data
//   2. REGISTER_NONE_TILING: registers with the AICore runtime
//   3. KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY): sets task type to AIV (AI Vector)
//   4. Reads the tiling data via GET_TILING_DATA_WITH_STRUCT(TilingDataN, td, tiling)
//   5. Instantiates AscendRequantKernel<DTYPE_X, RANK> based on RANK template parameter
//   6. Calls kernel.Init() to set up buffers, then kernel.Process() to compute
//
//   The template parameter RANK (4 or 8) is selected by the tiling key at runtime.
//   DTYPE_X is auto-configured by the Ascend C runtime based on input dtype.
//
// CONTENTS:
//   - using TilingData4 = AscendRequantTilingData<4>  (type alias for rank-4 tiling data)
//   - using TilingData8 = AscendRequantTilingData<8>  (type alias for rank-8 tiling data)
//   - template<int RANK> __global__ void ascend_requant(...)  (the kernel entry)
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : AscendRequant   — AscendRequantKernel, AscendRequantTilingData
//   snake_case   : ascend_requant  — filename, kernel function name
//   UPPER_SNAKE  : ASCEND_REQUANT  — (not directly used)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   AscendRequantKernel → FooBarKernel
//   AscendRequantTilingData → FooBarTilingData
//   ascend_requant → foo_bar            (kernel function name, filename)
//   ascend_requant_apt → foo_bar_apt    (filename, referenced in op_def.cpp's ExtendCfgInfo)
//   TilingData4/TilingData8: rename to match new operator
//
// KEY MACROS AND CONVENTIONS:
//   __global__ __aicore__  — Ascend C attribute for NPU kernel functions
//   GM_ADDR                — global memory address type (pointer to device DRAM)
//   REGISTER_NONE_TILING   — registers kernel with AICore runtime (no tiling key)
//   KERNEL_TASK_TYPE_DEFAULT — sets the task type for this kernel
//   GET_TILING_DATA_WITH_STRUCT(StructType, varName, tilingAddr) — deserializes
//     tiling data from the tiling buffer into the struct
//
// =============================================================================

#include "kernel_operator.h"                           // Ascend C kernel framework (AscendC:: namespace)
#include "arch35/ascend_requant_kernel.h"                // AscendRequantKernel<T, RANK> class
#include "arch35/ascend_requant_tiling_data.h"             // AscendRequantTilingData<RANK> struct (DESIGN §7)

// Type aliases for the two possible tiling data sizes.
// TilingData4 is used when tensor rank ≤ 4.
// TilingData8 is used when tensor rank is 5-8.
// These match the tiling key selection in ascend_requant_tiling_arch35.cpp.
using TilingData4 = AscendRequantTilingData<4>;
using TilingData8 = AscendRequantTilingData<8>;

// ===========================================================================
// template<int RANK, bool DO_RELU> __global__ __aicore__ void ascend_requant(...)
//
// Kernel entry point. Templated on RANK and DO_RELU so the ASCENDC_TPL system
// instantiates four binaries:
//   ascend_requant<4, false> (tilingKey=0,   rank-le-4, relu_flag=false)
//   ascend_requant<4, true>  (tilingKey=256, rank-le-4, relu_flag=true)
//   ascend_requant<8, false> (tilingKey=1,   rank-gt-4, relu_flag=false)
//   ascend_requant<8, true>  (tilingKey=257, rank-gt-4, relu_flag=true)
// `if constexpr (RANK == 4)` selects the matching TilingData struct / Kernel
// template at compile time. DO_RELU is passed through to AscendRequantKernel
// so the VF chain branches at compile time (no runtime `if(doRelu)`).
// (Matches the reference scale_custom_apt.cpp pattern; the TPL system can only
// instantiate templated __global__ kernel functions — a non-template kernel
// with #if TILING_KEY_VAR yields a single binary and the RANK=8 tiling data
// buffer is undersized, causing GetTilingData<8> to return nullptr → 561002.)
// ===========================================================================
template<int RANK, bool DO_RELU>
__global__ __aicore__ void ascend_requant(
    GM_ADDR x, GM_ADDR req_scale, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GM_ADDR ins[2]  = {x, req_scale};
    GM_ADDR outs[1] = {y};

    if constexpr (RANK == 4) {
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
        AscendRequantKernel<4, DO_RELU> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        AscendRequantKernel<8, DO_RELU> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }
}
