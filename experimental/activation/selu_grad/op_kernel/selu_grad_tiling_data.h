/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file selu_grad_tiling_data.h
 * \brief SeluGrad tiling data struct (shared between host tiling and device kernel).
 */

#ifndef _SELUGRAD_TILING_DATA_H_
#define _SELUGRAD_TILING_DATA_H_

#include <cstdint>

// schMode (tiling key) selects the compute dtype. Defined here so the kernel
// dispatch does not need the tiling-key template machinery (which is absent in
// the CPU-simulator UT build).
#ifndef SELUGRAD_TPL_SCH_MODE_0
#define SELUGRAD_TPL_SCH_MODE_0 0  // half (float16)
#endif
#ifndef SELUGRAD_TPL_SCH_MODE_1
#define SELUGRAD_TPL_SCH_MODE_1 1  // float (float32)
#endif
#ifndef SELUGRAD_TPL_SCH_MODE_2
#define SELUGRAD_TPL_SCH_MODE_2 2  // bfloat16
#endif
#ifndef SELUGRAD_TPL_SCH_MODE_3
#define SELUGRAD_TPL_SCH_MODE_3 3  // int32
#endif
#ifndef SELUGRAD_TPL_SCH_MODE_4
#define SELUGRAD_TPL_SCH_MODE_4 4  // int8
#endif
#ifndef SELUGRAD_TPL_SCH_MODE_5
#define SELUGRAD_TPL_SCH_MODE_5 5  // uint8
#endif

// Plain-struct tiling data. All *Length / tail* fields are element counts,
// already block aligned. element-wise op -> no reduction / workspace needed.
struct SeluGradTilingData {
    uint64_t coreNum = 1;                     // number of AI cores actually launched
    uint64_t bufferNum = 1;                   // 1 = single buffer, 2 = double buffer
    uint64_t tailElems = 0;                   // not-block-aligned remainder on the last core
    uint64_t epochs = 0;                      // full UB tiles processed by a normal core
    uint64_t epochsForLastCore = 0;           // full UB tiles processed by the last core
    uint64_t coreLength = 0;                  // aligned element count handled by a normal core
    uint64_t tileLength = 0;                  // element count processed per UB iteration
    uint64_t tailTileLength = 0;              // aligned tail element count for a normal core
    uint64_t tailTileLengthForLastCore = 0;   // aligned tail element count for the last core
};

#endif
