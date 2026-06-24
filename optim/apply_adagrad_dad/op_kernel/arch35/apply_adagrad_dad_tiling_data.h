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
 * \file apply_adagrad_dad_tiling_data.h
 * \brief TilingData structure for ApplyAdagradDAD operator (arch35)
 *
 * CACHE-SAFE DESIGN: Only shape-related fields are stored here.
 * Scalar values (lr, l1, l2, global_step) are read directly from
 * GM_ADDR (device memory) by the kernel at runtime, avoiding
 * tiling data cache issues.
 *
 * Fields:
 *   totalElements   - total number of elements in var tensor (flattened)
 *   chunkSize       - max elements per UB chunk (derived from UB budget)
 *   globalStepDtype - 0=int32, 1=int64 (kernel uses this to branch)
 */

#ifndef APPLY_ADAGRAD_DAD_TILING_DATA_H
#define APPLY_ADAGRAD_DAD_TILING_DATA_H

#include <cstdint>

// NOTE (totalElements uint32_t limit):
// totalElements is stored as uint32_t (max ~4.29 billion elements).
// For optimizer operators, this is sufficient: a single tensor with
// >4G elements would require >16 GB of memory for fp32 alone, which
// exceeds typical training model parameter sizes. The spec.yaml
// rank_range is [0, 8], and practical shapes in recommendation models
// (Wide & Deep, DeepFM) are far below this limit.
// If truncation is a concern, the host-side tiling function should
// add an overflow check (totalElements > UINT32_MAX → error).
struct __attribute__((aligned(4))) ApplyAdagradDADTilingData {
    uint32_t totalElements;
    uint32_t chunkSize;
    uint8_t globalStepDtype;  // 0=int32, 1=int64
    uint8_t reserved[3];      // padding to 12-byte struct
};

#endif // APPLY_ADAGRAD_DAD_TILING_DATA_H
