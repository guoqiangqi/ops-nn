/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_PUT_V2_GLOBAL_SORT_COMMON_H
#define INDEX_PUT_V2_GLOBAL_SORT_COMMON_H
#include <cstdint>

namespace IndexPutV2 {
constexpr uint32_t GLOBAL_SORT_MAX_DIMS = 8;
constexpr uint32_t INT32_BYTES = sizeof(int32_t);
constexpr uint32_t INT64_BYTES = sizeof(int64_t);
constexpr uint32_t FP32_BYTES = sizeof(float);
constexpr uint32_t UB_ALIGNMENT_BYTES = 32;
constexpr uint32_t WORKSPACE_ALIGNMENT_BYTES = 128;
constexpr uint32_t EDGE_META_SLOT_BYTES = 128;
constexpr uint32_t EDGE_META_SLOT_ELEMENTS = EDGE_META_SLOT_BYTES / sizeof(int64_t);
constexpr uint32_t GLOBAL_SORT_THREADS = 1024;
constexpr uint32_t GLOBAL_SORT_PHASE3_THREADS = 1024;
constexpr uint32_t GLOBAL_SORT_PHASE3_SIMD = 0;
constexpr uint32_t GLOBAL_SORT_PHASE3_SIMT = 1;
constexpr uint32_t LAYOUT_ARRAY_COUNT = 3;
constexpr uint32_t LAYOUT_ARRAY_BYTES = GLOBAL_SORT_MAX_DIMS * sizeof(int64_t);
constexpr uint32_t LAYOUT_SELF_STRIDE_OFFSET = GLOBAL_SORT_MAX_DIMS;
constexpr uint32_t LAYOUT_VALUE_STRIDE_OFFSET = 2 * GLOBAL_SORT_MAX_DIMS;
constexpr uint32_t GLOBAL_SORT_SIMT_UB_BYTES = LAYOUT_ARRAY_COUNT * LAYOUT_ARRAY_BYTES;
constexpr uint32_t GLOBAL_SORT_TILING_DATA_BYTES = 504;
constexpr uint32_t FP32_VECTOR_LANES = 64;
constexpr uint64_t PERM_INT32_COUNT_LIMIT = UINT64_C(1) << 30;
constexpr uint64_t SIMD_SLICE_THRESHOLD_BYTES = 256;
constexpr int64_t INVALID_KEY = -1;
constexpr int64_t KEY_CACHE_UNSET = -1;
} // namespace IndexPutV2
#endif
