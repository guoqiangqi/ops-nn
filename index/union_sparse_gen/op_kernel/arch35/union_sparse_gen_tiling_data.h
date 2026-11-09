/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UNION_SPARSE_GEN_ARCH35_TILING_DATA_H
#define UNION_SPARSE_GEN_ARCH35_TILING_DATA_H
#include "../union_sparse_gen_tiling_data.h"
#include <cstddef>

enum class UnionSparseGenA5Algorithm : int64_t { WarpMerge, PackedMembership, RadixMembership };
struct UnionSparseGenA5TilingData {
    UnionSparseGenTilingData semantic;
    int64_t algorithm = 0;
    int64_t radixCapacity = 0;
    int64_t radixTmpBytes = 0;
    int64_t radixScratchBytes = 0;
    int64_t tableBlockCapacity = 0;
    int64_t compactCapacity = 0;
    int64_t tableScratchBytes = 0;
};
struct UnionSparseGenA5GroupState {
    int64_t qStart, qLen, kvLen, local, rows, logical, head, outputBase;
    int64_t inputCount, recordCount, rank;
    int32_t prefix[32];
    int32_t counts[32];
    int64_t starts[33];
};
constexpr int64_t kUnionSparseGenA5StateBytes = (sizeof(UnionSparseGenA5GroupState) + 31) / 32 * 32;
constexpr int32_t kUnionSparseGenA5InputCountWord = offsetof(UnionSparseGenA5GroupState, inputCount) / 8;
constexpr int32_t kUnionSparseGenA5RecordCountWord = offsetof(UnionSparseGenA5GroupState, recordCount) / 8;
#endif
