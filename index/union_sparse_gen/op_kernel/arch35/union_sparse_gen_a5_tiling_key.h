/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UNION_SPARSE_GEN_ARCH35_TILING_KEY_H
#define UNION_SPARSE_GEN_ARCH35_TILING_KEY_H

#define UNION_SPARSE_GEN_A5_KEY_ORDERED_WARP_MERGE_W8 0
#define UNION_SPARSE_GEN_A5_KEY_ORDERED_WARP_MERGE_W16 16
#define UNION_SPARSE_GEN_A5_KEY_ORDERED_WARP_MERGE_W32 32
#define UNION_SPARSE_GEN_A5_KEY_PACKED_MEMBERSHIP 1
#define UNION_SPARSE_GEN_A5_KEY_RADIX_MEMBERSHIP 2

enum class UnionSparseGenA5Algorithm { WarpMerge, PackedMembership, RadixMembership };
#endif
