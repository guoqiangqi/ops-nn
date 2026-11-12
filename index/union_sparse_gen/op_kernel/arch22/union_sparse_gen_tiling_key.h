/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UNION_SPARSE_GEN_ARCH22_TILING_KEY_H
#define UNION_SPARSE_GEN_ARCH22_TILING_KEY_H

// Major algorithm families and the existing ordered vector resource layouts.
// CANN extracts preprocessed numeric literals; share these names with host.
#define UNION_SPARSE_GEN_KEY_ORDERED_MERGE 0
#define UNION_SPARSE_GEN_KEY_ORDERED_VECTOR256 8
#define UNION_SPARSE_GEN_KEY_ORDERED_VECTOR512 108
#define UNION_SPARSE_GEN_KEY_MEMBERSHIP_TABLE 1
#define UNION_SPARSE_GEN_KEY_MEMBERSHIP_ADAPTIVE 2

#endif
