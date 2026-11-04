/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software under CANN Open Software License Agreement Version 2.0.
 */
#ifndef UNION_SPARSE_META_ARCH22_TILING_KEY_H
#define UNION_SPARSE_META_ARCH22_TILING_KEY_H

// Compiled resource layouts shared by host and kernel. Algorithm selection
// (single row, tree, bounded table, resident/streaming proposals) is per group.
// CANN extracts preprocessed numeric literals, so use macros instead of enums.
#define UNION_SPARSE_META_KEY_DIRECT_MERGE 0
#define UNION_SPARSE_META_KEY_ADAPTIVE_VECTOR256 8
#define UNION_SPARSE_META_KEY_ADAPTIVE_VECTOR512 108

#endif
