/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software under CANN Open Software License Agreement Version 2.0.
 */
#ifndef UNION_SPARSE_META_ARCH22_TILING_KEY_H
#define UNION_SPARSE_META_ARCH22_TILING_KEY_H

// Shared host/kernel identifiers for compiled configurations, not algorithms.
// Keep numeric values stable. CANN extracts TILING_KEY_IS arguments after
// preprocessing, so these must be macros rather than C++ enum/constexpr values.
#define UNION_SPARSE_META_KEY_LEGACY_FALLBACK 0
#define UNION_SPARSE_META_KEY_ADAPTIVE_VECTOR256 8
#define UNION_SPARSE_META_KEY_ADAPTIVE_VECTOR512 108
#define UNION_SPARSE_META_KEY_COMPACT_DOMAIN 216

// Reserved experimental group-width instances; default host dispatch uses
// LEGACY_FALLBACK for W16/W32. These values intentionally match unionSize.
#define UNION_SPARSE_META_KEY_EXPERIMENTAL_W16 16
#define UNION_SPARSE_META_KEY_EXPERIMENTAL_W32 32

#endif
