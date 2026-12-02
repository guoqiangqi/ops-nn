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
 * \file lru_cache_v2_tiling_arch35.h
 * \brief
 */

#ifndef LRU_CACHE_V2_TILING_ARCH35_H_
#define LRU_CACHE_V2_TILING_ARCH35_H_
#pragma once

#include "op_host/tiling_base.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(LRUCacheV2TilingData)
TILING_DATA_FIELD_DEF(int64_t, setNumber);
TILING_DATA_FIELD_DEF(int64_t, wayNumber);
TILING_DATA_FIELD_DEF(int64_t, embeddingDim);
TILING_DATA_FIELD_DEF(int64_t, embeddingBytes);
TILING_DATA_FIELD_DEF(int64_t, indexListLen);
TILING_DATA_FIELD_DEF(int64_t, preRouteShift);
TILING_DATA_FIELD_DEF(int64_t, indexInt64);
TILING_DATA_FIELD_DEF(int64_t, dataRows);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LRUCacheV2, LRUCacheV2TilingData)

// Compile info consumed by the graph engine's TilingParse hook. The
// high_performance binary path always runs TilingParse to decode the
// kernel's compile info; without the registration the engine falls back to
// the python tiling interface and the op fails to build.
struct LRUCacheV2CompileInfo {
    uint32_t coreNumAiv;
};
} // namespace optiling

#endif // LRU_CACHE_V2_TILING_ARCH35_H_
