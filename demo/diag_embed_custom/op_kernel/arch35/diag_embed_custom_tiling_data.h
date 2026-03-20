/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file diag_embed_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __DIAG_EMBED_CUSTOM_TILLING_DATA_H__
#define __DIAG_EMBED_CUSTOM_TILLING_DATA_H__

#include <cstdint>

struct DiagEmbedCustomTilingData {
    uint32_t n;              // Input vector length
    int32_t offset;          // Diagonal offset
    uint32_t outputSize;     // Output matrix size (n + abs(offset))
    uint32_t elementsPerCore; // Elements processed per core
    uint32_t tileSize;       // Tile size for processing
    uint32_t innerLoops;     // Number of loops per core
};

#endif // __DIAG_EMBED_CUSTOM_TILLING_DATA_H__
