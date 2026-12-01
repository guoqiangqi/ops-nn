/**
 * Copyright (c) 2026 ops-nn contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <stdint.h>

// 主机只传张量维度。各层空间尺寸和偏移从设备张量读取。
struct MsdaDimensions {
    int64_t batch, keys, heads, channels, queries, levels, points;
};
inline bool CanCacheMsda(int64_t heads, int64_t channels, int64_t levels, int64_t points, int64_t keys, int64_t queries)
{
    if (heads == 1 && channels == 8 && levels == 1 && points == 1)
        return keys <= 2048 && queries >= 4096;
    return (channels == 16 || channels == 32 || channels == 48 || channels == 64) && heads <= 16 &&
           levels * points <= 64 && keys <= 2048 && keys * channels <= 65536 && queries >= 32;
}
int LaunchMsdaGrad(void* stream, const MsdaDimensions& dims, uint32_t vectorCores, bool packed, bool bf16, void* value,
                   void* spatial, void* starts, void* loc, void* weights, void* grad, void* gv, void* gl, void* gw,
                   void* geometry, bool wide = false, bool lowGeometry = false, bool fp32Feature = false,
                   bool fp32Grad = false, uint32_t orderedParts = 0, void* partial = nullptr, uint32_t outputTypes = 0);
int LaunchMsdaGeneral(void* stream, const MsdaDimensions& dims, uint32_t vectorCores, bool backward, void* value,
                      void* spatial, void* starts, void* loc, void* weights, void* grad, void* out, void* gl, void* gw,
                      bool deterministic = false, bool wideIndex = false, uint32_t partitions = 1,
                      void* partial = nullptr);
int LaunchMsdaSparseForward(void* stream, const MsdaDimensions& d, uint32_t vectorCores, bool bf16, void* v, void* s,
                            void* st, void* loc, void* a, void* out, void* geo, bool wide = false,
                            bool lowGeometry = false, bool fp32Feature = false);
