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
int LaunchMsdaGrad(void* stream, const MsdaDimensions& dims, bool packed, bool bf16, void* value, void* spatial,
                   void* starts, void* loc, void* weights, void* grad, void* gv, void* gl, void* gw, void* geometry);
int LaunchMsdaGeneral(void* stream, const MsdaDimensions& dims, bool backward, void* value, void* spatial, void* starts,
                      void* loc, void* weights, void* grad, void* out, void* gl, void* gw);
int LaunchMsdaSparseForward(void* stream, const MsdaDimensions& d, bool bf16, void* v, void* s, void* st, void* loc,
                            void* a, void* out, void* geo);
