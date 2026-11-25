/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_AMAX_CONFIG_H_
#define SCATTER_ELEMENTS_V2_AMAX_CONFIG_H_

#include <cstdint>

namespace ScatterElements {
constexpr uint32_t FIRST_AXIS_MAX_THREADS = 256;
constexpr uint32_t MAX_TILE_ROWS = 512;
constexpr uint32_t MAX_TILE_COLS = 8;
constexpr uint32_t NARROW_TILE_ROWS = 64;
} // namespace ScatterElements
#endif
