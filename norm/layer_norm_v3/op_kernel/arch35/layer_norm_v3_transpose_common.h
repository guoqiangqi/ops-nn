/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef LAYER_NORM_V3_TRANSPOSE_COMMON_H
#define LAYER_NORM_V3_TRANSPOSE_COMMON_H

#include <cstdint>

namespace LayerNormV3 {
enum class TransposeParamMode : uint32_t { SAME = 0, BRC_P, FULL_PARAMS, TILE_PARAMS };
} // namespace LayerNormV3

#endif // LAYER_NORM_V3_TRANSPOSE_COMMON_H
