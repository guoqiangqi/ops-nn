/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_simd_tiling.cpp
 * \brief SIMD tiling template registration for Embedding operator.
 */
#include "embedding_simd_tiling.h"

namespace optiling {

// priority 10: SIMD非连续模板（PCIe芯片）
REGISTER_TILING_TEMPLATE("Embedding", EmbeddingSimdNoContiguousTiling, 10);

// priority 11: SIMD连续模板（PCIe芯片）
REGISTER_TILING_TEMPLATE("Embedding", EmbeddingSimdTilingBase, 11);

} // namespace optiling
