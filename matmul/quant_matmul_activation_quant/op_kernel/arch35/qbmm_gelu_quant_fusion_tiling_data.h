/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "quant_matmul_tiling_data.h"

namespace QbmmGeluQuantFusion {

struct QbmmGeluQuantFusionTilingData : public QuantMatmulTilingData {
    uint64_t blockSize;              // MX量化块大小 (32/64/128)
    uint64_t geluMode;               // GELU模式 (0: standard, 1: fast)
    uint64_t quantMode;              // 量化模式 (0: E4M3FN, 1: E5M2)
    uint64_t workspaceSize;          // workspace大小
    uint64_t enableGeluFusion;       // 是否融合GELU
    uint64_t enableQuantFusion;      // 是否融合Quant
};

}