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

namespace QbmmGeluQuantFusion {

enum TilingKey {
    TILING_KEY_SWAT_2_BUFFER = 1001,
    TILING_KEY_SWAT_4_BUFFER = 1002,
    TILING_KEY_A_FULL_LOAD = 1003,
    TILING_KEY_B_FULL_LOAD = 1004,
};

enum ApiLevel {
    API_LEVEL_TENSOR = 1,
    API_LEVEL_BASIC = 2,
};

enum MatmulMode {
    MATMUL_MODE_NO_FULL_LOAD = 0,
    MATMUL_MODE_A_FULL_LOAD = 1,
    MATMUL_MODE_B_FULL_LOAD = 2,
};

enum GeluMode {
    GELU_MODE_STANDARD = 0,
    GELU_MODE_FAST = 1,
};

enum QuantMode {
    QUANT_MODE_E4M3FN = 0,
    QUANT_MODE_E5M2 = 1,
};

}