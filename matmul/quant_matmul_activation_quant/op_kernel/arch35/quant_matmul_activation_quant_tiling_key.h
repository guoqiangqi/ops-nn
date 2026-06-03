/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 */

#pragma once

namespace QuantMatmulActivationQuant {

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

}