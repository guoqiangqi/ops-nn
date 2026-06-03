/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 */

#pragma once

#include "quant_matmul_tiling_data.h"

namespace QuantMatmulActivationQuant {

struct QuantMatmulActivationQuantTilingData : public QuantMatmulTilingData {
    uint64_t axis;                    // 量化轴
    uint64_t scaleAlg;                // 量化算法 (0:OCP, 1:cuBLAS, 2:自定义FP4)
    uint64_t activationType;          // 激活类型 (0:gelu_tanh, 1:gelu_erf)
    uint64_t roundMode;               // 舍入模式
    double dstTypeMax;                // 输出最大值 (6.0~12.0)
    uint64_t workspaceSize;           // workspace大小
    uint64_t hasBias;                 // 是否有bias
    uint64_t hasX1Scale;              // 是否有x1_scale
    uint64_t hasX2Scale;              // 是否有x2_scale
};

enum ActivationType {
    GELU_TANH = 0,
    GELU_ERF = 1,
};

enum ScaleAlg {
    OCP = 0,          // OCP实现
    CUBLAS = 1,       // cuBLAS实现
    CUSTOM_FP4 = 2,   // 自定义FLOAT4_E2M1量化
};

}