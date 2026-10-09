/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file quant_matmul_situ_quant_tiling_data.h
 * \brief
 */
#pragma once
#include "kernel_tiling/kernel_tiling.h"
#if defined(__CCE_AICORE__)
#include "../../quant_batch_matmul_v3/arch35/quant_batch_matmul_v3_tiling_data.h"
#else
#include "matmul/quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"
#endif
#ifndef __CCE_AICORE__
#include <cstdint>
#endif

// QuantMatmulSituQuant tiling_data
namespace QMSQ {
enum class BasicQuantMode : uint32_t {
    DEFAULT = 0x0U,
    PERTENSOR_MODE = 0x1U,
    PERCHANNEL_MODE = 0x1U << 1,
    PERTOKEN_MODE = 0x1U << 2,
    MX_PERGROUP_MODE = 0x1U << 3,
    PERBLOCK_MODE = 0x1U << 4,
    PERGROUP_MODE = 0x1U << 5,
};

enum class QuantAlg : uint8_t {
    OCP = 0,
    BLAS = 1,
    DYN_DTYPE_RANGE = 2,
};

// Situ 激活变体：与 kernel 侧 BlockEpilogueSituMxQuant 的数学核对齐。
// 当前只实现 SiTU 一种数学核，故枚举只有 SITU；新增变体时在此追加并同步 host 侧解析。
enum class SituType : uint8_t {
    SITU = 0,
};

enum class MX_QUANT_ROUND_MODE : uint8_t {
    RINT = 0,
    FLOOR = 1,
    ROUND = 2,
};

#pragma pack(push, 8)
struct alignas(8) QuantMatmulSituQuantTilingData {
    DequantBmm::QuantBatchMatmulV3BasicAPITilingData mmTilingData;
    // ---- Situ 激活参数 ----
    // 除 situType 外，以下与 Blaze::Epilogue::Block::BlockEpilogueSituMxQuant::Params 逐项对应。
    // situType 仅在 host 侧解析与校验：kernel 的数学核由编译期模板选定（当前仅 SiTU），
    // epilogue Params 无此字段，故 tiling 保留该槽位作为后续变体的占位。
    SituType situType = SituType::SITU;
    // true：x2 融合权重左半 [0, halfN) 为 gate；false：右半为 gate
    bool activateLeft = true;
    // situ 数学核：situ_a = beta * tanh(gate / beta) * sigmoid(gate)
    // linearBeta > 0 时 up 支路再过一次线性 tanh：up = linearBeta * tanh(up / linearBeta)；否则 up 保持恒等
    float beta = 1.0f;
    float invBeta = 1.0f;
    float linearBeta = 0.0f;
    float invLinearBeta = 0.0f;
    // ---- 量化参数 ----
    QuantAlg scaleAlg = QuantAlg::OCP;
    MX_QUANT_ROUND_MODE roundMode = MX_QUANT_ROUND_MODE::RINT;
    float dstTypeMax = 0.0f;
    // ---- N 双口径：调度/输出半宽 与 x2 融合权重全宽（fullWidthN = 2 * halfWidthN）----
    uint32_t halfWidthN = 0;
    uint32_t fullWidthN = 0;
};
#pragma pack(pop)
} // namespace QMSQ
