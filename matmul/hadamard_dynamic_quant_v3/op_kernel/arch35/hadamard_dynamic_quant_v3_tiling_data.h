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
 * \file hadamard_dynamic_quant_v3_tiling_data.h
 * \brief HadamardDynamicQuantV3算子arch35 tiling数据结构定义
 */

#pragma once

#include "kernel_tiling/kernel_tiling.h"

namespace HadamardDynamicQuantV3Opt {
constexpr uint64_t STRUCT_ALIGNAS = 8;
#pragma pack(push, 8)
struct alignas(STRUCT_ALIGNAS) HadamardDynamicQuantV3TilingData {
    // 矩阵维度参数
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t B = 0;
    uint32_t mL1 = 0;
    uint32_t nL1 = 0;
    uint32_t kL1 = 0;
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t nKRatio = 0; // N/K的比例（numBlocks）
    uint32_t tailML1 = 0; // 最后一个tile的blkM（余数或mL1）
    uint32_t nGroup = 1;  // 单个tile沿N方向合并的Hadamard块数（nL1 = nGroup*K；1表示不合并）

    uint8_t hasAlpha = 0;  // 共享kernel保留字段，固定为0
    uint8_t isSignHNz = 0; // sign_h是否为NZ（0:false, 1:true）
    uint16_t reserved = 0;
};
#pragma pack(pop)
} // namespace HadamardDynamicQuantV3Opt
