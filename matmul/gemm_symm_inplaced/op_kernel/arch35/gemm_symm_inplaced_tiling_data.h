/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gemm_symm_inplaced_tiling_data.h
 * \brief GemmSymmInplaced flat tiling data (standalone tiling, no batch-matmul struct).
 *
 * The symm contract forces one symmetric square block: baseM == baseN ==
 * mL1 == nL1 == block (A's fetch tiles and the output row panels / N chunks
 * share the size). The kernel wrapper derives the Blaze scheduler / block
 * params from this single size.
 */

#pragma once

#ifndef __CCE_AICORE__
#include <cstdint>
#endif

#pragma pack(push, 8)
struct alignas(8) GemmSymmInplacedTilingData {
    uint32_t m{0}; // A's symmetric axis; also the output row count and the reduction length
    uint32_t n{0}; // output column count
    uint32_t k{0}; // == m (reduction axis mirror, kept for the ProblemShape plumbing)
    uint32_t batch{0};
    uint32_t block{0}; // baseM == baseN == mL1 == nL1, 16-aligned
    uint32_t usedCoreNum{0};
    // Stored triangle of a: 1 = upper, 2 = lower (Blaze SYRK_FILL_MODE_UP /
    // SYRK_FILL_MODE_LOW).
    uint32_t fillMode{1};
    float alpha{1.0F};
    float beta{1.0F};
};
#pragma pack(pop)
