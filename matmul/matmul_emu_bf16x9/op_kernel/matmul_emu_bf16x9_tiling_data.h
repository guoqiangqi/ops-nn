/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MATMUL_EMU_BF16X9_TILING_DATA_H
#define MATMUL_EMU_BF16X9_TILING_DATA_H

#ifndef __CCE_AICORE__
#include <cstdint>
#endif

#pragma pack(push, 8)
struct alignas(8) MatmulEmuBf16x9TilingData {
    uint32_t m{0};
    uint32_t n{0};
    uint32_t k{0};
    uint32_t baseM{0};
    uint32_t baseN{0};
    uint32_t baseK{0};
    uint32_t kSplit{0};   // K group count hint (0 -> 1 group)
    uint32_t singleKT{0}; // segments per gemm chunk (0 -> whole group)
    uint32_t waves{1};    // split/gemm wave count
    uint32_t numAic{0};
    uint32_t aivLanes{0};
    uint8_t transX{0};
    uint8_t transW{0};
    uint8_t hasBias{0};
};
#pragma pack(pop)

#endif // MATMUL_EMU_BF16X9_TILING_DATA_H
