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
 * \file qbmm_x2_pergroup_load_mode.h
 * \brief SDK-independent X2 loading-mode metadata and private tiling limits.
 */
#pragma once
#include <cstdint>

namespace Cmct {
namespace Gemm {
// Host-only limits for the X2 per-group strategy and checker.
class X2PerGroupConfig {
public:
    static constexpr uint64_t CUBE_BLOCK = 16UL;
    static constexpr uint64_t DATA_BLOCK = 32UL;
    static constexpr uint64_t GROUP_ALIGN = 64UL;
    static constexpr uint64_t MIN_GROUP_SIZE = GROUP_ALIGN;
    static constexpr uint64_t MAX_GROUP_SIZE = 0xFFFFUL;
    static constexpr uint64_t ACC_BYTES = sizeof(float);
    static constexpr uint64_t UB_BYTES_PER_ELEMENT = 2UL * sizeof(uint16_t) + 2UL * sizeof(float);
    static constexpr uint64_t W4_STREAM_SCALE_ROWS = 2UL;
    static constexpr uint64_t W8_STREAM_SCALE_ROWS = 4UL;
    static constexpr uint64_t MAX_BASE_M = 256UL; // Retained tile-search bound.
    static constexpr uint64_t MAX_BASE_N = 256UL; // Half of the 4 KiB uint64 scale capacity.
    static constexpr uint64_t A_FULL_LOAD_MAX_BYTES = 256UL * 1024UL; // Retained software policy.
    static constexpr uint64_t BUFFER_COUNT = 2UL;
};

// X2 alone serializes this mode in adaptiveSlidingWin.reserved; it does not qualify shapes.
enum class X2PerGroupLoadMode : uint8_t {
    STREAMING = 0,
    FULL_K = 1,
    A_FULL_LOAD = 2,
    B_FULL_LOAD = 3,
    BROADCAST_REUSE = 4,
};
} // namespace Gemm
} // namespace Cmct
