/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 */
#pragma once
#include <cstdint>
namespace DualLevelQuantBatchMatmul::BlazeConfig {
constexpr int64_t BASE_M = 256;
constexpr int64_t BASE_N = 256;
constexpr uint64_t LEVEL0_K = 512;
constexpr uint64_t SCALE_WINDOW_K = 4096;
constexpr int64_t MICRO_M = 128;
constexpr int64_t MICRO_N = 128;
constexpr uint32_t PARTIAL_BUFFERS = 2;
// PR594 epilogue allocates these regions independently in each AIV's UB.
constexpr uint64_t PARTIAL_BYTES = MICRO_M / 2 * MICRO_N * sizeof(float);
constexpr uint64_t M_TILES = BASE_M / MICRO_M;
constexpr uint64_t N_TILES = BASE_N / MICRO_N;
constexpr uint64_t UB_BYTES = PARTIAL_BUFFERS * PARTIAL_BYTES + M_TILES * N_TILES * PARTIAL_BYTES +
    M_TILES * (MICRO_M / 2) * 32 * sizeof(float) + 2 * BASE_N * sizeof(float);
// Two halves of L1 each contain A, B and both Level-1 scale windows; Cube bias is disabled.
constexpr uint64_t L1_HALF_BYTES = BASE_M * LEVEL0_K / 2 + BASE_N * LEVEL0_K / 2 +
    (BASE_M + BASE_N) * (SCALE_WINDOW_K / 64 * 2);
constexpr uint64_t L0A_BYTES = 2 * MICRO_M * LEVEL0_K / 2;
constexpr uint64_t L0B_BYTES = 2 * MICRO_N * LEVEL0_K / 2;
constexpr uint64_t L0C_BYTES = 3 * MICRO_M * MICRO_N * sizeof(float);
} // namespace DualLevelQuantBatchMatmul::BlazeConfig
