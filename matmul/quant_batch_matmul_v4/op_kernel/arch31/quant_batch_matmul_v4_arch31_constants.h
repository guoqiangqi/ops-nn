/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_arch31_constants.h
 * \brief KirinX90/Kirin9030 arch31 S8S4 shared constants
 */

#ifndef QUANT_BATCH_MATMUL_V4_ARCH31_CONSTANTS_H
#define QUANT_BATCH_MATMUL_V4_ARCH31_CONSTANTS_H

#include <cstdint>

#if defined(__NPU_ARCH__)
#define QBMM_ARCH31_INLINE __aicore__ inline
#else
#define QBMM_ARCH31_INLINE inline
#endif

namespace qbmm_arch31 {

constexpr uint32_t A_FRAC_M = 16U;
constexpr uint32_t A_FRAC_K = 32U;
constexpr uint32_t B_FRAC_N = 16U;
constexpr uint32_t B_FRAC_K = 64U;
constexpr uint32_t A_FRAC_BYTES = A_FRAC_M * A_FRAC_K;
constexpr uint32_t B_FRAC_BYTES = 512U;
constexpr uint32_t INT4_NUMS_IN_INT32 = 8U;
constexpr uint32_t INT32_PER_B_FRAC = B_FRAC_BYTES / sizeof(int32_t);
constexpr uint32_t PER_VEG_NUM = 64U;
constexpr uint32_t L1_K_M1 = 256U;
constexpr uint32_t M1_TILE_N = 128U;
constexpr uint32_t UB_BLOCK_BYTES = 32U;
// Fallback only when platform capacity query is unavailable.
constexpr int64_t UB_SAFE_BYTES = 118 * 1024;
constexpr int64_t L1_DEFAULT_BYTES = 512 * 1024;
constexpr int64_t L0A_DEFAULT_BYTES = 64 * 1024;
constexpr int64_t L0B_DEFAULT_BYTES = 64 * 1024;
constexpr int64_t L0C_DEFAULT_BYTES = 64 * 1024;
constexpr int64_t UB_BYTES_PER_ELEM = 10;
constexpr int64_t UB_FIXED_EXTRA_BYTES = 512;

QBMM_ARCH31_INLINE uint32_t CeilDiv(uint32_t a, uint32_t b) { return (b == 0U) ? 0U : ((a + b - 1U) / b); }

QBMM_ARCH31_INLINE uint32_t AlignUp(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }

QBMM_ARCH31_INLINE int64_t CeilDiv64(int64_t a, int64_t b) { return (b == 0) ? 0 : ((a + b - 1) / b); }

QBMM_ARCH31_INLINE int64_t AlignUp64(int64_t a, int64_t b) { return CeilDiv64(a, b) * b; }

QBMM_ARCH31_INLINE int64_t GeneralUbBytes(int64_t tileM, int64_t tileN)
{
    return tileM * tileN * UB_BYTES_PER_ELEM + tileM * static_cast<int64_t>(sizeof(float)) + UB_FIXED_EXTRA_BYTES;
}

QBMM_ARCH31_INLINE int64_t GeneralL1Bytes(int64_t tileM, int64_t tileN, int64_t groupSize, int64_t kChunk)
{
    const int64_t aBytes = 2 * tileM * groupSize;
    const int64_t bBytes = 2 * CeilDiv64(groupSize, B_FRAC_K) * CeilDiv64(tileN, B_FRAC_N) * B_FRAC_BYTES;
    const int64_t scaleRows = (kChunk > 0) ? CeilDiv64(kChunk, groupSize) : 1;
    const int64_t sBytes = 2 * scaleRows * tileN * static_cast<int64_t>(sizeof(uint64_t));
    const int64_t oBytes = 2 * tileM * tileN * static_cast<int64_t>(sizeof(uint16_t));
    return aBytes + bBytes + sBytes + oBytes;
}

QBMM_ARCH31_INLINE int64_t GeneralL0aBytes(int64_t tileM, int64_t groupSize) { return tileM * groupSize; }

QBMM_ARCH31_INLINE int64_t GeneralL0bBytes(int64_t tileN, int64_t groupSize)
{
    return CeilDiv64(groupSize, B_FRAC_K) * CeilDiv64(tileN, B_FRAC_N) * B_FRAC_BYTES;
}

QBMM_ARCH31_INLINE int64_t GeneralL0cBytes(int64_t tileM, int64_t tileN)
{
    return tileM * tileN * static_cast<int64_t>(sizeof(int32_t));
}

QBMM_ARCH31_INLINE int64_t M1UbBytes(int64_t tileN)
{
    return A_FRAC_M * tileN * 12 + A_FRAC_M * static_cast<int64_t>(sizeof(float)) + 2 * UB_FIXED_EXTRA_BYTES;
}

QBMM_ARCH31_INLINE int64_t M1L1Bytes(int64_t k, int64_t groupNum, int64_t tileN)
{
    return k * A_FRAC_M + 2 * groupNum * tileN * static_cast<int64_t>(sizeof(uint64_t)) +
           2 * A_FRAC_M * tileN * static_cast<int64_t>(sizeof(uint16_t));
}

#undef QBMM_ARCH31_INLINE

} // namespace qbmm_arch31

#endif // QUANT_BATCH_MATMUL_V4_ARCH31_CONSTANTS_H
