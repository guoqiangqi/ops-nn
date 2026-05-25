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
 * \file general_topk_base.h
 * \brief Base definitions: constants, UB alignment utility, and TopKTypeTrait (shared by all sub-files)
 *
 * This file is the foundation of the general_topk operator's codebase.  It defines:
 *   1. Global constants (TOPK_THREAD_NUM, TOPK_RADIX_BITS, UB_SORT_MAX, etc.)
 *   2. AlignAllocN() — UB 32-byte alignment helper for LocalMemAllocator allocations
 *   3. HIST_BUF_N / EQUAL_CNT_N — constexpr UB buffer sizes for radix histogram and counters
 *   4. TopKTypeTrait<T> — Type conversion trait that maps signed/float types to unsigned SortType
 *
 * Dependency graph:
 *   general_topk_base.h ← general_topk_sort.h ← general_topk_core.h ← general_topk_simt.h
 *   general_topk_base.h ← general_topk_select.h ← general_topk_core.h
 *   general_topk_base.h ← general_topk_multi.h ← general_topk_simt.h
 */

#ifndef GENERAL_TOPK_BASE_H
#define GENERAL_TOPK_BASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "general_topk_tiling_data.h"
#include "general_topk_tiling_key.h"

using namespace AscendC;

/*!
 * TOPK_THREAD_NUM — Number of threads per VF kernel launch (fixed at 256)
 *
 * All __simt_vf__ kernels use __launch_bounds__(TOPK_THREAD_NUM) = 256 threads.
 * This matches ascend950's hardware warp size (32) × 8 warps per block.
 * 256 threads provide:
 *   - 8 warps for warp-grouped prefix sum (8 × 32 bins = 256 radix bins)
 *   - Full coverage of UB_SORT_MAX=2048 elements (each thread handles 2048/256=8 elements)
 *   - Sufficient parallelism for atomic gather operations
 */
constexpr uint32_t TOPK_THREAD_NUM = 256;

/*!
 * TOPK_RADIX_BITS — Number of bits processed per radix iteration (8 bits = 1 byte)
 *
 * Each iteration of RadixSelect processes 8 bits of the SortType key, producing
 * TOPK_RADIX_BINS = 256 bins.  This balances:
 *   - Fewer iterations (sizeof(SortType)*8 / 8 iterations) vs smaller bins
 *   - 256 bins fit in a single warp's shfl_up prefix sum (8 warps × 32 bins)
 *
 * For 32-bit SortType: 4 iterations (32/8)
 * For 64-bit SortType: 8 iterations (64/8)
 */
constexpr uint32_t TOPK_RADIX_BITS = 8;

/*!
 * TOPK_RADIX_BINS — Number of radix bins per iteration (= 256 = 1 << TOPK_RADIX_BITS)
 *
 * Must equal 256 for the warp-grouped prefix sum algorithm:
 *   - 8 warps divide 256 bins into 8 groups of 32 bins each
 *   - Each warp computes intra-group prefix sum via 5-step shfl_up
 *   - Thread 0 scans 8 group totals to find target group (8 iterations)
 */
constexpr uint32_t TOPK_RADIX_BINS = 1u << TOPK_RADIX_BITS;

/*!
 * UB_SORT_MAX — Maximum number of elements that can be sorted entirely in UB
 *
 * Value: 2048 (must be a power of 2 for bitonic sort)
 *
 * Derivation: Constrained by three factors:
 *   1. UB capacity: int64_t path needs 3 × 2048 × 8B = 48KB + histogram/counter ≈ 51KB
 *      (fits in ~64KB dynamic pool on ascend950: ubSize=192KB - DCACHE=128KB)
 *   2. Bitonic sort sync cost: log²(2048) = 132 barriers per sort (acceptable overhead)
 *   3. Power-of-2 requirement: bitonic sort requires nPow2 = next power of 2 >= n
 *      UB_SORT_MAX=2048 means any n <= 2048 can be sorted without merge sort fallback
 *
 * For n > UB_SORT_MAX, ParallelMergeSortGM is used (Phase1: bitonic in UB, Phase2: merge in GM)
 */
constexpr int64_t UB_ALIGN_BYTES = 32;
constexpr int64_t UB_ALIGN_MASK = UB_ALIGN_BYTES - 1;

constexpr int32_t SIGN_BIT_8 = 7;
constexpr int32_t SIGN_BIT_16 = 15;
constexpr int32_t SIGN_BIT_32 = 31;
constexpr int64_t SIGN_BIT_64 = 63;

/*!
 * AlignAllocN — Compute aligned element count for LocalMemAllocator<Hardware::UB> allocation
 *
 * \param n        Number of elements to allocate
 * \param elemSize Size of each element in bytes (sizeof(T))
 * \returns        Aligned element count such that n_aligned * elemSize is 32-byte aligned
 *
 * UB allocation rule: Every LocalMemAllocator<Hardware::UB>::Alloc<T>(N) must satisfy
 *   N * sizeof(T) is a multiple of 32 bytes.  If not, round up N to make it so.
 *
 * Formula: ((n * elemSize + 31) / 32) * 32 / elemSize
 *   - Compute total bytes needed: n * elemSize
 *   - Round up to 32-byte boundary: (totalBytes + 31) / 32 * 32
 *   - Convert back to element count: alignedBytes / elemSize
 *
 * Usage notes:
 *   - This is a __aicore__ function (runtime, not constexpr) — cannot be used in template parameters
 *   - Use HIST_BUF_N / EQUAL_CNT_N for constexpr buffer sizes instead
 *   - Must be called for EVERY UB Alloc to prevent alignment violations
 *   - Example: ubAlloc.Alloc<uint32_t>(AlignAllocN(256, sizeof(uint32_t)))
 *     → 256 * 4 = 1024 bytes, already 32-aligned, returns 256
 *   - Example: ubAlloc.Alloc<int32_t>(AlignAllocN(7, sizeof(int32_t)))
 *     → 7 * 4 = 28 bytes, round to 32, returns 8
 */
__aicore__ inline int64_t AlignAllocN(int64_t n, int64_t elemSize) {
    int64_t totalBytes = n * elemSize;
    return ((totalBytes + UB_ALIGN_MASK) / UB_ALIGN_BYTES) * UB_ALIGN_BYTES / elemSize;
}

/*!
 * HIST_BUF_N — Aligned element count for radix histogram UB buffer
 *
 * Value: 264 (= 256 bins + 4 state slots, 32-byte aligned)
 *
 * The histogram buffer serves dual purpose:
 *   - [0..255]: Radix bin counts (TOPK_RADIX_BINS = 256 bins)
 *   - [256..263]: State storage (desired, remK, desired_hi for 64-bit SortType)
 *     - histogram[256] = desired (low 32 bits)
 *     - histogram[257] = remK
 *     - histogram[258] = desired_hi (high 32 bits, only for sizeof(SortType) > 4)
 *
 * Computed via constexpr inline arithmetic (not AlignAllocN, which is __aicore__):
 *   ((TOPK_RADIX_BINS + 4) * sizeof(uint32_t) + 31) / 32 * 32 / sizeof(uint32_t)
 *   = ((256 + 4) * 4 + 31) / 32 * 32 / 4 = (1040 + 31) / 32 * 32 / 4 = 260 * 4 / 4 = 260
 *   Wait, (1040+31)/32 = 33, 33*32 = 1056, 1056/4 = 264
 *
 * Usage notes:
 *   - Allocated once per Process path (bump allocator, no Free)
 *   - Reused across all slices in a batch loop and across radix iterations within a slice
 *   - Also reused by SelectTop1Slice32 for warp result keys (histogram[warpId])
 */
constexpr int64_t HIST_BUF_N = ((TOPK_RADIX_BINS + 4) * static_cast<int64_t>(sizeof(uint32_t)) + UB_ALIGN_MASK) / UB_ALIGN_BYTES * UB_ALIGN_BYTES / static_cast<int64_t>(sizeof(uint32_t));

/*!
 * EQUAL_CNT_N — Aligned element count for equal-value atomic counter UB buffer
 *
 * Value: 1 (32-byte aligned: 1 * 4 = 4 bytes → rounded to 32 → 8 elements)
 *   Actually: (1 * 4 + 31) / 32 * 32 / 4 = 4+31=35, 35/32=1, 1*32=32, 32/4 = 8
 *
 * The equalCounter buffer is used by GatherOneSlice Pass 2:
 *   - equalCounter[0]: Atomic counter for elements equal to kthVal
 *   - Only 1 element is needed, but UB alignment requires 8 × int32_t = 32 bytes
 *
 * Usage notes:
 *   - Allocated in ProcessRadix and ProcessMultiBlock paths
 *   - Reused across slices (overwritten each iteration)
 */
constexpr int64_t EQUAL_CNT_N = (1 * static_cast<int64_t>(sizeof(int32_t)) + UB_ALIGN_MASK) / UB_ALIGN_BYTES * UB_ALIGN_BYTES / static_cast<int64_t>(sizeof(int32_t));

/*!
 * TopKTypeTrait — Type conversion trait mapping T to unsigned SortType for comparison
 *
 * Purpose: TopK operates on mixed signed/float types, but radix selection and bitonic sort
 *   require unsigned integer comparison that preserves the desired ordering.
 *   TopKTypeTrait::Convert maps each T value to a SortType value such that:
 *   - Ascending unsigned comparison on SortType corresponds to ascending T comparison
 *   - This enables a single "find k-th smallest SortType" algorithm to work for both
 *     Largest and !Largest modes (Largest uses remK = sliceSize - k + 1)
 *
 * Specializations:
 *   - T = unsigned type (uint8_t): SortType = T, Convert = identity (already unsigned)
 *   - T = signed type (int8_t, int16_t, int32_t, int64_t):
 *     SortType = unsigned of same width, Convert flips sign bit (XOR with 1 << (width-1))
 *     This maps -1 to largest unsigned, preserving signed ordering as unsigned ordering
 *   - T = float type (float, half, bfloat16_t):
 *     SortType = unsigned of same width, Convert maps IEEE754 to monotonic unsigned:
 *     - Positive floats: flip sign bit to 0x80... (sort after negatives in unsigned domain)
 *     - Negative floats: flip all bits (reverse ordering so -inf < -1 < -0)
 *     - NaN: mapped to ~SortType(0) (all bits set, sorts to end)
 *
 * Usage notes:
 *   - Convert is __simt_callee__ — callable from both __aicore__ and __simt_vf__ contexts
 *   - SortType is always unsigned — used for radix bin extraction, bitonic comparison, warp shfl packing
 *   - For float/half/bfloat16_t, NaN values are mapped to the maximum SortType value (~0),
 *     so they sort to the end in ascending order (consistent with IEEE754 totalOrder)
 *   - For int64_t, SortType = uint64_t (8 bytes), which affects UB capacity and shfl packing:
 *     - 64-bit keys cannot be packed into a single uint64_t with index for shfl
 *     - SelectTop1Slice64 uses dual shfl_down instead of packed shfl_down
 */
template <typename T>
struct TopKTypeTrait {
    using SortType = T;
    __simt_callee__ static inline SortType Convert(T val) { return val; }
};
template <> struct TopKTypeTrait<float> {
    using SortType = uint32_t;
    __simt_callee__ static inline SortType Convert(float val) {
        if (__isnan(val)) return ~SortType(0);
        uint32_t b = *(const uint32_t*)&val;
        return b ^ ((b >> SIGN_BIT_32) ? 0xFFFFFFFF : 0x80000000);
    }
};
template <> struct TopKTypeTrait<half> {
    using SortType = uint16_t;
    __simt_callee__ static inline SortType Convert(half val) {
        if (__isnan(val)) return ~SortType(0);
        uint16_t b = *(const uint16_t*)&val;
        return b ^ ((b >> SIGN_BIT_16) ? 0xFFFF : 0x8000);
    }
};
template <> struct TopKTypeTrait<bfloat16_t> {
    using SortType = uint16_t;
    __simt_callee__ static inline SortType Convert(bfloat16_t val) {
        float f = static_cast<float>(val);
        if (__isnan(f)) return ~SortType(0);
        uint32_t b = *(const uint32_t*)&f;
        return static_cast<uint16_t>((b ^ ((b >> SIGN_BIT_32) ? 0xFFFFFFFF : 0x80000000)) >> 16);
    }
};
template <> struct TopKTypeTrait<int32_t> {
    using SortType = uint32_t;
    __simt_callee__ static inline SortType Convert(int32_t val) {
        return static_cast<uint32_t>(val) ^ (1u << SIGN_BIT_32);
    }
};
template <> struct TopKTypeTrait<int16_t> {
    using SortType = uint16_t;
    __simt_callee__ static inline SortType Convert(int16_t val) {
        return static_cast<uint16_t>(val) ^ (1u << SIGN_BIT_16);
    }
};
template <> struct TopKTypeTrait<int64_t> {
    using SortType = uint64_t;
    __simt_callee__ static inline SortType Convert(int64_t val) {
        return static_cast<uint64_t>(val) ^ (1ull << SIGN_BIT_64);
    }
};
template <> struct TopKTypeTrait<int8_t> {
    using SortType = uint8_t;
    __simt_callee__ static inline SortType Convert(int8_t val) {
        return static_cast<uint8_t>(val) ^ (1u << SIGN_BIT_8);
    }
};
template <> struct TopKTypeTrait<uint8_t> {
    using SortType = uint8_t;
    __simt_callee__ static inline SortType Convert(uint8_t val) { return val; }
};

#endif  // GENERAL_TOPK_BASE_H