/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#ifndef ACTS_ULQ_TILING_STRUCT_H_
#define ACTS_ULQ_TILING_STRUCT_H_

#include <cstdint>

// elewise 一维切分常量: 每核最小数据量 4KB(bits)/多核元素对齐 512/UB 对齐 256B(float 计 64)
constexpr int64_t kMinTilingBitsPerCore = 32768;
constexpr int64_t kElemAlignFactor = 512;
constexpr int64_t kUbAlignBytes = 256;
// UB 固定开销: 标量链临时 2×256B + clamp 标量落点 64B
constexpr int64_t kUbFixedBytes = 576;
// 每元素 UB 预算(字节): fp32=9 全缓冲×4B+2 int8 mask×1B; fp16=9 全缓冲×4B+2 half 入×2B+4 half 出×2B
constexpr int64_t kBytesPerElemFp32 = 38;
constexpr int64_t kBytesPerElemFp16 = 48;

struct ActsUlqTilingData {
    int64_t dim0;                // x 元素总数(展平一维)
    int64_t blockFormer;         // 每核基础元素数(512 对齐)
    int64_t blockNum;            // 虚拟 block 数(=blockDim;每 block 一连续区间)
    int64_t ubFormer;            // UB 单段元素数(256B 对齐,float 计)
    int64_t ubLoopOfFormerBlock; // 首 block 的 UB 循环次数
    int64_t ubTailOfFormerBlock; // 首 block 的尾段大小
    int64_t ubLoopOfTailBlock;   // 尾 block 的 UB 循环次数
    int64_t ubTailOfTailBlock;   // 尾 block 的尾段大小
    int64_t fixedMin;            // attr fixed_min(0/1)
    int64_t numBits;             // attr num_bits(恒 8,校验后放行)
};

#endif
