/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file wqbmm_cmct_utils.h
 * \brief wqbmmv2 自研 cmct 风格组件的基础工具：编译期整数、shape、对齐函数、arch 常量、AntiQuantMode。
 *        逻辑对标 matmul/common/cmct/utils（integral_constant/common_utils/arch），
 *        为保持 wqbmmv2 目录自研闭环而单独实现，不依赖 cmct 公共库。
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../weight_quant_batch_matmul_v2_arch35_tiling_data.h"

namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct {

// 编译期整数（供 AscendC::Shape 静态维度使用）
template <int32_t t>
using Int = AscendC::Std::integral_constant<int32_t, t>;
using _0 = Int<0>;
using _1 = Int<1>;
using _16 = Int<16>;

// problem shape: m n k batch
struct WqbmmMatmulShape {
    int64_t m;
    int64_t n;
    int64_t k;
    int64_t b;
};

// antiquant scale 模式：per-tensor 标量 / per-channel uint64 向量（fixpipe 随路反量化）
enum class WqbmmAntiQuantMode : uint8_t {
    PER_TENSOR = 0,
    PER_CHANNEL = 1,
};

// tuple 维度索引
constexpr int MNK_M = 0;
constexpr int MNK_N = 1;
constexpr int MNK_K = 2;
constexpr int MNK_B = 3;
constexpr int MNK_M0 = 4;
constexpr int MNK_N0 = 5;

// tuple 取元素（AscendC::Shape/Coord 即 Std::tuple）
template <size_t I, typename T>
__aicore__ constexpr inline decltype(auto) Get(T&& t)
{
    return AscendC::Std::get<I>(AscendC::Std::forward<T>(t));
}

// arch 常量（字节数/元素数）
constexpr int64_t WQBMM_L0A_SIZE = 64 * 1024;
constexpr int64_t WQBMM_L0B_SIZE = 64 * 1024;
constexpr int64_t WQBMM_BT_SIZE = 4096; // L0 bias table(C2) 容量
constexpr uint64_t WQBMM_BLOCK_CUBE = 16;
constexpr uint64_t WQBMM_BLOCK_BYTE_SIZE = 32;
constexpr uint64_t WQBMM_DOUBLE_BUFFER = 2;
// mmad unitflag 语义：3 = 最后一次累加，2 = 非最后一次累加
constexpr uint32_t WQBMM_FINAL_ACCUMULATION = 3;
constexpr uint32_t WQBMM_NON_FINAL_ACCUMULATION = 2;

__host_aicore__ inline int64_t CeilDiv(int64_t a, int64_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

__host_aicore__ inline int64_t CeilAlign(int64_t a, int64_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b * b;
}

__aicore__ inline uint64_t CeilDiv(uint64_t a, uint64_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

__aicore__ inline uint64_t Align(uint64_t a, uint64_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b * b;
}

template <typename T>
__aicore__ inline T Max(T a, T b)
{
    return a > b ? a : b;
}

template <typename T>
__aicore__ inline T Min(T a, T b)
{
    return a > b ? b : a;
}

// per-tensor 场景从 GM 读取 8 字节 antiquant 标量
__aicore__ inline uint64_t LoadQuantScalarFromGm(GM_ADDR scaleGmAddr)
{
    return *reinterpret_cast<__gm__ uint64_t*>(scaleGmAddr);
}

// L2 cache 关闭策略（仅 __NPU_ARCH__ == 5102 生效），对齐旧 kernel_util.h 的 SetL2CacheHintHelper
template <typename xType, typename wType>
__aicore__ inline void SetL2CacheHint(wqbmmv2_tiling::L2CacheMode l2CacheDisable, AscendC::GlobalTensor<xType>& aGlobal,
                                      AscendC::GlobalTensor<wType>& bGlobal)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
    if (l2CacheDisable == wqbmmv2_tiling::L2CacheMode::ALL_L2_CACHE_DISABLE ||
        l2CacheDisable == wqbmmv2_tiling::L2CacheMode::A_L2_CACHE_DISABLE) {
        aGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    if (l2CacheDisable == wqbmmv2_tiling::L2CacheMode::ALL_L2_CACHE_DISABLE ||
        l2CacheDisable == wqbmmv2_tiling::L2CacheMode::B_L2_CACHE_DISABLE) {
        bGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
#endif
}

} // namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct
