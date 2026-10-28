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
 * \file bucketize_v2_common_simt.h
 * \brief
 */
#ifndef BUCKETIZE_V2_COMMON_SIMT_H
#define BUCKETIZE_V2_COMMON_SIMT_H

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "bucketize_v2_struct.h"
#include "kernel_operator.h"
#if (__NPU_ARCH__ != 5162)
#include "simt_api/asc_simt.h"
#endif
// dav_5162：asc_simt.h 不引入（ccec 不支持 simt-vf 线程模型），但 __simt_callee__ 由
// 编译器预定义为 cce_simt_callable（__clang_cce_defines.h），InnerBinaryQuery 本体未用
// 线程原语，串行调用安全

namespace BucketizeV2 {
using namespace AscendC;

constexpr uint32_t THREAD_DIM_2048 = 2048;

// dav_5162：bf16 的 static_cast<float> + fcmp 会被后端降级为 bf16 直接比较（i64 setcc
// 不支持），改用 union 位转换（bf16 位模式左移16位即 float 位模式）得到真 float 再比较
__aicore__ inline float Bf16BitsToFloat(uint16_t bits)
{
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = static_cast<uint32_t>(bits) << 16;
    return cvt.f;
}

// dav_5162：i64 setcc 后端不支持，64 位比较用双 32 位分段软件模拟：
// 高 32 位须按有符号比较（承载 int64 符号位，负数高位 0xFFFFFFFF 按无符号比恒大，
// 正负混合时方向会反转）；高位相等再比低 32 位，低 32 位须按无符号比较（借位语义），
// 将符号位翻转后用有符号比较等价实现——全程仅依赖 i32 有符号 setcc/相等/异或
__aicore__ inline bool MvGt(int64_t a, int64_t b)
{
    const int32_t ah = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(a) >> 32));
    const int32_t bh = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(b) >> 32));
    const int32_t al = static_cast<int32_t>(static_cast<uint32_t>(a) ^ 0x80000000u);
    const int32_t bl = static_cast<int32_t>(static_cast<uint32_t>(b) ^ 0x80000000u);
    return (ah > bh) || (ah == bh && al > bl);
}

__aicore__ inline bool MvGe(int64_t a, int64_t b)
{
    return !MvGt(b, a);
}

// dav_5162：标量浮点比较对 ±inf 异常，浮点输入先按位判别 ±inf（纯整型位比较，
// 不经浮点比较链路）：返回 1(+inf) / -1(-inf) / 0(非 inf)
template <typename T>
__aicore__ inline int8_t InfSign(const T& value)
{
    if constexpr (sizeof(T) == 4) {
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(&value);
        if ((bits & 0x7FFFFFFFu) == 0x7F800000u) {
            return (bits & 0x80000000u) != 0 ? -1 : 1;
        }
    } else if constexpr (sizeof(T) == 2) {
        const uint16_t bits = *reinterpret_cast<const uint16_t*>(&value);
        constexpr uint16_t infBits = std::is_same_v<T, bfloat16_t> ? 0x7F80u : 0x7C00u;
        if ((bits & 0x7FFFu) == infBits) {
            return (bits & 0x8000u) != 0 ? -1 : 1;
        }
    }
    return 0;
}

#if (__NPU_ARCH__ == 5162)
// dav_5162：InnerBinaryQuery 去掉 __simt_callee__ 属性（普通 __aicore__ 函数，
// 可从串行实现调用、也可调用 GetBlockIdx 等系统函数；950 保持 simt 属性供 simt-vf 调用）
#define BUCKETIZE_INNER_SIMT_ATTR
#else
#define BUCKETIZE_INNER_SIMT_ATTR __simt_callee__
#endif
template <typename X_T, typename B_T, typename Y_T, typename INDICES_T = int64_t, bool RIGHT = false>
BUCKETIZE_INNER_SIMT_ATTR __aicore__ inline Y_T InnerBinaryQuery(X_T value, Y_T start, Y_T end, __gm__ B_T* bound,
                                                                 int64_t innerMaxIter)
{
    INDICES_T left = start;
    INDICES_T right = end;
#if (__NPU_ARCH__ == 5162)
// dav_5162：后端不支持 i64 setcc 标量比较与 GM 64 位索引，循环计数/哨兵/GM 访问均降
    // int32（5162 Memory 1GB，boundSize 必然 < 2^31，中转无损）；
    // bfloat16/half 标量比较在 AICore 不允许，经 float 中转
    // 半精度浮点(bf16/half)标量比较被 5162 后端展开为 i64 setcc（不支持），
    // sizeof<=2 且非整型（即 bf16/half/fp16 窄浮点）一律经 float 中转比较
    constexpr bool INNER_NEED_FP_CAST = (sizeof(B_T) <= 2 && !std::is_integral<B_T>::value) ||
                                        (sizeof(X_T) <= 2 && !std::is_integral<X_T>::value);
    constexpr bool INNER_HAS_FLOAT = !std::is_integral<B_T>::value || !std::is_integral<X_T>::value;
    // ±inf 短路：浮点输入为 ±inf 时直接返回窗口端点（有限边界下 +inf→end / -inf→start，
    // 与 right 取值无关），规避 5162 标量浮点比较对 ±inf 的异常结果
    if constexpr (!std::is_integral<X_T>::value) {
        const int8_t infSign = InfSign(value);
        if (infSign > 0) {
            return end;
        }
        if (infSign < 0) {
            return start;
        }
    }
    const int32_t iterLimit = static_cast<int32_t>(innerMaxIter);
    int32_t left32 = static_cast<int32_t>(left);
    int32_t right32 = static_cast<int32_t>(right);
    for (int32_t i = 0; i < iterLimit; i++) {
        if (left32 >= right32) {
            break;
        }
        const int32_t mid32 = left32 + ((right32 - left32) >> 1);
        const B_T midValue = bound[mid32];
        bool cond = false;
        if constexpr (INNER_NEED_FP_CAST) {
            float mv;
            float cv;
            if constexpr (std::is_same_v<B_T, bfloat16_t>) {
                mv = Bf16BitsToFloat(*reinterpret_cast<const uint16_t*>(&midValue));
            } else {
                mv = static_cast<float>(midValue);
            }
            if constexpr (std::is_same_v<X_T, bfloat16_t>) {
                cv = Bf16BitsToFloat(*reinterpret_cast<const uint16_t*>(&value));
            } else {
                cv = static_cast<float>(value);
            }
            if constexpr (RIGHT) {
                cond = !(mv > cv);
            } else {
                cond = !(mv >= cv);
            }
        } else if constexpr (INNER_HAS_FLOAT) {
            // fp32 或整型/浮点混合：统一显式经 float 中转后比较；
            // 混合类型直接比较会被 5162 后端降级（浮点侧截断为整型），
            // 原 else 分支对 fp32 做 int32 截断中转同样是错的，一并修正
            const float mv = static_cast<float>(midValue);
            const float cv = static_cast<float>(value);
            if constexpr (RIGHT) {
                cond = !(mv > cv);
            } else {
                cond = !(mv >= cv);
            }
        } else if constexpr (sizeof(B_T) == 8 || sizeof(X_T) == 8) {
            // 64位整型: i64 setcc后端不支持，软件模拟64位比较（双32位分段）
            if constexpr (RIGHT) {
                cond = !(MvGt(static_cast<int64_t>(midValue), static_cast<int64_t>(value)));
            } else {
                cond = !(MvGe(static_cast<int64_t>(midValue), static_cast<int64_t>(value)));
            }
        } else {
            // 8/16/32位dtype: int32中转比较（无损）
            const int32_t mv = static_cast<int32_t>(midValue);
            const int32_t cv = static_cast<int32_t>(value);
            if constexpr (RIGHT) {
                cond = !(mv > cv);
            } else {
                cond = !(mv >= cv);
            }
        }
        left32 = cond ? mid32 + 1 : left32;
        right32 = cond ? right32 : mid32;
    }
    left = static_cast<INDICES_T>(left32);
#else
    for (int64_t i = 0; i < innerMaxIter; i++) {
        if (left >= right) {
            break;
        }
        INDICES_T mid = left + ((right - left) >> 1);
        B_T midValue = bound[mid];
        bool cond = false;
        if constexpr (RIGHT) {
            cond = !(midValue > value);
        } else {
            cond = !(midValue >= value);
        }
        left = cond ? mid + 1 : left;
        right = cond ? right : mid;
    }
#endif
    return static_cast<Y_T>(left);
}

} // namespace BucketizeV2
#endif // BUCKETIZE_V2_COMMON_SIMT_H
