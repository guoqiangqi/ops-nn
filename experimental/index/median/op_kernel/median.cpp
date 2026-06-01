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
 * \file median.cpp
 * \brief Median 算子 kernel 入口：TPipe 外置 + 按 tiling 字段分发到 5 个 Atanh 风格 class
 */
#include "median.h"

// 主路条件：L<=8192 && nSeg==0 && dt!=4(int64)
//   nSeg>0      → BigSort（多核分段排序）
//   dt==4       → Heap (int64)
//   dt 是 fp 且 L>8192 → BigSel (fp L<=24576 常驻) 或 Big (L>24576)
//   else (L>8192 int) → Big
__aicore__ inline bool ShouldUseMainPath(uint32_t dt, uint32_t L, uint32_t ns)
{
    return (ns == 0) && (dt != 4) && (L <= 8192);
}

#define DISPATCH_MAIN(T_)                         \
    do {                                          \
        NsMedian::MedianMain<T_> op;              \
        op.Init(&pipe, x, y, z, s, e, L, m, Pad); \
        op.Process();                             \
    } while (0)

#define DISPATCH_SMALL(T_)                   \
    do {                                     \
        NsMedian::MedianSmallL<T_> op;       \
        op.Init(&pipe, x, y, z, s, e, L, m); \
        op.Process();                        \
    } while (0)

#define DISPATCH_BIGSEL(T_)                  \
    do {                                     \
        NsMedian::MedianBigSel<T_> op;       \
        op.Init(&pipe, x, y, z, s, e, L, m); \
        op.Process();                        \
    } while (0)

#define DISPATCH_BIG(T_)                     \
    do {                                     \
        NsMedian::MedianBig<T_> op;          \
        op.Init(&pipe, x, y, z, s, e, L, m); \
        op.Process();                        \
    } while (0)

#define DISPATCH_HEAP(T_)                    \
    do {                                     \
        NsMedian::MedianHeap<T_> op;         \
        op.Init(&pipe, x, y, z, s, e, L, m); \
        op.Process();                        \
    } while (0)

#define DISPATCH_BIGSORT(T_)                                      \
    do {                                                          \
        NsMedian::MedianBigSort<T_> op;                           \
        op.Init(&pipe, x, y, z, workspace, b, L, m, ns, bid, bn); \
        op.Process();                                             \
    } while (0)

// 单一 schMode；dtype 运行期分发
template <uint32_t schMode>
__global__ __aicore__ void median(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MedianTilingData);
    GET_TILING_DATA_WITH_STRUCT(MedianTilingData, td, tiling);
    uint32_t b = (uint32_t)td.batch, L = (uint32_t)td.redLen, m = (uint32_t)td.mid, dt = (uint32_t)td.dtype,
             ns = (uint32_t)td.nSeg;

    uint32_t bid = GetBlockIdx(), bn = GetBlockNum();
    if (bn == 0)
        return;
    TPipe pipe;

    // ----- BigSort：fp 大 L 多核分段（nSeg > 0）-----
    if (ns > 0) {
        if (dt == 0) {
            DISPATCH_BIGSORT(half);
        } else if (dt == 1) {
            DISPATCH_BIGSORT(float);
        } else if (dt == 3) {
            DISPATCH_BIGSORT(bfloat16_t);
        }
        return;
    }

    // 普通：先算 (s, e) per-core
    uint32_t per = (b + bn - 1) / bn, s = bid * per, e = s + per;
    if (e > b)
        e = b;
    if (s >= b)
        return;

    // ----- Heap：int64 -----
    if (dt == 4) {
        DISPATCH_HEAP(int64_t);
        return;
    }

    // ----- 主路：L<=8192 多行 Sort32+MrgSort -----
    if (ShouldUseMainPath(dt, L, ns)) {
        // Pad 多档：小 L 用更小 Pad 让 K 翻倍提高 batch 密度
        //   Pad ∈ {32, 64, 128, 256, 512, 1024, 2048, 4096, 8192}
        //   非 4^k (64/256/1024/4096) 用 4-way 主体 + 2-way 收尾
        // 实验确认：L=1024 用 Pad=1024 K=8 + 2-way 收尾比 Pad=2048 K=4 快 ~2× (Sort 工作量减半压倒 2-way 开销)
        // L∈(2048,4096] 加 Pad=4096 档 (K=2)，比 Pad=8192 K=1 batch 密度翻倍（[4095,1023] 0.29→~0.55x）
        // 小 L fp 大 batch：连续搬 + Gather 散到 [K,Pad=32] 槽 + Sort32（避免 MainPath 小 L 走 per-row 搬运瓶颈）
        if (L <= 32 && (dt == 0 || dt == 1 || dt == 3)) {
            if (dt == 0) {
                DISPATCH_SMALL(half);
            } else if (dt == 1) {
                DISPATCH_SMALL(float);
            } else {
                DISPATCH_SMALL(bfloat16_t);
            }
            return;
        }
        uint32_t Pad = (L <= 32)   ? 32 :
                       (L <= 64)   ? 64 :
                       (L <= 128)  ? 128 :
                       (L <= 256)  ? 256 :
                       (L <= 512)  ? 512 :
                       (L <= 1024) ? 1024 :
                       (L <= 2048) ? 2048 :
                       (L <= 4096) ? 4096 :
                                     8192;
        if (dt == 0) {
            DISPATCH_MAIN(half);
        } else if (dt == 1) {
            DISPATCH_MAIN(float);
        } else if (dt == 2) {
            DISPATCH_MAIN(int32_t);
        } else if (dt == 3) {
            DISPATCH_MAIN(bfloat16_t);
        } else if (dt == 5) {
            DISPATCH_MAIN(int16_t);
        } else if (dt == 6) {
            DISPATCH_MAIN(uint8_t);
        } else if (dt == 7) {
            DISPATCH_MAIN(int8_t);
        }
        return;
    }

    // ----- BigSel：fp 8192<L<=24576 单行整行常驻 -----
    bool isFp = (dt == 0 || dt == 1 || dt == 3);
    if (isFp && L <= 24576) {
        if (dt == 0) {
            DISPATCH_BIGSEL(half);
        } else if (dt == 1) {
            DISPATCH_BIGSEL(float);
        } else if (dt == 3) {
            DISPATCH_BIGSEL(bfloat16_t);
        }
        return;
    }

    // ----- Big：fp L>24576 或 int L>8192 -----
    if (dt == 0) {
        DISPATCH_BIG(half);
    } else if (dt == 1) {
        DISPATCH_BIG(float);
    } else if (dt == 2) {
        DISPATCH_BIG(int32_t);
    } else if (dt == 3) {
        DISPATCH_BIG(bfloat16_t);
    } else if (dt == 5) {
        DISPATCH_BIG(int16_t);
    } else if (dt == 6) {
        DISPATCH_BIG(uint8_t);
    } else if (dt == 7) {
        DISPATCH_BIG(int8_t);
    }
}

#undef DISPATCH_MAIN
#undef DISPATCH_SMALL
#undef DISPATCH_BIGSEL
#undef DISPATCH_BIG
#undef DISPATCH_HEAP
#undef DISPATCH_BIGSORT
