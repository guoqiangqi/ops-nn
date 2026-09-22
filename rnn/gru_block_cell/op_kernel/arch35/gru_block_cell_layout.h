/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRU_BLOCK_CELL_LAYOUT_H
#define GRU_BLOCK_CELL_LAYOUT_H

// 布局算术与片上分配器（namespace gru_block_cell::layout）。
// 常量 / CeilDiv·CeilAlign·MinU·MaxU / Bump（32B 对齐的片上偏移分配器）/
// RowStripe·DrainStripe（splitM 半区行分派）/ FinFinalize（Neumaier 收尾）。
// 决策量本身来自 host TilingData，本层只做纯算术推导。

#include <cstdint>
#include "kernel_operator.h"

// ===========================================================================
// 基础常量与纯标量布局算术（fp32 单 dtype 版；算术工具为本地实现，与公共头
// common/inc/op_kernel/kernel_utils.h 的 ops:: 语义重复但该头不在本算子 kernel
// 的 include 路径上——取舍见下方 CeilDiv 处登记）
// ===========================================================================
namespace gbc {
namespace layout {

constexpr uint32_t CUBE_BLOCK = 16; // M/N 侧分形边长（元素，与 dtype 无关）
constexpr uint32_t C0_BYTES = 32;   // ⚠ 字节；fp32 的 C0 = 8 元素（分形 16x8）
constexpr uint32_t C0F = C0_BYTES / sizeof(float);
constexpr uint32_t BT_ALIGN = 64;      // BT 表突发粒度（字节）
constexpr uint32_t BITS_PER_BYTE = 8;  // msk 位图换算（1 bit/元素；host tiling 同名常量同值）
constexpr uint32_t DRAIN_CHUNK = 2048; // L0C→UB drain 列宽分块（fixpipe nSize 实测安全界；
                                       // Te 内部 main_loop_n_size=512 分段在 SPLIT_M 大宽度
                                       // 下静默丢数据——实测 H=4097 主片 4096 列全零交付）

// 片上容量与预算常量在 host 侧（决策唯一真值：tiling_arch35.cpp 的
// ComputeLayoutDecision；常量 GRU_TIL_* 在共享头 gru_block_cell_tiling_struct.h）。
// kernel 不做容量/策略判定，只消费 TilingData。
// 布局算术三件套。与 common/inc/op_kernel/kernel_utils.h 的 ops:: 版语义重复，
// 但该公共头不在本算子 kernel 的 include 路径上（裸 include 会被 CANN 内部同名头
// 抢先解析），故保留本地实现。无 b==0 守卫：全部调用点除数为编译期非零常量或
// host gate 保证的正值。
__aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t CeilAlign(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }
__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return (a < b) ? a : b; }
__aicore__ inline uint32_t MaxU(uint32_t a, uint32_t b) { return (a > b) ? a : b; }

// ---------------------------------------------------------------------------
// Bump — 单一 on-chip buffer 的运行期布局器（每笔分配对齐 32B；DataCopy 族以
// 32B 块表达长度/步长，不对齐的起始偏移会整块漂移）。
// ---------------------------------------------------------------------------
struct Bump {
    uint32_t cur;
    __aicore__ inline explicit Bump(uint32_t base = 0) : cur(base) {}
    __aicore__ inline uint32_t Take(uint32_t bytes)
    {
        uint32_t o = cur;
        cur += gbc::layout::CeilAlign(bytes, C0_BYTES);
        return o;
    }
    template <typename T>
    __aicore__ inline uint32_t TakeT(uint32_t elems)
    {
        return Take(elems * sizeof(T));
    }
};

// ---------------------------------------------------------------------------
// NzLayout — NZ 分形布局（(m,k) → (k/c0)*rowsAligned*c0 + m*c0 + k%c0）。
// rowsAligned 是**父 tile**的对齐行数（外层步长），与 rows 分立：紧凑 tile 与
// 大 tile 的列块切片同形不同步长（门平面抽取 stride 陷阱同源）。
// ---------------------------------------------------------------------------
struct NzLayout {
    uint32_t rows;
    uint32_t cols;
    uint32_t c0;
    uint32_t rowsAligned;

    __aicore__ inline NzLayout(uint32_t r, uint32_t c, uint32_t c0In, uint32_t parentRows)
        : rows(r), cols(c), c0(c0In), rowsAligned(CeilAlign(parentRows, CUBE_BLOCK))
    {}
    __aicore__ inline uint32_t ColBlock(uint32_t kb) const { return kb * rowsAligned * c0; }
};

// ---------------------------------------------------------------------------
// RowStripe — 一个 AIV 独占的行区间。L1 无写仲裁，双 AIV 回灌安全完全依赖
// 「写回分区 == drain 交付分区」这一构造不变量（与 RowStripe 构造同源）。
// ---------------------------------------------------------------------------
struct RowStripe {
    uint32_t base;
    uint32_t count;
};

// Fixpipe(isToUB) 交付给单 AIV 的行数（ALLOCATION 上界；odd m 下 AIV1 实际
// 有效行数少一，pad 行不携带数据）。
__aicore__ inline uint32_t DrainRowsMax(uint32_t m, bool splitM) { return splitM ? CeilDiv(m, 2) : m; }

// ---------------------------------------------------------------------------
// FinFinalize — Neumaier 累加的收尾：acc += comp，附有限性守卫（2-scratch 形态：
// t1 先承载 |acc| 供比较，消费后复用作 acc+comp——UB 平面数从 14 缩到
// 8 时去掉了独立 t3 平面，A/B 端收尾与激活共用 t1/t2 两 scratch）。
// 部分和含 ±Inf/NaN 时 TwoSum 的补偿项无定义（Inf−Inf=NaN），按
// 「Inf 经激活饱和 / NaN 逐元素传播」契约直接采用主和：
// msk = (|acc| ≤ FLT_MAX)（NaN 比较恒 false）；acc = msk ? acc+comp : acc。
// ---------------------------------------------------------------------------
constexpr float FLT_MAX_LIMIT = 3.402823466385288598e+38F; // FLT_MAX

__aicore__ inline void FinFinalize(const AscendC::LocalTensor<float>& acc, const AscendC::LocalTensor<float>& comp,
                                   const AscendC::LocalTensor<float>& t1, const AscendC::LocalTensor<float>& t2,
                                   const AscendC::LocalTensor<uint8_t>& msk, uint32_t n)
{
    AscendC::Abs(t1, acc, n);
    AscendC::Duplicate(t2, FLT_MAX_LIMIT, n);
    AscendC::Compares(msk, t1, t2, AscendC::CMPMODE::LE, n); // finite 判定（NaN 恒 false）
    AscendC::Add(t1, acc, comp, n);                          // t1 = acc+comp（|acc| 已被消费，scratch 复用）
    AscendC::Select(acc, msk, t1, acc, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
}

// DrainToUB(splitM=true) 交给本 AIV 的 stripe：每 AIV 得 CeilDiv(m,2) 行、
// AIV k 从 k*CeilDiv(m,2) 起（硬件实测 CeilDiv 而非 m/2；m=1 时 AIV1 为 0 行）。
__aicore__ inline RowStripe DrainStripe(uint32_t m, bool splitM, uint32_t subBlockIdx)
{
    RowStripe s;
    if (splitM) {
        const uint32_t half = CeilDiv(m, 2);
        s.base = subBlockIdx * half;
        s.count = (s.base >= m) ? 0 : (MinU(m - s.base, half));
    } else {
        s.base = 0;
        s.count = (subBlockIdx == 0) ? m : 0;
    }
    return s;
}

} // namespace layout
} // namespace gbc

#endif // GRU_BLOCK_CELL_LAYOUT_H
