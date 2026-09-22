/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRU_BLOCK_CELL_VECTOR_H
#define GRU_BLOCK_CELL_VECTOR_H

// AIV 侧激活（namespace gru_block_cell::vector）+ VF 主链函数。
// σ/tanh 走 HL 链（regbase VF 无 Sigmoid/Tanh）；tanh 为分段补偿实现；饱和 clamp
// 用 Select 而非 Mins（Mins 的 minNum 语义吞 NaN，破坏 NaN 逐元素传播契约）。
// （原 UB→L1 回灌 FeedbackToL1 已随 h⊙r 改走 GM workspace 而删除——kernel 通路
// 自此无裸路，全部经 AscendC::Te 原子层。）

#include "kernel_operator.h"
#include "gru_block_cell_layout.h"

// ===========================================================================
// gbc::vector:: — AIV 侧激活（NaN 语义加固）+ VF 主链
// ===========================================================================
namespace gbc {
namespace vector {

using gbc::layout::C0F;

// sigmoid(x) = 1/(1+exp(-x))，in-place on dst[0:n]；t1/t2 为 scratch。
// Div 而非 Reciprocal：vrec 是 ~4e-3 快速近似。NaN 逐元素传播、±Inf 饱和
// （Exp(∓Inf)→0/Inf → 1/(1+0)=1 / 1/Inf=0），与 特殊值契约一致。
__aicore__ inline void SigmoidVec(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& t1,
                                  const AscendC::LocalTensor<float>& t2, uint32_t n)
{
    AscendC::Muls(t1, dst, -1.0f, n);
    AscendC::Exp(t1, t1, n);
    AscendC::Adds(t1, t1, 1.0f, n);
    AscendC::Duplicate(t2, 1.0f, n);
    AscendC::Div(dst, t2, t1, n);
}

// tanh(x)，分段补偿（精度要求：默认 (e^{2x}−1)/(e^{2x}+1) 在近零区
// 有 1.67e7 ULP 抵消误差——|x|<6e-8 时 e^{2x} 舍入为 1.0f，tanh 硬归零）。
// 近零区用奇多项式（x·(1+O(x²))，相对精度存活），远离零用 exp 形式（答案不在
// 零附近，无抵消），Select 连接。系数为 devkit 最小极大集（0.55 切分）。
// ⚠ 饱和 clamp 用 Select 而非 Mins：Mins 的 minNum 语义 min(NaN,20)=20 会吞
// NaN；Select(GT ? 20 : x) 对 NaN 恒走 x 支路 → NaN 传播。
__aicore__ inline void TanhVec(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                               const AscendC::LocalTensor<float>& t1, const AscendC::LocalTensor<float>& t2,
                               const AscendC::LocalTensor<float>& t3, const AscendC::LocalTensor<uint8_t>& msk,
                               uint32_t n)
{
    // --- 近零：tanh(x) = x + x³·P(x²) ---
    AscendC::Mul(t1, src, src, n); // t1 = x²
    AscendC::Muls(t2, t1, 0.0157296831f, n);
    AscendC::Adds(t2, t2, -0.0523029624f, n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, 0.133152977f, n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, -0.333327681f, n);
    AscendC::Mul(t2, t2, t1, n);  // t2 = x²·P
    AscendC::Mul(t2, t2, src, n); // t2 = x³·P
    AscendC::Add(t2, t2, src, n); // t2 = x + x³·P

    // --- 远离零：(e^{2x}−1)/(e^{2x}+1)，x>20 处 Select 饱和（e^{2x} fp32 溢出） ---
    AscendC::Muls(t3, src, 2.0f, n);
    AscendC::Duplicate(t1, 20.0f, n); // t1 此处空闲（x² 已被消费）
    AscendC::Compares(msk, t3, 20.0f, AscendC::CMPMODE::GT, n);
    AscendC::Select(t3, msk, t1, t3, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
    AscendC::Exp(t3, t3, n);
    AscendC::Adds(t1, t3, 1.0f, n);  // t1 = e+1
    AscendC::Adds(t3, t3, -1.0f, n); // t3 = e−1
    AscendC::Div(t3, t3, t1, n);

    // --- 连接：|x| < 0.55 走多项式（NaN 比较恒 false → 走 exp 支路 → NaN）---
    AscendC::Abs(t1, src, n);
    AscendC::Compares(msk, t1, 0.55f, AscendC::CMPMODE::LT, n);
    AscendC::Select(dst, msk, t2, t3, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
}

// ---------------------------------------------------------------------------
// 回灌 UB → L1：按列块手摆 NZ（⚠ 不能用 DataCopy(l1, ub, Nd2NzParams)——该重载
// 先经 stack buffer 中转再单次连续 burst，dstNzC0Stride 不进寻址，只能产紧凑
// tile，写不进大 tile 的列块切片；扁平重载直落 CopyUbufToCbuf，布局自述）。
// srcCols 为本列片宽 w（必须 8 对齐——srcStride 以 32B 块计，行距非整块不可表达）；
// UB 源平面行距即 w（列片紧凑排布，见 kernel.h DATAFLOW NOTES #1），故
// srcStride = w/c0 − 1 恰好跳过本行其余列块。
// dstColBlock0 = s/c0：列片外提后回灌只写 aH 的 [s, s+w) 列块区间。
// ---------------------------------------------------------------------------
__aicore__ inline void FeedbackToL1(const AscendC::LocalTensor<float>& l1, const AscendC::LocalTensor<float>& src,
                                    const gbc::layout::NzLayout& dstTile, uint32_t srcCols, uint32_t dstColBlock0,
                                    const gbc::layout::RowStripe& stripe)
{
    const uint32_t c0 = dstTile.c0;
    const uint32_t srcBlocks = srcCols / c0;
    for (uint32_t j = 0; j < srcBlocks; ++j) {
        AscendC::DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(stripe.count); // 每行一个 32B 块
        cp.blockLen = 1;                                     // c0 元素恰 32B
        cp.srcStride = static_cast<uint16_t>(srcBlocks - 1); // 跳过本行其余源列块
        cp.dstStride = 0;                                    // NZ 块内行连续
        AscendC::DataCopy(l1[dstTile.ColBlock(dstColBlock0 + j) + stripe.base * c0], src[j * c0], cp);
    }
}

} // namespace vector
} // namespace gbc

// ===========================================================================
// VF 函数 — 逐元素主链（__simd_vf__ + asc_vf_call，工作流硬约束）
// 两处均按 的代数形态：reset_before 乘 / Sub-Mul-Add 三步 blend。
// in-place 安全性：每个 repeat 内 load→compute→store 触及不相交元素段。
// ===========================================================================

// hr = hp ⊙ r（★ reset_before：r 先与 h_prev 逐元素相乘再进候选 GEMM）
template <typename T>
__simd_vf__ inline void GruBlockCellResetMulVF(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr,
                                               uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg0;
    AscendC::Reg::RegTensor<T> srcReg1;
    AscendC::Reg::RegTensor<T> dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - static_cast<uint32_t>(i) * oneRepeatSize; // UpdateMask 收非 const 引用
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(srcReg0, src0Addr, aReg);
        AscendC::Reg::LoadAlign(srcReg1, src1Addr, aReg);
        AscendC::Reg::Mul(dstReg, srcReg0, srcReg1, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// h = c + u·(hp − c)（Sub/Mul/Add 三步形态，避免显式构造 1−u；hAddr==cAddr 时
// in-place：c 的载入先于同段写回）
template <typename T>
__simd_vf__ inline void GruBlockCellBlendVF(__ubuf__ T* hAddr, __ubuf__ T* cAddr, __ubuf__ T* uAddr, __ubuf__ T* hpAddr,
                                            uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> cReg;
    AscendC::Reg::RegTensor<T> uReg;
    AscendC::Reg::RegTensor<T> hpReg;
    AscendC::Reg::RegTensor<T> tReg;
    AscendC::Reg::RegTensor<T> hReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - static_cast<uint32_t>(i) * oneRepeatSize; // UpdateMask 收非 const 引用
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(hpReg, hpAddr, aReg);
        AscendC::Reg::LoadAlign(cReg, cAddr, aReg);
        AscendC::Reg::LoadAlign(uReg, uAddr, aReg);
        AscendC::Reg::Sub(tReg, hpReg, cReg, mask); // hp − c
        AscendC::Reg::Mul(tReg, uReg, tReg, mask);  // u·(hp − c)
        AscendC::Reg::Add(hReg, cReg, tReg, mask);  // c + u·(hp − c)
        AscendC::Reg::StoreAlign(hAddr, hReg, aReg, mask);
    }
}

// ===========================================================================

#endif // GRU_BLOCK_CELL_VECTOR_H
