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
 * \file onchip_budget.h
 * \brief dav_3510 on-chip capacities and the pure-scalar layout arithmetic built on them.
 *
 * WHY THIS IS A SEPARATE HEADER FROM cube_helper.h
 * -----------------------------------------------
 * op_host must compute the SAME buffer layout the kernel does, so it can refuse a shape before
 * launching rather than let the kernel overflow a buffer on chip -- the one failure mode with no
 * error message at all. But op_host is compiled by g++ while cube_helper.h includes
 * kernel_operator.h unconditionally, so a host that included cube_helper.h could not build. Two
 * copies of a capacity formula drifting apart IS that silent overflow, so the arithmetic lives
 * here instead: plain C++ with no AscendC dependency, includable by both.
 *
 * Nothing here may acquire an AscendC dependency. If something needs one, it belongs in
 * cube_helper.h instead.
 *
 * Shared by rnn/single_layer_lstm and rnn/lstm_grad. lstm_grad includes it through
 * ../../../single_layer_lstm/op_kernel/arch35/, the same cross-operator include rnn/dynamic_rnnv2 already uses
 * to reach rnn/dynamic_rnn -- one declaration, no second copy.
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_ONCHIP_BUDGET_H
#define OPS_RNN_SINGLE_LAYER_LSTM_ONCHIP_BUDGET_H

#include <cstdint>

/* 命名空间用算子全名。它们原先叫 ch / vh / sh (cube / vector / sync helper)、fwd、proj --
 * 按范式取的短名, 读起来顺, 但摆在顶层是抢地盘: 同名的 fwd::Layout 在另一份 RNN 实现里也
 * 存在过, 两者一旦被同一次编译收进来就是 struct 重定义, 而报错只会说 "redefinition of
 * struct fwd::Layout", 不会告诉你是哪两个算子撞了。仓内的同类都用全名 (LstmGradRegbase、
 * ThnnFusedLstmCellNS), 这里照办。 */
namespace SingleLayerLstmCube {

/* HOW ONE PIECE OF ARITHMETIC SERVES BOTH THE KERNEL AND THE HOST.
 *
 * A plain function is implicitly __host__ and cannot be called from a __global__ __aicore__ body
 * ("call to __host__ function from __global__ __aicore__ function"), while an __aicore__ function
 * is harmless to merely define during a host compile. The asymmetry is one-directional, so this
 * macro gives each compile the decoration it needs from a SINGLE definition. */
#ifdef __CCE_AICORE__
#define CH_BOTH __aicore__ inline
#else
#define CH_BOTH inline
#endif

constexpr uint32_t CUBE_BLOCK = 16; // the M-side fractal edge -- NOT type dependent
constexpr uint32_t C0_BYTES = 32;   // BYTES. AscendC also has a C0_SIZE = 16 in
                                    // matmul_tiling_base.h which is in ELEMENTS and assumes a
                                    // 2-byte type. Always annotate the unit.
constexpr uint32_t BT_ALIGN = 64;   // bias-table burst granularity

/* On-chip capacities for dav_3510, taken from the toolkit's own header rather than from memory:
 * $ASCEND_HOME_PATH/<arch>/include/pto/common/buffer_limits.hpp, PTO_NPU_ARCH_A5 branch.
 * L0C is 256KB on Ascend 950PR but only 128KB on Atlas A2/A3 -- this does not port backwards. */
constexpr uint32_t CAP_L1 = 512 * 1024;
constexpr uint32_t CAP_L0A = 64 * 1024;
constexpr uint32_t CAP_L0B = 64 * 1024;
constexpr uint32_t CAP_L0C = 256 * 1024;
constexpr uint32_t CAP_BT = 4 * 1024;
/* Per AIV, and there are two of them. UB has two figures in circulation and both are correct for
 * different purposes: the physical array is 256KB, the programmable budget is 248KB. Every budget
 * formula here uses 248 -- budgeting at 248 on 256KB hardware is safe, the reverse is not. */
constexpr uint32_t CAP_UB = 248 * 1024;

CH_BOTH uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

CH_BOTH uint32_t CeilAlign(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }

/* Bias-table footprint, in fp32 ELEMENTS. Its instruction's burst is 64-byte granular, so the L1
 * tile and the BT slot are both allocated at this rounded-up count while the SOURCE read stays
 * exactly n -- see the note at the CopyInFlat call in single_layer_lstm_proj_impl.h.
 *
 * IT LIVES HERE, NOT BESIDE THE BT PLUMBING IN cube_helper.h, for the reason at the top of this
 * file: SingleLayerLstmBudget::PickProjTiling has to count the same L1 bytes the kernel takes, and
 * op_host cannot include cube_helper.h. */
CH_BOTH uint32_t BtElems(uint32_t n)
{
    return CeilAlign(n * static_cast<uint32_t>(sizeof(float)), BT_ALIGN) / static_cast<uint32_t>(sizeof(float));
}

/* THE BIAS TABLE IS 4 KB AND IT HOLDS ONE GATE'S ROW, so hidden_size is bounded at
 * CAP_BT / 4 = 1024 -- for EVERY dtype, because the table takes fp32 and nothing else.
 *
 * MEASURED, after it faulted. The persistent path caps hidden_size near 176 on W_hh^T's L1
 * residency, so this bound sat below that one and was never reached; the T == 1 fast path removes
 * the residency, and at 2-byte operands its own extents then allow hidden_size up to 2048. Swept on
 * device: H = 1024 runs clean and H = 1032 -- the next legal value, and the first whose
 * BtElems(H) * 4 = 4160 exceeds 4096 -- raises 507015 with the exception reported on the AIV. The
 * boundary is exactly this arithmetic and it moved with nothing else: a stripe carrying 5120 bytes
 * per AIV at H = 640 runs clean, so it is the TABLE that is full, not a transfer that is too long.
 *
 * Raising it needs the N axis of the GEMM blocked, so that one pass computes at most 1024 columns
 * of a gate and loads only that slice of the bias. That is a different change. */
CH_BOTH bool BtFits(uint32_t n) { return BtElems(n) * static_cast<uint32_t>(sizeof(float)) <= CAP_BT; }

/* C0 in ELEMENTS for T. This is the one place the fractal's type dependence lives. */
template <typename T>
CH_BOTH constexpr uint32_t C0()
{
    return C0_BYTES / sizeof(T);
}

/* ---------------------------------------------------------------------------------------------
 * Bump -- runtime layout of one on-chip buffer.
 *
 * With runtime shapes the offsets must be computed, and an offset that is one plane short ALIASES
 * TWO BUFFERS SILENTLY. A bump allocator makes that unrepresentable, and its high-water mark `cur`
 * is exactly what the capacity check needs -- so the check reads the real layout instead of a
 * re-derivation of it.
 *
 * Every allocation is rounded up to 32 BYTES. The DataCopy family expresses lengths and strides in
 * 32-byte blocks, so a tensor that does not start on that boundary shifts by a whole block.
 * ------------------------------------------------------------------------------------------- */
struct Bump {
    uint32_t cur;

    CH_BOTH explicit Bump(uint32_t base = 0) : cur(base) {}

    CH_BOTH uint32_t Take(uint32_t bytes)
    {
        uint32_t o = cur;
        cur += CeilAlign(bytes, C0_BYTES);
        return o;
    }

    template <typename T>
    CH_BOTH uint32_t TakeT(uint32_t elems)
    {
        return Take(elems * static_cast<uint32_t>(sizeof(T)));
    }
};

} // namespace SingleLayerLstmCube

#endif // OPS_RNN_SINGLE_LAYER_LSTM_ONCHIP_BUDGET_H
