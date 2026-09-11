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
 * \file single_layer_lstm_layout.h
 * \brief The persistent forward recurrence's on-chip layout, and the row split that feeds it.
 *
 * Split out of single_layer_lstm_loop_impl.h so op_host -- compiled by g++ -- can construct the same layout the
 * kernel will use and REFUSE a shape that does not fit, instead of launching a kernel that
 * overflows a buffer on chip. Only onchip_budget.h is needed for that, and it carries no AscendC
 * dependency.
 *
 * The `fits` decision must read THIS layout, never a re-derivation of it. Two copies of a capacity
 * formula drifting apart is a silent on-chip overflow, the one failure mode that produces no error
 * message anywhere.
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_LAYOUT_H
#define OPS_RNN_SINGLE_LAYER_LSTM_LAYOUT_H

#include "onchip_budget.h"

/* 命名空间用算子全名。它们原先叫 ch / vh / sh (cube / vector / sync helper)、fwd、proj --
 * 按范式取的短名, 读起来顺, 但摆在顶层是抢地盘: 同名的 fwd::Layout 在另一份 RNN 实现里也
 * 存在过, 两者一旦被同一次编译收进来就是 struct 重定义, 而报错只会说 "redefinition of
 * struct fwd::Layout", 不会告诉你是哪两个算子撞了。仓内的同类都用全名 (LstmGradRegbase、
 * ThnnFusedLstmCellNS), 这里照办。 */
namespace SingleLayerLstmFwd {

/* The Fixpipe M split is always on: the kernel entry declares KERNEL_TYPE_MIX_AIC_1_2 and the
 * kernel CMake asserts AIC:AIV == 2, so both AIVs of a cluster must receive a half. Turning this
 * off would leave the second AIV idle for the whole sweep -- the silent half of the 1_1 / 1_2
 * mismatch, which shows up as "the fusion bought nothing" rather than as an error. */
constexpr bool SPLIT = true;
constexpr uint32_t GATES = 4;
constexpr uint32_t C0F = SingleLayerLstmCube::C0_BYTES / sizeof(float); // 8 for fp32

/* Elements of fp32 in one vector repeat. Every UB plane below is padded to this granularity, not to
 * C0F, because SingleLayerLstmVec::TanhVec's Compares call is contractually a whole number of repeats and it reads
 * and writes over the rounded length. Padding costs 16 planes x at most 63 floats. */
constexpr uint32_t VEC_REPEAT_ELEMS = 256U / sizeof(float);

/* ---------------------------------------------------------------------------------------------
 * THE OPERATOR'S DTYPE REACHES THE CUBE IN PHASE A ONLY.
 *
 * x and w[0:I] go to phase A's cube at the caller's width (fp32, fp16 or bf16) and the cube
 * accumulates into an fp32 L0C, so widening them on the way in would cost traffic and buy nothing:
 * an fp16 -> fp32 conversion is exact, and the products and the accumulation are fp32 either way.
 *
 * PHASE B IS FP32 UNCONDITIONALLY, AND THAT IS THE POINT OF THIS VARIANT. Mmad's A and B operands
 * must share a width, so the width of W_hh^T is the width h_{t-1} is fed back at. Keeping both at
 * fp32 keeps the recurrence state exact across all T steps instead of rounding it once per step,
 * which is what an operand-width-follows-dtype kernel would do. The price is that a narrow W_hh^T
 * has to be widened once per launch before the recurrence starts -- see `wraw` / `wcvt` below --
 * and that phase B's L0B ceiling on H stays where fp32 puts it (128) instead of rising to 176.
 *
 * `inBytes` is the caller's element width in BYTES rather than a type, because op_host builds this
 * same Layout under g++ and cannot name `half` or `bfloat16_t`.
 * ------------------------------------------------------------------------------------------- */

/* UB the W_hh^T widening may hold. It is a CAP, not an allocation: the staging is read in row
 * chunks and this only decides how many rows a chunk carries. Bigger means fewer chunks and more
 * UB; the staging overlaps the recurrence planes, so a value at or below the recurrence's own
 * footprint costs nothing at all. */
constexpr uint32_t WIDEN_STAGE_CAP = 64U * 1024;

/* Rows of the fused [H, 4H] hidden weight one widening chunk carries. All four gates at once:
 * those rows are CONTIGUOUS in GM, so one flat read covers the whole slab and no strided narrow
 * copy is needed -- which is why the narrow dtypes leave hidden_size's multiple-of-8 rule alone
 * rather than raising it to the narrow fractal width of 16.
 * Returns 0 at fp32, where there is nothing to widen. */
CH_BOTH uint32_t PickWidenRows(uint32_t hid, uint32_t inBytes)
{
    if (hid == 0 || inBytes == sizeof(float)) {
        return 0;
    }
    const uint32_t perRow = GATES * hid * (static_cast<uint32_t>(sizeof(float)) + inBytes);
    uint32_t rows = (perRow == 0) ? 1 : (WIDEN_STAGE_CAP / perRow);
    if (rows == 0) {
        rows = 1; // one row always goes, however wide: correctness before chunk count
    }
    return (rows > hid) ? hid : rows;
}

/* Rows per cluster: the largest divisor of B that keeps the cluster count at or below `maxBlocks`
 * and leaves at least 2 rows (one per AIV under the M split). Exact division on purpose -- see
 * Layout. */
CH_BOTH uint32_t PickRowsPerBlock(uint32_t b, uint32_t maxBlocks)
{
    if (b < 2) {
        return b;
    }
    uint32_t hi = (b / 2 < maxBlocks) ? (b / 2) : maxBlocks;
    for (uint32_t nb = hi; nb >= 1; --nb) {
        if (b % nb == 0) {
            return b / nb;
        }
    }
    return b;
}

/* ---------------------------------------------------------------------------------------------
 * Layout. Both cores construct this from the same scalars, which is how they agree on every address
 * without exchanging any.
 * ------------------------------------------------------------------------------------------- */
struct Layout {
    uint32_t b, hid, steps;
    uint32_t mAll;           // FULL batch -- the GM row stride. Distinct from `m` on purpose.
    uint32_t m, k, n;        // the per-gate GEMM as ONE CLUSTER sees it: [mBlk, H] x [H, H]
    uint32_t rowsMax, plane; // per-AIV allocation
    uint32_t aElems, bElems, cElems;
    uint32_t bOff[GATES], cOff[GATES], l1Bytes;
    uint32_t cub[GATES];
    uint32_t gi, gf, gg, go, cc, hh, co, t1, t2, t3, t4, msk, ubBytes;
    /* Narrow staging for the outputs, held at the CALLER's width. Every output is computed in fp32
     * and narrowed on the way to GM, so these two carry a Cast result and nothing else. At
     * inBytes == 4 they are never touched. `nzero` is a separate plane rather than a re-Cast of
     * `nbuf` because the zero tail is written on the SAME timesteps as live data on other rows. */
    uint32_t inBytes, nbuf, nzero;
    /* W_hh^T widening staging: `wraw` takes the narrow slab from GM, `wcvt` the fp32 image the
     * feedback then lays into L1. Both are zero-sized at fp32. */
    uint32_t wRows, wStageElems, wraw, wcvt;
    /* Element count of the uint8 mask plane, SEPARATE from `plane`. A LocalTensor's byte length must
     * be a whole number of 32-byte blocks, and a uint8 tensor of `plane` elements is `plane` BYTES --
     * so at plane = 8 (hidden_size 8 with one row per AIV) it is 8 bytes and the tensor cannot be
     * constructed at all. The fp32 planes are safe for free: hidden_size is a multiple of 8, so
     * plane * 4 is always a multiple of 32. Only the byte-wide one needs rounding up. */
    uint32_t mskElems;

    /* `mBlk` is the rows ONE CLUSTER owns, and every on-chip extent below is built from it, not
     * from the batch. A blockDim of 1 was measured at 666 us against the 268 us of per-step
     * launches it replaced, because it used 1 of 36 clusters. Removing launches does not pay if it
     * also removes the machine.
     * mBlk MUST divide the batch exactly: a ragged tail would make SplitA's srcStride differ
     * between the full blocks and the last one. op_host picks a divisor instead. */
    CH_BOTH Layout(uint32_t bIn, uint32_t hIn, uint32_t tIn, uint32_t mBlk,
                   uint32_t inBytesIn = static_cast<uint32_t>(sizeof(float)))
        : b(bIn),
          hid(hIn),
          steps(tIn),
          mAll(bIn),
          m(mBlk),
          k(hIn),
          n(hIn),
          rowsMax(SPLIT ? SingleLayerLstmCube::CeilDiv(mBlk, 2) : mBlk),
          /* The ALLOCATION width of one UB plane, padded to a vector repeat. The logical width the
           * kernel actually computes over is `stripe.count * hid`, which is at most
           * `rowsMax * hid` -- `plane` is only ever a size, never a stride, so padding it is free of
           * addressing consequences. */
          plane(SingleLayerLstmCube::CeilAlign((SPLIT ? SingleLayerLstmCube::CeilDiv(mBlk, 2) : mBlk) * hIn, VEC_REPEAT_ELEMS))
    {
        aElems = SingleLayerLstmCube::CeilDiv(hid, C0F) * SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * C0F; // [m, H]
        bElems = SingleLayerLstmCube::CeilDiv(n, C0F) * SingleLayerLstmCube::CeilAlign(hid, SingleLayerLstmCube::CUBE_BLOCK) * C0F; // [H, H] per gate
        cElems = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * SingleLayerLstmCube::CeilAlign(n, SingleLayerLstmCube::CUBE_BLOCK);

        SingleLayerLstmCube::Bump l1;
        l1.TakeT<float>(aElems); // the shared A tile, h_{t-1}, at offset 0
        for (uint32_t g = 0; g < GATES; ++g) {
            bOff[g] = l1.TakeT<float>(bElems); // W_hh^T, gate by gate, resident
        }
        l1Bytes = l1.cur;

        /* Four L0C tiles rather than one [m, 4H]: writing gate g at a column offset inside a single
         * NZ accumulator would depend on L0C's internal blocking, and four separate tiles have the
         * SAME shape as the call lstm_grad already uses. */
        SingleLayerLstmCube::Bump l0c;
        for (uint32_t g = 0; g < GATES; ++g) {
            cOff[g] = l0c.TakeT<float>(cElems);
        }

        SingleLayerLstmCube::Bump ub;
        for (uint32_t g = 0; g < GATES; ++g) {
            cub[g] = ub.TakeT<float>(plane); // drain destinations, one per gate
        }
        gi = ub.TakeT<float>(plane);
        gf = ub.TakeT<float>(plane);
        gg = ub.TakeT<float>(plane);
        go = ub.TakeT<float>(plane);
        cc = ub.TakeT<float>(plane); // carried across the whole sweep
        hh = ub.TakeT<float>(plane); // ditto -- neither ever leaves UB
        /* tanh(c_t). A REAL plane rather than an alias of the dead `t4`: the bump allocator exists
         * to make silent aliasing unrepresentable, and 1 plane of 15 is not worth giving that up. */
        co = ub.TakeT<float>(plane);
        t1 = ub.TakeT<float>(plane);
        t2 = ub.TakeT<float>(plane);
        t3 = ub.TakeT<float>(plane);
        t4 = ub.TakeT<float>(plane);
        /* `Compares` writes one BIT per element, i.e. ceil(plane/8) bytes, so rounding the element
         * count up to a 32-byte block is pure headroom rather than a change of meaning. */
        mskElems = SingleLayerLstmCube::CeilAlign(plane, SingleLayerLstmCube::C0_BYTES);
        msk = ub.TakeT<uint8_t>(mskElems);
        inBytes = inBytesIn;
        nbuf = ub.TakeT<uint8_t>(plane * inBytes);
        nzero = ub.TakeT<uint8_t>(plane * inBytes);
        const uint32_t recurBytes = ub.cur;

        /* THE WIDENING STAGING STARTS AT UB OFFSET 0 AND OVERLAPS THE RECURRENCE PLANES ON PURPOSE.
         * It is finished before hh / cc are seeded and never read again, exactly as phase A's L1
         * tiles are dead before phase B loads W_hh^T -- so the budget is the MAX of the two, not
         * their sum. Summing them would refuse shapes that in fact run. SingleLayerLstmProj::Layout
         * already starts its own UB bump at 0 against these same planes for the same reason.
         *
         * The overlap is safe only because of that ordering, so it is written as a SECOND bump
         * rather than as two offsets into the first: a plane taken from `ub` here would be live at
         * the same time as the recurrence's, and the allocator exists to keep that distinction
         * visible. */
        wRows = PickWidenRows(hid, inBytes);
        wStageElems = wRows * GATES * hid;
        SingleLayerLstmCube::Bump st;
        wraw = st.TakeT<uint8_t>(wStageElems * inBytes);
        wcvt = st.TakeT<float>(wStageElems);
        const uint32_t stageBytes = (wRows == 0) ? 0 : st.cur;

        ubBytes = (recurBytes > stageBytes) ? recurBytes : stageBytes;
    }
};

} // namespace SingleLayerLstmFwd

#endif // OPS_RNN_SINGLE_LAYER_LSTM_LAYOUT_H
