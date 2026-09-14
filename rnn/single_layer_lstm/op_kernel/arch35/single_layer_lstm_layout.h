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
 * and that phase B's K blocking has to cut a 4-byte operand rather than a 2-byte one, so it reaches
 * the same H in twice as many blocks. It is no longer a CEILING on H: it was one (128 at fp32, 176
 * at fp16) only while a whole [H, H] tile had to fit L0B at once. See PickKChunk below.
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

/* Rows per cluster: an UPPER BOUND, ceil(B / clusters), where the cluster count is at most
 * `maxBlocks` and leaves at least 2 rows per cluster (one per AIV under the M split). The LAST
 * cluster may own fewer -- see RowsOfBlock.
 *
 * IT USED TO REQUIRE EXACT DIVISION, AND THAT IS WHAT THIS REPLACES. Taking the largest divisor of B
 * bounded by maxBlocks degenerates the moment B has none in [2, maxBlocks]: 163, 635, 799, 914, 1009
 * and every prime fall through to nb == 1, so ONE cluster owns the whole batch. B = 4097 = 17 * 241
 * is the shape that forced the change -- with all 4097 rows on one cluster, no stripe narrow enough
 * to fit the epilogue's planes also leaves the cube a legal M, and the shape was refused for an
 * ownership decision that knows nothing about capacity.
 *
 * A SHORT LAST BLOCK IS SELF-CONSISTENT, NOT A SPECIAL CASE, and that is the whole argument for
 * ceiling division being safe here. Each cluster derives its own row count from its own base
 * (RowsOfBlock) and every extent it builds is derived from THAT, so no cluster reads or writes a row
 * another cluster owns; the recurrence is per-row independent, so there is nothing to reconcile
 * between them. The cross-core flags are per-cluster, so two clusters running a different number of
 * stripe passes is not a protocol difference either.
 *
 * IT NEVER HANDS BACK MORE ROWS THAN THE DIVISOR RULE DID. At every B where the old rule found a
 * divisor it found the one at nb = min(B/2, maxBlocks), and ceil(B / nb) is that same quotient; at
 * every other B the old rule fell to a SMALLER nb and therefore a LARGER block. So this can only
 * shrink a cluster's footprint, never grow it. */
CH_BOTH uint32_t PickRowsPerBlock(uint32_t b, uint32_t maxBlocks)
{
    if (b < 2 || maxBlocks == 0) {
        return b;
    }
    uint32_t nb = (b / 2 < maxBlocks) ? (b / 2) : maxBlocks;
    if (nb == 0) {
        nb = 1;
    }
    return SingleLayerLstmCube::CeilDiv(b, nb);
}

/* Rows the cluster starting at `blockBase` actually owns -- `mBlk` everywhere but the last one.
 *
 * EVERY DOWNSTREAM USE OF mBlk MUST BE THIS VALUE, NOT THE TILING FIELD. The kernel's only guard
 * used to be `blockBase >= B`, which was sound while mBlk divided B exactly; under ceiling division
 * the last cluster's nominal block runs PAST the batch, and a stripe loop sized by the nominal value
 * would read x and write hAll / cAll / the outputs for rows that do not exist. */
CH_BOTH uint32_t RowsOfBlock(uint32_t b, uint32_t mBlk, uint32_t blockBase)
{
    const uint32_t left = (b > blockBase) ? (b - blockBase) : 0;
    return (left < mBlk) ? left : mBlk;
}

/* ---------------------------------------------------------------------------------------------
 * THE STRIPE: how many of the cluster's rows are on chip AT ONCE.
 *
 * The recurrence is per-row independent, so a cluster may run its rows in several passes: finish
 * all T steps for rows [0, mStripe), then the next mStripe rows, and so on. W_hh^T stays resident in
 * L1 across all of them (it does not depend on the row), igates is already in the GM workspace, and
 * h / c are re-seeded from init_h / init_c at the head of each stripe. Nothing is recomputed except
 * the seeding.
 *
 * THE LAST STRIPE MAY BE SHORT, AND EVERY ON-CHIP EXTENT STAYS SIZED FOR THE FULL ONE. mStripe is
 * chosen for what fits, and mBlk (a divisor of the batch) need not be divisible by it -- at mBlk =
 * 1009 nothing but 1 and 1009 is. So the tail stripe carries fewer rows through the SAME layout: the
 * cube computes the full mStripe every pass, and only the vector half's row count shrinks. That
 * ordering matters and is not a saving thrown away: Mmad's L0A geometry follows the `m` it is given,
 * so a short Mmad against a tile laid out by SplitA for the full mStripe would stride wrong and
 * return wrong numbers with no diagnostic. The pad rows read the PREVIOUS stripe's h, which is
 * finite and whose product is simply never drained to GM.
 * ------------------------------------------------------------------------------------------- */
CH_BOTH uint32_t StripeRows(uint32_t mBlk, uint32_t mStripe, uint32_t si)
{
    const uint32_t base = si * mStripe;
    if (base >= mBlk) {
        return 0;
    }
    const uint32_t left = mBlk - base;
    return (left < mStripe) ? left : mStripe;
}

CH_BOTH uint32_t NumStripes(uint32_t mBlk, uint32_t mStripe)
{
    return (mStripe == 0) ? 0 : SingleLayerLstmCube::CeilDiv(mBlk, mStripe);
}

/* ---------------------------------------------------------------------------------------------
 * THE HIDDEN AXIS, CUT THE SAME WAY THE ROW AXIS IS.
 *
 * These two are StripeRows / NumStripes for the N axis, and they are deliberately the same shape:
 * the last chunk may be SHORT, every on-chip extent stays sized for the full `nWide`, and only the
 * count the kernel computes over shrinks. Both halves of the cluster derive the round count from
 * NumNChunks at the same call site, so the cube and the AIVs cannot disagree about how many rounds
 * the barrier has -- a disagreement there is a DEADLOCK, not a wrong number.
 *
 * AT nWide == hid BOTH ARE THE IDENTITY: NumNChunks returns 1 and ChunkWidth returns hid, so a
 * shape that does not need the block runs the single-pass code it always ran.
 * ------------------------------------------------------------------------------------------- */
CH_BOTH uint32_t NumNChunks(uint32_t hid, uint32_t nWide)
{
    return (nWide == 0) ? 0 : SingleLayerLstmCube::CeilDiv(hid, nWide);
}

CH_BOTH uint32_t ChunkWidth(uint32_t hid, uint32_t nWide, uint32_t ni)
{
    const uint32_t base = ni * nWide;
    if (base >= hid) {
        return 0;
    }
    const uint32_t left = hid - base;
    return (left < nWide) ? left : nWide;
}

/* ---------------------------------------------------------------------------------------------
 * THE K BLOCK OF PHASE B, AND WHY IT IS THE SAME DECISION PHASE A ALREADY MAKES.
 *
 * Phase B's GEMM is h[m, H] x W_hh^T[H, H] per gate, so H is its K axis. Both operands are cut by
 * it and BOTH have to be cut, which is the asymmetry this pair of functions removes: phase A has
 * blocked K since it was written (SingleLayerLstmBudget::PickProjTiling's `kChunk`, whose comment
 * says it is not optional), while phase B fed the cube one whole [H, H] fp32 tile and was therefore
 * capped at L0B's 64 KB -- H <= 128, exactly. That ceiling was an artefact of the implementation,
 * not of the hardware: L0B holds a SLICE, and the L1 tile it is cut from stays whole and resident.
 *
 * Cutting only W_hh^T would leave the ceiling in place one buffer further on. h[m, H] is the A
 * operand and H is its K axis too, so an unsliced L0A binds H <= CAP_L0A / (4 * CeilAlign(m, 16));
 * at the friendliest legal stripe (m = 2, so CeilAlign = 16) that is still H <= 1024. Slicing A
 * costs one extra argument on a call that is already in the loop, so both are sliced here.
 *
 * THE FIRST CANDIDATE IS H ITSELF, AND THAT IS WHAT MAKES THIS INERT. A shape whose whole tile fits
 * takes kChunk == H, kBlocks == 1, one Mmad -- the exact instruction stream and therefore the exact
 * fp32 accumulation order it had before K was blocked. Only a shape that was REFUSED before can see
 * more than one block, so no accepted row's numbers can move.
 *
 * BELOW H, THE CANDIDATES ARE MULTIPLES OF CUBE_BLOCK AND NEED NOT DIVIDE H. The load unit on the B
 * side is one 512-byte fractal = 16 rows (SingleLayerLstmCube::SplitBK), so a block boundary that is
 * not a multiple of 16 is not addressable; a short LAST block, on the other hand, costs nothing --
 * Mmad's `k` is honoured exactly and pad lanes do not contribute (the K tail note in cube_helper.h),
 * which is the same licence the H % 16 == 8 shapes already run on.
 * ------------------------------------------------------------------------------------------- */

/* L0A elements one k slice of the [m, H] A tile occupies. SplitA issues CeilDiv(kc, C0F) column
 * blocks, each CeilAlign(m, CUBE_BLOCK) * C0F elements. */
CH_BOTH uint32_t L0aSliceElems(uint32_t m, uint32_t kc)
{
    return SingleLayerLstmCube::CeilDiv(kc, C0F) * SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) *
           C0F;
}

/* L0B elements one k slice of a [H, n] B tile occupies -- and note BOTH extents round to
 * CUBE_BLOCK, not to C0F. The destination is ZN and the transpose emits CeilDiv(n, 16) whole 16x16
 * blocks per k fractal, so at n % 16 == 8 (H = 136, 216, ...) it writes 8 columns MORE than the
 * logical width. Counting those columns at C0F instead -- which is what the resident L1 tile's own
 * extent correctly uses, since Nd2Nz does round to C0F -- under-counts L0B, and an under-counted
 * L0B is an overflow with no diagnostic. It never bit while H <= 128 was the ceiling, because a
 * whole tile at H = 136 is over budget under either formula. */
CH_BOTH uint32_t L0bSliceElems(uint32_t n, uint32_t kc)
{
    return SingleLayerLstmCube::CeilAlign(kc, SingleLayerLstmCube::CUBE_BLOCK) *
           SingleLayerLstmCube::CeilAlign(n, SingleLayerLstmCube::CUBE_BLOCK);
}

/* Largest K block of phase B that fits BOTH L0A and L0B at this stripe width and this N block.
 * Returns the smallest candidate when none fits, so that the Layout built from it fails its own
 * capacity check and the shape is REFUSED -- rather than returning 0 and then dividing by it.
 *
 * `nWide` IS THE N EXTENT OF THE L0B SLICE, and at nWide == hid every line below is the function
 * that was here. Only a shape whose whole gate is too wide for L0B at the NARROWEST k block ever
 * passes anything else -- see SingleLayerLstmBudget::PickCubeNWide. */
CH_BOTH uint32_t PickKChunk(uint32_t hid, uint32_t m, uint32_t nWide)
{
    constexpr uint32_t FSZ = static_cast<uint32_t>(sizeof(float));
    /* hid == 0 is refused upstream, but Layout stays CONSTRUCTIBLE at every input the way it always
     * was -- and `kBlocks` divides by this. Returning 0 here would turn a refusal into a trap. */
    if (hid == 0) {
        return 1;
    }
    if (L0aSliceElems(m, hid) * FSZ <= SingleLayerLstmCube::CAP_L0A &&
        L0bSliceElems(nWide, hid) * FSZ <= SingleLayerLstmCube::CAP_L0B) {
        return hid; // the whole K axis: one Mmad, exactly as before K was blocked at all
    }
    uint32_t last = hid;
    /* Strictly below hid, so a hid that is already a multiple of CUBE_BLOCK is not offered twice. */
    for (uint32_t kc = ((hid - 1) / SingleLayerLstmCube::CUBE_BLOCK) * SingleLayerLstmCube::CUBE_BLOCK;
         kc >= SingleLayerLstmCube::CUBE_BLOCK; kc -= SingleLayerLstmCube::CUBE_BLOCK) {
        last = kc;
        if (L0aSliceElems(m, kc) * FSZ <= SingleLayerLstmCube::CAP_L0A &&
            L0bSliceElems(nWide, kc) * FSZ <= SingleLayerLstmCube::CAP_L0B) {
            return kc;
        }
    }
    return last;
}

/* ---------------------------------------------------------------------------------------------
 * Layout. Both cores construct this from the same scalars, which is how they agree on every address
 * without exchanging any.
 * ------------------------------------------------------------------------------------------- */
struct Layout {
    uint32_t b, hid, steps;
    uint32_t mAll;           // FULL batch -- the GM row stride. Distinct from `m` on purpose.
    uint32_t m, k, n;        // the per-gate GEMM as ONE STRIPE sees it: [mStripe, H] x [H, H]
    /* ------------------------------------------------------------------------------------------
     * THE EPILOGUE'S N BLOCK: how many COLUMNS of a gate one pass of the elementwise epilogue holds.
     *
     * It is `hid` for every shape that ran before this field existed, and that is what makes it
     * inert: `plane` below is the only extent it moves, and at nWide == hid the expression is
     * character-for-character the one that was there. A shape only sees nWide < hid when hid itself
     * exceeds what one pass can hold -- see SingleLayerLstmBudget::PickFusedNWide, which is the one
     * place the value is chosen.
     *
     * WHY THE EPILOGUE CAN BE CUT THIS WAY AT ALL. The LSTM cell update is ELEMENTWISE in the hidden
     * index: c_t[r, j] = f[r, j]*c_{t-1}[r, j] + i[r, j]*g[r, j] and h_t[r, j] = o[r, j]*tanh(c_t[r, j]).
     * Column j of the answer reads column j of the four gates and nothing else, so a pass over a
     * COLUMN RANGE of the gates produces exactly the same bits as the same columns of a full-width
     * pass. Cutting the ROW axis is what would need a different argument; cutting this one needs
     * none beyond the recurrence in TIME, which is why this is only reached at T == 1 today.
     *
     * THE TAIL CHUNK MAY BE SHORT, and every extent here is allocated for the FULL nWide -- the same
     * arrangement StripeRows makes on the row axis. A short chunk uses a prefix of each plane.
     * ---------------------------------------------------------------------------------------- */
    uint32_t nWide;
    /* ------------------------------------------------------------------------------------------
     * THE RECURRENCE'S CUBE PASS WIDTH -- columns of ONE gate one Mmad, and one L0C tile, covers in
     * phase B. A SECOND AXIS FROM `nWide`, and they are deliberately not the same number.
     *
     * `nWide` cuts the EPILOGUE, which is why the persistent path can never use it: c and h live in
     * UB across the whole sweep, so their planes have to be the full hidden width whatever the cube
     * is doing. `nRec` cuts the CUBE, whose four ceilings at phase B are the [kChunk, N] L0B slice
     * and the four [m, N] L0C tiles -- both of which bind at hidden_size 1032 (66560 against L0B's
     * 65536, and 266240 against L0C's 262144) however far the row stripe retreats, because neither
     * has an m in it that matters. One `nRec` lifts both.
     *
     * THE HANDSHAKE DOES NOT MOVE, AND THAT IS THE POINT. All `recChunks` chunks are computed and
     * drained INSIDE one CubeWaitVec / CubeSignalVec pair -- one round per timestep, exactly as
     * before -- into `recChunks` separate compact regions of each gate's drain area, which the
     * vector half then gathers into its full-width gate plane. So h_t still reaches L1 once per
     * timestep, strictly after the only round of that step: the A tile the cube reads is constant
     * for the whole step, and the "SplitA re-reads L1 while the vector half has already written part
     * of h_t back into it" window that a per-chunk handshake opens does not exist here.
     *
     * AT nRec == hid EVERY EXPRESSION BELOW IS THE ONE THAT WAS HERE: recChunks is 1, `cubElems`
     * collapses to `plane`, and the cube runs its single full-width pass. ---------------------- */
    uint32_t nRec, recChunks;
    uint32_t rowsMax, plane; // per-AIV allocation
    /* Elements of ONE gate's drain area -- `plane` unless the recurrence is N-blocked, in which case
     * it holds all `recChunks` chunks side by side, chunk ni at `ni * rowsMax * nRec`. */
    uint32_t cubElems;
    /* aElems / bElems are the L1 tiles. The L0 operands are one K SLICE of each, and those are the
     * extents the 64 KB caps bind. Keeping the two pairs apart is the whole content of the K
     * blocking: it is a slice, not a smaller tile.
     *
     * `bElems` IS NO LONGER ALWAYS THE WHOLE [H, H] WEIGHT -- see `stream` below. It is what the L1
     * tile at bOff[g] HOLDS, which is the whole gate when the weight is resident and one k block of
     * it when it is streamed. Everything that addresses that tile reads bElems and `bTileK`, so the
     * two arrangements differ in one load and in nothing else. */
    uint32_t aElems, bElems, cElems;
    /* 1 when W_hh^T is NOT resident in L1: each k block of each gate is re-read from GM every
     * timestep, and `bElems` holds one block rather than a whole gate. See the note above Layout. */
    uint32_t stream;
    /* Rows of the L1 weight tile -- `hid` when resident, `kChunk` when streamed. It is the PARENT
     * extent SplitBK derives its column-block stride from, so it is carried rather than re-derived:
     * passing the slice's own height there steps by the slice and reads another column block. */
    uint32_t bTileK;
    uint32_t kChunk, kBlocks, aL0Elems, bL0Elems;
    uint32_t bOff[GATES], cOff[GATES], l1Bytes;
    uint32_t cub[GATES];
    uint32_t gi, gf, gg, go, cc, hh, co, t1, t2, t3, t4, msk, ubBytes;
    /* THE EPILOGUE'S PLANES ALONE -- the fifteen fp32 ones, the mask and the two narrow staging
     * planes -- WITHOUT the W_hh^T widening buffer `ubBytes` also covers. The T == 1 fast path runs
     * this epilogue and does NOT widen W_hh^T (it feeds the cube narrow operands straight from GM,
     * see single_layer_lstm_fused_impl.h), so counting that buffer against it would refuse shapes on
     * a buffer they never allocate: at hidden_size 16384 and 2-byte operands the staging alone is
     * 384 KB against a 248 KB cap.
     *
     * READING THIS INSTEAD OF `ubBytes` CANNOT MOVE A SHAPE THAT ALREADY RUNS AT nWide == hid, and
     * that is arithmetic rather than a hope. The staging is at most one widening chunk, capped at
     * WIDEN_STAGE_CAP plus one row: wRows*4*hid*(4+inBytes) with wRows forced to 1 once a single row
     * is over the cap, i.e. at most 24*hid bytes at 2-byte operands. This figure is at least
     * 60*plane >= 60*hid over the same range. So 24*hid < 60*hid: whenever the staging is over the
     * 248 KB cap, THIS is over it too, and `max` and `epiBytes` refuse exactly the same shapes.
     * (Below hid = 1820 the staging cannot reach the cap at all -- it is bounded by
     * WIDEN_STAGE_CAP + 24*hid = 109 KB there.) */
    uint32_t epiBytes;
    /* Narrow staging for the outputs, held at the CALLER's width. Every output is computed in fp32
     * and narrowed on the way to GM, so these two carry a Cast result and nothing else. At
     * inBytes == 4 they are never touched. `nzero` is a separate plane rather than a re-Cast of
     * `nbuf` because the zero tail is written on the SAME timesteps as live data on other rows. */
    uint32_t inBytes, nbuf, nzero;
    /* W_hh^T widening staging: `wraw` takes the narrow slab from GM and `wcvt` holds the fp32 image
     * of it. Where that image is then written is the `stream` decision, not this pair's business --
     * into the resident L1 tiles, or back out to the GM workspace the streamed cube re-reads. Both
     * are zero-sized at fp32, where there is nothing to widen. */
    uint32_t wRows, wStageElems, wraw, wcvt;
    /* Element count of the uint8 mask plane, SEPARATE from `plane`. A LocalTensor's byte length must
     * be a whole number of 32-byte blocks, and a uint8 tensor of `plane` elements is `plane` BYTES --
     * so at plane = 8 (hidden_size 8 with one row per AIV) it is 8 bytes and the tensor cannot be
     * constructed at all. The fp32 planes are safe for free: hidden_size is a multiple of 8, so
     * plane * 4 is always a multiple of 32. Only the byte-wide one needs rounding up. */
    uint32_t mskElems;

    /* `mStripe` is the rows ONE CLUSTER HOLDS ON CHIP AT ONCE, and every on-chip extent below is
     * built from it -- not from the batch, and NOT from the rows the cluster owns. The two were the
     * same number until a batch with no small divisor (163, 799, 1009 ...) made one cluster own the
     * whole batch: the ownership is forced by PickRowsPerBlock, the footprint must not be.
     *
     * A blockDim of 1 was measured at 666 us against the 268 us of per-step launches it replaced,
     * because it used 1 of 36 clusters. Removing launches does not pay if it also removes the
     * machine -- which is why the ownership axis is still a divisor of the batch and only the
     * within-cluster pass count absorbs the remainder.
     *
     * mStripe does NOT have to divide the cluster's rows: see StripeRows for what the short tail
     * costs and why it is safe. What it does have to be is at least 2 whenever the cluster owns 2
     * or more, because Mmad's m == 1 silently returns garbage (SingleLayerLstmCube::MmadM). */
    CH_BOTH Layout(uint32_t bIn, uint32_t hIn, uint32_t tIn, uint32_t mStripe,
                   uint32_t inBytesIn = static_cast<uint32_t>(sizeof(float)), uint32_t nWideIn = 0,
                   uint32_t nRecIn = 0)
        : b(bIn),
          hid(hIn),
          steps(tIn),
          mAll(bIn),
          m(mStripe),
          k(hIn),
          n(hIn),
          /* 0 means "the whole hidden axis", which is what every caller that predates the N block
           * passes by omission. Clamped to hid so a caller cannot ask for a wider pass than exists. */
          nWide((nWideIn == 0 || nWideIn > hIn) ? hIn : nWideIn),
          rowsMax(SPLIT ? SingleLayerLstmCube::CeilDiv(mStripe, 2) : mStripe),
          /* The ALLOCATION width of one UB plane, padded to a vector repeat. The logical width the
           * kernel actually computes over is `stripe.count * ncNow`, which is at most
           * `rowsMax * nWide` -- `plane` is only ever a size, never a stride, so padding it is free
           * of addressing consequences. */
          plane(SingleLayerLstmCube::CeilAlign((SPLIT ? SingleLayerLstmCube::CeilDiv(mStripe, 2) : mStripe) *
                                                   ((nWideIn == 0 || nWideIn > hIn) ? hIn : nWideIn),
                                               VEC_REPEAT_ELEMS))
    {
        /* Clamped exactly as `nWide` is: 0 means "the whole hidden axis", which is what every caller
         * that does not block the recurrence passes by omission. */
        nRec = (nRecIn == 0 || nRecIn > hid) ? hid : nRecIn;
        recChunks = NumNChunks(hid, nRec);

        aElems = SingleLayerLstmCube::CeilDiv(hid, C0F) * SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * C0F; // [m, H]
        cElems = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * SingleLayerLstmCube::CeilAlign(nRec, SingleLayerLstmCube::CUBE_BLOCK);

        /* THE K BLOCK IS DERIVED HERE, NOT PASSED IN, and that is what keeps the host and the two
         * cores in step: all three build this Layout from the same five scalars, so none of them can
         * hold a different kChunk than the other two. It is deliberately NOT a TilingData field for
         * the same reason -- a field can be stale, a derivation cannot. (`nRec` IS a field, because
         * it is not derivable from these scalars alone: phase A has to agree with it, and phase A's
         * own ceilings -- the bias table and a narrow-dtype L0B -- are not visible here.) */
        kChunk = PickKChunk(hid, m, nRec);
        kBlocks = SingleLayerLstmCube::CeilDiv(hid, kChunk);
        aL0Elems = L0aSliceElems(m, kChunk);
        bL0Elems = L0bSliceElems(nRec, kChunk);

        /* -----------------------------------------------------------------------------------------
         * RESIDENT IF IT FITS, STREAMED IF IT DOES NOT -- AND THE CHOICE IS DERIVED, NOT PASSED IN,
         * for exactly the reason kChunk is: the host and both cores build this object from the same
         * scalars, so none of them can believe in a different arrangement than the other two.
         *
         * Four gates' [H, H] fp32 tiles are 16*H^2 bytes, which is what put hidden_size at 176
         * against L1's 512 KB. Above that the weight is re-read from GM one k block at a time, every
         * timestep: the tile at bOff[g] is then [kChunk, H] -- the SAME shape and the same load phase
         * A has always used for its own B operand -- and the recurrence is no longer persistent in
         * W_hh^T, only in h and c.
         *
         * IT IS A FALLBACK, NOT A POLICY, AND THAT IS WHAT KEEPS IT INERT ON EVERY SHAPE THAT ALREADY
         * RAN. The test below is the residency's own capacity test, so a shape whose weight fits
         * takes the resident arm verbatim -- same tiles, same single load hoisted out of the sweep,
         * same instruction stream. Only a shape that L1 CANNOT hold reaches the streamed arm, and
         * every one of those was refused outright before. The GM traffic it costs -- 16*H^2 bytes per
         * timestep per cluster -- is therefore never paid by a shape that had an alternative.
         *
         * WRITTEN AS A SUBTRACTION AND A DIVISION, NOT AS `aElems + GATES*bResident <= l1Floats`.
         * FusedEpilogueFits builds this object at hidden_size 16384 purely for its `ubBytes`, and
         * there GATES*bResident is 2^30 elements: the sum would overflow uint32 and an overflowed sum
         * compares SMALL, i.e. it would call the one shape that cannot possibly be resident resident.
         * --------------------------------------------------------------------------------------- */
        const uint32_t bResident = SingleLayerLstmCube::CeilDiv(n, C0F) * SingleLayerLstmCube::CeilAlign(hid, SingleLayerLstmCube::CUBE_BLOCK) * C0F;  // [H, H]
        /* [kChunk, nRec], NOT [kChunk, H]. The streamed tile is re-read from GM per k block anyway,
         * so it is re-read per (N block, k block) instead and holds only the block's columns -- which
         * costs no extra traffic (recChunks * nRec is hid, to the alignment) and lets SplitBK read
         * this tile from offset 0, exactly as it already does for the k axis on this arm. The
         * RESIDENT tile stays the whole gate, and there the N block is a column-block offset into it. */
        const uint32_t bStreamed = SingleLayerLstmCube::CeilDiv(nRec, C0F) * SingleLayerLstmCube::CeilAlign(kChunk, SingleLayerLstmCube::CUBE_BLOCK) * C0F;
        constexpr uint32_t L1_FLOATS = SingleLayerLstmCube::CAP_L1 / sizeof(float);
        const bool resident = (aElems <= L1_FLOATS) && (bResident <= (L1_FLOATS - aElems) / GATES);
        stream = resident ? 0U : 1U;
        bTileK = resident ? hid : kChunk;
        bElems = resident ? bResident : bStreamed;

        SingleLayerLstmCube::Bump l1;
        l1.TakeT<float>(aElems); // the shared A tile, h_{t-1}, at offset 0
        for (uint32_t g = 0; g < GATES; ++g) {
            bOff[g] = l1.TakeT<float>(bElems); // W_hh^T, gate by gate -- a whole gate, or one k block
        }
        l1Bytes = l1.cur;

        /* Four L0C tiles rather than one [m, 4H]: writing gate g at a column offset inside a single
         * NZ accumulator would depend on L0C's internal blocking, and four separate tiles have the
         * SAME shape as the call lstm_grad already uses. */
        SingleLayerLstmCube::Bump l0c;
        for (uint32_t g = 0; g < GATES; ++g) {
            cOff[g] = l0c.TakeT<float>(cElems);
        }

        /* THE DRAIN AREA HOLDS EVERY CHUNK THE CUBE PRODUCES BETWEEN TWO CONSECUTIVE VECTOR READS,
         * and that count is what the two paths differ in: the recurrence hands over all `recChunks`
         * of them in ONE round, while the fused path hands over one `nWide` chunk per round and the
         * vector half folds it immediately. Written as one expression so the two cannot drift.
         *
         * AT nRec == hid IT IS `plane`, TO THE BYTE -- one chunk of `nWide` columns, padded to a
         * vector repeat, which is the expression `plane` itself is. So no shape that ran before this
         * field existed sees a different UB offset for anything. */
        const uint32_t drainChunks = (nRec < hid) ? recChunks : 1U;
        const uint32_t drainWidth = (nRec < hid) ? nRec : nWide;
        cubElems = SingleLayerLstmCube::CeilAlign(drainChunks * rowsMax * drainWidth, VEC_REPEAT_ELEMS);

        SingleLayerLstmCube::Bump ub;
        for (uint32_t g = 0; g < GATES; ++g) {
            cub[g] = ub.TakeT<float>(cubElems); // drain destinations, one per gate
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
        epiBytes = recurBytes;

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
