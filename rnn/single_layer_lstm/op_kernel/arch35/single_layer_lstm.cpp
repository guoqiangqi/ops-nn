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
 * \file single_layer_lstm.cpp
 * \brief Kernel entry for the SingleLayerLstm operator -- single layer, ONE launch, ascend950.
 *
 *   phase A   igates = x @ w[0:I] + b            single_layer_lstm_proj_impl.h
 *   ----      AIV <-> AIV barrier, through the cube
 *   phase B   the whole T-step recurrence        single_layer_lstm_loop_impl.h
 *   phase C   scatter into the eight outputs
 *
 * AT T == 1 PHASES A AND B ARE ONE GEMM AND ARE RUN AS ONE. h_1 depends only on h_0, which is an
 * input, so there is no recurrence to be persistent about: the host sets `fused` and the kernel
 * takes single_layer_lstm_fused_impl.h instead of the two phases above. Phase C is the SAME phase C
 * -- the fast path writes the same hAll / cAll / store workspace -- so the eight outputs and the
 * seq_length tail zeroing have exactly one implementation. Which shapes that opens is in
 * SingleLayerLstmBudget::PickFusedTiling.
 *
 * THREE DTYPES, ONE SOURCE, AND THE ARITHMETIC IS FP32 IN ALL THREE. `DTYPE_X` is injected by the
 * ops build, one binary per entry of config/ascend950/single_layer_lstm_binary.json, and it names
 * the width of x, w, init_h, init_c and the eight outputs. `b` is fp32 in every one of them. Phase
 * A takes that width into the cube, phase C narrows on the way out, and everything between is fp32;
 * single_layer_lstm_layout.h says why, and is the one place that says it.
 *
 * NO REGIST_MATMUL_OBJ. Every matmul here is hand-driven through the `SingleLayerLstmCube::` chain. A kernel that
 * carries the KFC framework deadlocks (RC=124) if it also drives a MatmulImpl by hand -- the cube
 * cannot be parked in a dispatch loop and executing a straight-line program at once -- and the
 * fused L0C->UB drain this whole design rests on requires the hand-driven form.
 *
 * The kernel CMake passes -DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2. They assert
 * AIC:AIV == 2, i.e. they are part of BEING a MIX 1:2 kernel, not a tuning knob. Without them the
 * L0C->UB drain silently no-ops AND the UB->L1 feedback degrades to a GM round trip plus a
 * cross-core message, and both read as "the fusion bought nothing" rather than as an error.
 */

/* SINGLE_LAYER_LSTM_ONLY_PHASE_A IS A BISECTION SWITCH, NOT A FEATURE. It drops phases B and C so that the input
 * projection can be scored on its own -- comparing only the final outputs cannot separate "the
 * projection is wrong" from "the recurrence consumed it wrongly". It gates BOTH the cube and vector
 * halves, which is not optional: the two sides exchange a fixed number of cross-core rounds per
 * phase, and dropping one side's phase alone leaves the other waiting forever.
 * With the switch on, `y` and the archive outputs are NOT written. Never define it in a build that
 * ships.
 * IT DOES NOT BISECT THE T == 1 FAST PATH, and cannot: that path's single GEMM IS both phases, so
 * there is no phase A to keep and no phase B to drop. Under the switch a fused tiling still runs the
 * GEMM and the epilogue and still skips phase C, which is the same observable the switch gives the
 * two-phase form. The one build that defines it -- tests/ut/op_kernel -- runs T = 2 shapes and sets
 * `fused` to 0 explicitly, so it never reaches this. tests/ut/op_kernel/CMakeLists.txt defines it because the CPU simulator faults inside its own
 * predicate-register model on the range-split tanh -- see the note in tests/ut/op_kernel/test_single_layer_lstm.cpp. */

#include "kernel_operator.h"
#include "single_layer_lstm_tiling_data.h"
#include "single_layer_lstm_loop_impl.h"
#include "single_layer_lstm_proj_impl.h"
#include "single_layer_lstm_fused_impl.h"

/* DTYPE_X IS INJECTED BY THE BUILD, ONE VALUE PER BINARY, and there is deliberately no fallback
 * definition here. A default would let a build that forgot to pass it compile silently as fp32 and
 * then return fp32 bytes through an fp16 tensor -- a shape-correct result whose every element is
 * wrong, which is the failure mode this whole operator's comments keep pointing at. Absent, it is a
 * compile error naming the identifier.
 *
 * The two builds that do not go through the ops packaging pass it themselves:
 * tests/ut/op_kernel/CMakeLists.txt and the direct-launch translation units under
 * tests/st/src/torch-vf-testkit/csrc/ops/lstm/op_kernel/. */
using SingleLayerLstmIn = DTYPE_X;

namespace {

/* ---------------------------------------------------------------------------------------------
 * PHASE C ON A COLUMN RANGE, AND THE ONE EDGE THAT HAD NO HELPER YET.
 *
 * Phase C's UB planes are SingleLayerLstmFwd::Layout's, so they are `rowsMax * nWide` wide, not
 * `rowsMax * hidden_size`. Everything it touches in GM is [.., H] or [.., 4H], so once the epilogue
 * is blocked on N this phase reads and writes a COLUMN RANGE of each: rows of `width` elements
 * `pitch` apart, gathered into a compact plane and scattered back out.
 *
 * THE OTHER EDGES ALREADY EXIST and are used verbatim -- SingleLayerLstmVec::NarrowRowsToGm for a
 * live plane and ::BroadcastRowToGm for the zero tail. Both take the NARROW side row by row and keep
 * their staging plane at offset 0, which is a hardware rule rather than a preference: a LocalTensor
 * handed to DataCopy must start on a 32-byte boundary, 32 bytes is 16 elements at fp16 and bf16, and
 * an N block only lands on a multiple of C0F (8). hidden_size 1032 at bf16 is the measured 507015 --
 * see the note in vec_helper.h. Only the fp32 GM -> UB read had no caller before this phase needed
 * one, so it is written here, beside its only caller, rather than added to a shared header.
 *
 * AT width == pitch EVERY ONE OF THEM COLLAPSES TO THE CONTIGUOUS CALL THAT WAS HERE. That is the
 * whole unblocked path, instruction for instruction: nWide == hid gives one chunk at the full width,
 * `width` is `hid` for the h / c planes whose pitch is `hid` too, and the gate planes take the
 * strided arm with exactly SingleLayerLstmFwd::LoadGatePlane's parameters. No shape that ran before
 * sees a different instruction. */
__aicore__ inline void RowsFromGm(const AscendC::LocalTensor<float>& dst, const AscendC::GlobalTensor<float>& gm,
                                  uint32_t rows, uint32_t width, uint32_t pitch)
{
    if (pitch == width) {
        AscendC::DataCopy(dst, gm, rows * width); // one contiguous run -- the unblocked case
        return;
    }
    /* The block-counted form is safe at fp32 for free: hidden_size, nWide and 4*hidden_size are all
     * multiples of C0F, which is 32 bytes exactly, so `width` and `pitch - width` are always whole
     * numbers of blocks. The NARROW directions get no such licence -- 32 bytes is 16 elements at
     * fp16, and hidden_size 1032 is not a multiple of 16 -- which is why their helpers go row by row
     * instead. That costs nothing where it is reached: an N-blocked shape leaves `rowsMax` at 1..3. */
    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = static_cast<uint16_t>(width * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = static_cast<uint16_t>((pitch - width) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.dstStride = 0;
    AscendC::DataCopy(dst, gm, cp);
}

/* Phase C. The archive planes out of the two packed buffers phase B produced.
 *
 * GATE ORDER. The store is laid out i, f, j, o -- ops-nn `gate_order` "ifjo", which is also the
 * column order of `w` and `b`. The OUTPUT tensors are named i, j, f, o, so store slot 1 goes to the
 * `f` output and slot 2 to the `j` output. The two orderings are column-wise identical, which is
 * exactly why getting this wrong stays well conditioned: the model still trains, on the wrong
 * gradient. That is why the mapping is written out as a table rather than as an index arithmetic.
 *
 * Each AIV reads back only rows IT wrote in phase B, so there is no cross-core read here and no
 * handshake is needed. That is a property of the row split, not an accident.
 */
template <typename TIn>
__aicore__ inline void ScatterPlanes(const SingleLayerLstmCube::RowStripe& stripe, uint32_t blockBase,
                                     AscendC::GlobalTensor<float> hAllGM, AscendC::GlobalTensor<float> cAllGM,
                                     AscendC::GlobalTensor<float> storeGM, AscendC::GlobalTensor<TIn> outY,
                                     AscendC::GlobalTensor<TIn> outH, AscendC::GlobalTensor<TIn> outC,
                                     AscendC::GlobalTensor<TIn> outI, AscendC::GlobalTensor<TIn> outJ,
                                     AscendC::GlobalTensor<TIn> outF, AscendC::GlobalTensor<TIn> outO,
                                     const SingleLayerLstmFwd::Layout& L, uint32_t seqLenMax)
{
    if (stripe.count == 0) {
        return;
    }
    AscendC::LocalTensor<float> buf(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<float> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<TIn> nbuf(AscendC::TPosition::VECCALC, L.nbuf, L.plane);
    AscendC::LocalTensor<TIn> nzbuf(AscendC::TPosition::VECCALC, L.nzero, L.plane);

    const uint32_t gRow = blockBase + stripe.base;
    /* THE ZERO ROW IS MADE ONCE, AT THE WIDEST ANY CHUNK CAN BE, and every chunk then writes a
     * PREFIX of it. `nWide` is that width by construction -- a short tail chunk is narrower, never
     * wider -- so one Duplicate covers all of them, and at nWide == hid this is the same call and
     * the same length it always was.
     *
     * It is narrowed once too, and then written on every dead timestep of every output: narrowing a
     * constant per write would be vector traffic for nothing, which is the whole reason
     * SingleLayerLstmVec::Narrowed hands back a tensor instead of doing the store itself. */
    const uint32_t zeroWork = stripe.count * L.nWide;
    AscendC::Duplicate(zero, 0.0f, zeroWork);
    AscendC::PipeBarrier<PIPE_ALL>();
    const AscendC::LocalTensor<TIn> nzero = SingleLayerLstmVec::Narrowed<TIn>(nzbuf, zero, zeroWork);
    AscendC::PipeBarrier<PIPE_ALL>();

    // store slot -> output tensor. Slot order is i, f, j, o; output order is i, j, f, o.
    AscendC::GlobalTensor<TIn> gate[SingleLayerLstmFwd::GATES] = {outI, outF, outJ, outO};

    const uint32_t gw = SingleLayerLstmFwd::GATES * L.hid; // row pitch of store / igates
    const uint32_t nChunks = SingleLayerLstmFwd::NumNChunks(L.hid, L.nWide);

    for (uint32_t t = 0; t < L.steps; ++t) {
        /* Every plane is zero past seq_length. An output that is merely "not meaningful" there
         * still has to be WRITTEN: the caller allocates the outputs and nothing zeroes them, so an
         * untouched tail returns whatever was in that memory. */
        const bool live = (t < seqLenMax);
        const uint32_t rowOff = (t * L.mAll + gRow) * L.hid;
        const uint32_t sRow = (t * L.mAll + gRow) * gw;
        /* output_c = cAll[1:], output_h = hAll[1:] -- slot 0 holds init_c / init_h, so slot t+1 is
         * step t. `y` is the same quantity as `output_h`; both are declared outputs, so both are
         * written from the one buffer rather than one being derived downstream. */
        const uint32_t hRow = ((t + 1) * L.mAll + gRow) * L.hid;

        /* N CHUNK INSIDE THE TIMESTEP. The planes this phase reads are sized for ONE chunk, so the
         * whole body has to run per chunk -- including the dead-timestep branch, whose stores are
         * just as wide as the live ones. At nChunks == 1 this loop runs once with n0 == 0 and
         * cols == hid, i.e. the body below is the body that was here. */
        for (uint32_t ni = 0; ni < nChunks; ++ni) {
            const uint32_t n0 = ni * L.nWide;
            const uint32_t cols = SingleLayerLstmFwd::ChunkWidth(L.hid, L.nWide, ni);
            const uint32_t off = rowOff + n0;

            for (uint32_t g = 0; g < SingleLayerLstmFwd::GATES; ++g) {
                if (live) {
                    /* gate g's columns [n0, n0+cols) of a [rows, 4H] block: width `cols` against
                     * pitch `gw`, which at cols == hid is LoadGatePlane's own parameters. */
                    RowsFromGm(buf, storeGM[sRow + g * L.hid + n0], stripe.count, cols, gw);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    SingleLayerLstmVec::NarrowRowsToGm<TIn>(gate[g][off], nbuf, buf, stripe.count, cols, L.hid);
                } else {
                    SingleLayerLstmVec::BroadcastRowToGm<TIn>(gate[g][off], nzero, stripe.count, cols, L.hid);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            if (live) {
                RowsFromGm(buf, cAllGM[hRow + n0], stripe.count, cols, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::NarrowRowsToGm<TIn>(outC[off], nbuf, buf, stripe.count, cols, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                RowsFromGm(buf, hAllGM[hRow + n0], stripe.count, cols, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                /* output_h and y are the same quantity, so both are written from the one fp32 buffer
                 * rather than one being derived downstream. The narrowing is repeated rather than
                 * shared because it now happens per row, INSIDE the store -- and the two stores are
                 * bit-identical for it, being the same Cast of the same plane. */
                SingleLayerLstmVec::NarrowRowsToGm<TIn>(outH[off], nbuf, buf, stripe.count, cols, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::NarrowRowsToGm<TIn>(outY[off], nbuf, buf, stripe.count, cols, L.hid);
            } else {
                SingleLayerLstmVec::BroadcastRowToGm<TIn>(outC[off], nzero, stripe.count, cols, L.hid);
                SingleLayerLstmVec::BroadcastRowToGm<TIn>(outH[off], nzero, stripe.count, cols, L.hid);
                SingleLayerLstmVec::BroadcastRowToGm<TIn>(outY[off], nzero, stripe.count, cols, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

/* `tanhc` is written straight into its output by phase B, so only its tail needs clearing. */
template <typename TIn>
__aicore__ inline void ClearTanhcTail(const SingleLayerLstmCube::RowStripe& stripe, uint32_t blockBase,
                                      AscendC::GlobalTensor<TIn> outTanhc, const SingleLayerLstmFwd::Layout& L, uint32_t seqLenMax)
{
    if (stripe.count == 0 || seqLenMax >= L.steps) {
        return;
    }
    AscendC::LocalTensor<float> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<TIn> nzbuf(AscendC::TPosition::VECCALC, L.nzero, L.plane);
    const uint32_t gRow = blockBase + stripe.base;
    /* Re-made rather than inherited from ScatterPlanes: that function returns early on its own
     * conditions, so `nzero` holding a narrowed zero here would be an assumption about a caller.
     * Made at the WIDEST chunk, for the reason ScatterPlanes gives -- every chunk writes a prefix. */
    const uint32_t zeroWork = stripe.count * L.nWide;
    AscendC::Duplicate(zero, 0.0f, zeroWork);
    AscendC::PipeBarrier<PIPE_ALL>();
    const AscendC::LocalTensor<TIn> nzero = SingleLayerLstmVec::Narrowed<TIn>(nzbuf, zero, zeroWork);
    AscendC::PipeBarrier<PIPE_ALL>();
    const uint32_t nChunks = SingleLayerLstmFwd::NumNChunks(L.hid, L.nWide);
    for (uint32_t t = seqLenMax; t < L.steps; ++t) {
        const uint32_t rowOff = (t * L.mAll + gRow) * L.hid;
        for (uint32_t ni = 0; ni < nChunks; ++ni) {
            const uint32_t n0 = ni * L.nWide;
            SingleLayerLstmVec::BroadcastRowToGm<TIn>(outTanhc[rowOff + n0], nzero, stripe.count,
                                                      SingleLayerLstmFwd::ChunkWidth(L.hid, L.nWide, ni), L.hid);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace

/* `__aicore__` + KERNEL_TASK_TYPE_DEFAULT, NOT `__mix__(1, 2)`, AND THAT IS NOT A STYLE CHOICE.
 * The two spellings are interchangeable on a raw <<<>>> launch, and only there. Under the operator
 * framework the generated wrapper renames the entry and the attribute form is then rejected
 * outright:
 *     error: __attribute__((aic)), __attribute__((aiv)), bisheng::core_ratio attribute needs to
 *            appear with kernel func
 * The macro form states the same thing -- one AIC to two AIVs -- through a channel that survives the
 * rename. arch35 does NOT derive the task type, so it cannot simply be dropped either: leaving it
 * out fails at link time with "the type of kernel function ... auto derivate failed".
 *
 * The ratio must be 1_2, not 1_1. Tiling sizes blockDim as the AIC count and both AIVs of a cluster
 * take a Fixpipe half, so 1_1 leaves the second AIV idle for the whole sweep. It still compiles and
 * still launches -- the failure is silent. Measured on the same source: 1_1 23.8 us against 1_2
 * 16.0 us, a factor of 1.49. */
extern "C" __global__ __aicore__ void single_layer_lstm(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR init_h, GM_ADDR init_c,
                                           GM_ADDR seq_length, GM_ADDR y, GM_ADDR output_h, GM_ADDR output_c,
                                           GM_ADDR out_i, GM_ADDR out_j, GM_ADDR out_f, GM_ADDR out_o,
                                           GM_ADDR out_tanhc, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(SingleLayerLstmTilingData);
    GET_TILING_DATA_WITH_STRUCT(SingleLayerLstmTilingData, tilingData, tiling);
    AscendC::InitSocState();

    /* seq_length reaches the kernel through TilingData: the host resolved it, or fell back to T.
     * Its VALUE is not read here -- see SingleLayerLstmTilingFunc for why the host read is guarded. */
    (void)seq_length;

    const uint32_t B = tilingData.batch;
    const uint32_t I = tilingData.inputSize;
    const uint32_t H = tilingData.hiddenSize;
    const uint32_t T = tilingData.timeStep;
    /* Rows on chip at once, at most rowsPerBlock. See SingleLayerLstmTilingData::rowsPerStripe. */
    const uint32_t mStripe = tilingData.rowsPerStripe;

    /* ascend950 core-index convention, NOT the Atlas A2 one: an AIV's GetBlockIdx() is ALREADY the
     * flat subcore index, so the A2 idiom blockIdx*subBlockNum + subBlockIdx yields {0,3,4,7,...}
     * and half the clusters silently process nothing. */
    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * tilingData.rowsPerBlock;
    if (blockBase >= B) {
        return; // no rows: this cluster shares no flag with any other, so leaving is safe
    }
    /* THE ROWS THIS CLUSTER OWNS, WHICH IS NOT ALWAYS THE TILING FIELD. `rowsPerBlock` is an UPPER
     * BOUND -- ceil(B / clusters) -- so the last cluster's nominal block runs past the batch whenever
     * the two do not divide. Every loop below is sized by THIS value: a stripe loop sized by the
     * nominal one would read x and write hAll / cAll / the eight outputs for rows that do not exist,
     * past the end of the caller's tensors. The `blockBase >= B` guard above is not enough on its
     * own; it only removes a cluster with NO rows.
     *
     * NOTHING CROSSES A CLUSTER BOUNDARY BECAUSE OF THIS. Both halves of a cluster derive the same
     * number from the same two scalars, so the round count still matches; the cross-core flags are
     * per-cluster, so two clusters running a different number of stripe passes is not a protocol
     * difference; and the recurrence is per-row independent, so there is nothing to reconcile. */
    const uint32_t mBlk = SingleLayerLstmFwd::RowsOfBlock(B, tilingData.rowsPerBlock, blockBase);

    /* `workspace` IS THE BASE OF THIS OPERATOR'S OWN AREA, and the offsets in TilingData are
     * relative to it. The framework requests the total from GetWorkspaceSizes, consumes its own
     * reserve, and hands the kernel a pointer PAST it -- so the kernel adds nothing. Getting that
     * backwards (reserve at the front, kernel skips it) puts every AIV exactly one reserve past the
     * end of the allocation: 507015, "The DDR address of the MTE instruction is out of range".
     * Measured through aclnn, not assumed. */
    __gm__ float* ws = reinterpret_cast<__gm__ float*>(workspace);

    /* THE WORKSPACE IS FP32 WHATEVER THE CALLER'S WIDTH IS. igates, hAll, cAll and store carry the
     * recurrence's own numbers, not the caller's -- narrowing them would put the rounding the
     * outputs take once per element onto every intermediate as well. */
    using TIn = SingleLayerLstmIn;
    AscendC::GlobalTensor<TIn> xGM, wGM, h0GM, c0GM;
    AscendC::GlobalTensor<float> bGM, igGM, hAllGM, cAllGM, storeGM;
    AscendC::GlobalTensor<TIn> oY, oH, oC, oI, oJ, oF, oO, oTanhc;
    xGM.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(x));
    wGM.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(w));
    /* `b` is fp32 in the operator's signature for every one of the three dtype combinations -- the
     * bias table takes nothing else, and [4H] is small enough to convert at the aclnn level. See
     * the note on `b` in op_host/single_layer_lstm_def.cpp. */
    bGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    h0GM.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(init_h));
    c0GM.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(init_c));
    igGM.SetGlobalBuffer(ws + tilingData.offIgates);
    hAllGM.SetGlobalBuffer(ws + tilingData.offHAll);
    cAllGM.SetGlobalBuffer(ws + tilingData.offCAll);
    storeGM.SetGlobalBuffer(ws + tilingData.offStore);
    oY.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(y));
    oH.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(output_h));
    oC.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(output_c));
    oI.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(out_i));
    oJ.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(out_j));
    oF.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(out_f));
    oO.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(out_o));
    oTanhc.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(out_tanhc));

    /* sizeof(TIn) is what sizes the narrow staging planes and the W_hh^T widening chunk. op_host
     * passes the same number to SingleLayerLstmBudget::RecurrenceFits, so the shape this kernel
     * runs was accepted against THIS layout and not against a re-derivation of it. */
    /* `nWide` COMES FROM TILING AND IS NEVER RE-DERIVED HERE. It is the column count of one epilogue
     * pass, and it sizes every UB plane this Layout hands out -- so the host, the AIC and the two
     * AIVs must hold the same number or the drain lands somewhere the AIVs are not reading. The host
     * writes `hiddenSize` into it on every path that does not block N, which is what keeps this
     * expression inert. */
    /* `nCube` is the SECOND width and it comes from tiling for the same reason: it is the N extent of
     * phase B's L0B slice and of its four L0C tiles, and the host chose it against phase A's bias
     * table at the same time. It is `hiddenSize` on every path that does not block the cube. */
    const SingleLayerLstmFwd::Layout L(B, H, T, mStripe, static_cast<uint32_t>(sizeof(TIn)), tilingData.nWide,
                                       tilingData.nCube);

    /* w[I:] is [H, 4H] -- exactly W_hh TRANSPOSED, which is what the recurrence's cube wants, and it
     * is a contiguous row range of the fused weight. A caller holding a PyTorch-style weight_hh has
     * to materialise that transpose once; here it is a pointer offset.
     *
     * BOTH HALVES NEED IT NOW. At fp32 the cube loads it; at fp16 and bf16 AIV0 widens it into the
     * same L1 tiles, because only a vector core can convert. Which of the two runs is decided
     * inside SingleLayerLstmFwd::CubeLoop / VectorLoop by sizeof(TIn), so the address is computed
     * once here and handed to both. */
    AscendC::GlobalTensor<TIn> wHhT;
    wHhT.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(w) + static_cast<size_t>(I) * SingleLayerLstmFwd::GATES * H);

    /* THE FP32 W_hh^T THE STREAMED RECURRENCE READS, and the two dtypes reach it by different roads.
     * At fp32 it IS the caller's weight -- the same pointer offset as `wHhT`, no copy and no
     * workspace -- so a streamed fp32 shape costs no extra device memory at all. At fp16 and bf16 the
     * cube cannot convert, so it is the workspace image AIV0 widens once (`offWhf`, which the host
     * reserves on exactly that combination).
     *
     * `offWhf` IS ZERO WHEN NOTHING READS IT, AND THIS STILL FORMS A VALID TENSOR -- one pointing at
     * igates. That is safe because `L.stream` gates every read of it: the pointer is built
     * unconditionally because a GlobalTensor must be, not because it may be read unconditionally. */
    AscendC::GlobalTensor<float> wHhF;
    if constexpr (sizeof(TIn) == sizeof(float)) {
        wHhF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w) +
                             static_cast<size_t>(I) * SingleLayerLstmFwd::GATES * H);
    } else {
        wHhF.SetGlobalBuffer(ws + tilingData.offWhf);
    }

    /* THE FAST PATH IS SELECTED BY A TILING FIELD, NOT BY `T == 1` READ HERE. The host is the only
     * place that knows whether the fused GEMM's operands fit on chip -- its K axis is I+H, so a
     * shape can be T == 1 and still have to take the persistent path -- and a kernel that decided
     * for itself would be a second capacity opinion. See single_layer_lstm_tiling_data.h. */
    const bool fused = (tilingData.fused != 0);

    if ASCEND_IS_AIC {
        if (fused) {
            const SingleLayerLstmProj::Layout<TIn> FL =
                SingleLayerLstmFused::PassLayout<TIn>(mStripe, tilingData.kChunk, I, H, B, tilingData.nWide,
                                                      tilingData.aStream);
            SingleLayerLstmFused::CubeFused<TIn>(xGM, wGM, bGM, h0GM, blockBase, mBlk, I, FL, L);
        } else {
            /* `nCube` reaches phase A as its own N block -- the SAME width phase B's cube uses, because
             * the block is a column range of the gate and igates is the buffer the two exchange. */
            const SingleLayerLstmProj::Layout<TIn> PL(mStripe, tilingData.tChunk, tilingData.kChunk, I, H, B, T,
                                                      tilingData.nCube);
            SingleLayerLstmProj::CubeProject<TIn>(xGM, wGM, bGM, blockBase, mBlk, PL);
            SingleLayerLstmProj::CubeBoundary();
#ifndef SINGLE_LAYER_LSTM_ONLY_PHASE_A
            SingleLayerLstmFwd::CubeLoop<TIn>(wHhT, wHhF, mBlk, L);
#endif
        }
    }
    if ASCEND_IS_AIV {
        if (fused) {
            /* The K slice count is a BARRIER ROUND COUNT, so it is computed from the same function
             * and the same two extents the cube half uses -- see SingleLayerLstmFused::PickKSplit. */
            SingleLayerLstmFused::VectorFused<TIn>(blockBase, mBlk, h0GM, c0GM, hAllGM, cAllGM, storeGM, oTanhc,
                                                   SingleLayerLstmFused::FusedKSplit<TIn>(I, H), L);
        } else {
            /* `nCube` reaches phase A as its own N block -- the SAME width phase B's cube uses, because
             * the block is a column range of the gate and igates is the buffer the two exchange. */
            const SingleLayerLstmProj::Layout<TIn> PL(mStripe, tilingData.tChunk, tilingData.kChunk, I, H, B, T,
                                                      tilingData.nCube);
            SingleLayerLstmProj::VectorProject<TIn>(igGM, blockBase, mBlk, PL);
            SingleLayerLstmProj::VectorBoundary();
#ifndef SINGLE_LAYER_LSTM_ONLY_PHASE_A
            /* wantCo is 1 unconditionally: `tanhc` is a declared output, and an output nobody writes
             * returns whatever was in the caller's buffer. */
            SingleLayerLstmFwd::VectorLoop<TIn>(blockBase, mBlk, igGM, wHhT, wHhF, h0GM, c0GM, hAllGM, cAllGM,
                                                storeGM, oTanhc, 1, L);
#endif
        }
#ifndef SINGLE_LAYER_LSTM_ONLY_PHASE_A
        AscendC::PipeBarrier<PIPE_ALL>();
        /* PHASE C RIDES THE SAME STRIPES, and it has to: its UB planes are sized for ONE stripe, and
         * the rows each AIV may touch are the ones the drain handed it in that pass. It needs no
         * handshake of its own -- every core reads back only rows it wrote itself -- so it is a
         * plain loop rather than a third phase inside the barrier.
         *
         * ONE PHASE C FOR BOTH PATHS. The fast path writes the same hAll / cAll / store workspace
         * the recurrence does, so the eight outputs and the seq_length tail zeroing have exactly one
         * implementation -- which is what keeps a T == 1 launch's outputs the same TENSORS whichever
         * path produced the numbers. */
        const uint32_t nStripe = SingleLayerLstmFwd::NumStripes(mBlk, mStripe);
        for (uint32_t si = 0; si < nStripe; ++si) {
            const uint32_t rowsNow = SingleLayerLstmFwd::StripeRows(mBlk, mStripe, si);
            const SingleLayerLstmCube::RowStripe stripe =
                SingleLayerLstmCube::DrainStripeClamped(L.m, rowsNow, SingleLayerLstmFwd::SPLIT, AscendC::GetSubBlockIdx());
            const uint32_t rowBase = blockBase + si * mStripe;
            ScatterPlanes<TIn>(stripe, rowBase, hAllGM, cAllGM, storeGM, oY, oH, oC, oI, oJ, oF, oO, L,
                               tilingData.seqLenMax);
            ClearTanhcTail<TIn>(stripe, rowBase, oTanhc, L, tilingData.seqLenMax);
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
