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
 * ships. tests/ut/op_kernel/CMakeLists.txt defines it because the CPU simulator faults inside its own
 * predicate-register model on the range-split tanh -- see the note in tests/ut/op_kernel/test_single_layer_lstm.cpp. */

#include "kernel_operator.h"
#include "single_layer_lstm_tiling_data.h"
#include "single_layer_lstm_loop_impl.h"
#include "single_layer_lstm_proj_impl.h"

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
    const uint32_t gw = SingleLayerLstmFwd::GATES * L.hid;
    AscendC::Duplicate(zero, 0.0f, L.plane);
    AscendC::PipeBarrier<PIPE_ALL>();

    // store slot -> output tensor. Slot order is i, f, j, o; output order is i, j, f, o.
    AscendC::GlobalTensor<TIn> gate[SingleLayerLstmFwd::GATES] = {outI, outF, outJ, outO};

    /* THE SAME H CHUNK PHASE B USED. Phase B's UB planes are [rowsMax, nChunk], and this phase
     * borrows two of them, so it walks the same columns. Its stores are the only place where a
     * column range of a NARROW output has to be written, which is what StoreStripeNarrowed is
     * for -- see the note on its two arms. */
    for (uint32_t t = 0; t < L.steps; ++t) {
        const uint32_t off = (t * L.mAll + gRow) * L.hid;
        const uint32_t sOff = (t * L.mAll + gRow) * gw;
        /* output_c = cAll[1:], output_h = hAll[1:] -- slot 0 holds init_c / init_h, so slot t+1 is
         * step t. `y` is the same quantity as `output_h`; both are declared outputs, so both are
         * written from the one buffer rather than one being derived downstream. */
        const uint32_t hOff = ((t + 1) * L.mAll + gRow) * L.hid;
        /* Every plane is zero past seq_length. An output that is merely "not meaningful" there
         * still has to be WRITTEN: the caller allocates the outputs and nothing zeroes them, so an
         * untouched tail returns whatever was in that memory. */
        const bool live = (t < seqLenMax);

        for (uint32_t ch = 0; ch < L.nChunks; ++ch) {
            const uint32_t nOff = ch * L.nChunk;
            const uint32_t nCur = (L.hid - nOff < L.nChunk) ? (L.hid - nOff) : L.nChunk;

            for (uint32_t g = 0; g < SingleLayerLstmFwd::GATES; ++g) {
                if (live) {
                    SingleLayerLstmVec::LoadStripe(buf, storeGM[sOff + g * L.hid + nOff], stripe.count, nCur, gw);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    SingleLayerLstmVec::StoreStripeNarrowed<TIn>(gate[g][off + nOff], nbuf, buf, stripe.count, nCur,
                                                                 L.hid);
                } else {
                    SingleLayerLstmVec::StoreStripeNarrowed<TIn>(gate[g][off + nOff], nzbuf, zero, stripe.count,
                                                                 nCur, L.hid);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            if (live) {
                SingleLayerLstmVec::LoadStripe(buf, cAllGM[hOff + nOff], stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::StoreStripeNarrowed<TIn>(outC[off + nOff], nbuf, buf, stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::LoadStripe(buf, hAllGM[hOff + nOff], stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                /* output_h and y take the SAME bytes and are narrowed twice rather than once. The
                 * single-narrowing form needed a store that reads an already-narrow plane, and at a
                 * ragged tail chunk that plane's rows are not 32-byte aligned -- the case
                 * StoreStripeNarrowed handles by narrowing one row at a time. Cast is a function of
                 * its input, so the two calls agree bit for bit; the cost is one vector pass. */
                SingleLayerLstmVec::StoreStripeNarrowed<TIn>(outH[off + nOff], nbuf, buf, stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::StoreStripeNarrowed<TIn>(outY[off + nOff], nbuf, buf, stripe.count, nCur, L.hid);
            } else {
                SingleLayerLstmVec::StoreStripeNarrowed<TIn>(outC[off + nOff], nzbuf, zero, stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::StoreStripeNarrowed<TIn>(outH[off + nOff], nzbuf, zero, stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::StoreStripeNarrowed<TIn>(outY[off + nOff], nzbuf, zero, stripe.count, nCur, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

/* `tanhc` is written straight into its output by phase B, so only its tail needs clearing. */
template <typename TIn>
__aicore__ inline void ClearTanhcTail(const SingleLayerLstmCube::RowStripe& stripe, uint32_t blockBase,
                                      AscendC::GlobalTensor<TIn> outTanhc, const SingleLayerLstmFwd::Layout& L,
                                      uint32_t seqLenMax)
{
    if (stripe.count == 0 || seqLenMax >= L.steps) {
        return;
    }
    AscendC::LocalTensor<float> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<TIn> nzbuf(AscendC::TPosition::VECCALC, L.nzero, L.plane);
    const uint32_t gRow = blockBase + stripe.base;
    /* Re-made rather than inherited from ScatterPlanes: that function returns early on its own
     * conditions, so `zero` holding zeros here would be an assumption about a caller. */
    AscendC::Duplicate(zero, 0.0f, L.plane);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t t = seqLenMax; t < L.steps; ++t) {
        const uint32_t off = (t * L.mAll + gRow) * L.hid;
        for (uint32_t ch = 0; ch < L.nChunks; ++ch) {
            const uint32_t nOff = ch * L.nChunk;
            const uint32_t nCur = (L.hid - nOff < L.nChunk) ? (L.hid - nOff) : L.nChunk;
            SingleLayerLstmVec::StoreStripeNarrowed<TIn>(outTanhc[off + nOff], nzbuf, zero, stripe.count, nCur,
                                                         L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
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
    const uint32_t mBlk = tilingData.rowsPerBlock;

    /* ascend950 core-index convention, NOT the Atlas A2 one: an AIV's GetBlockIdx() is ALREADY the
     * flat subcore index, so the A2 idiom blockIdx*subBlockNum + subBlockIdx yields {0,3,4,7,...}
     * and half the clusters silently process nothing. */
    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * mBlk;
    if (blockBase >= B) {
        return; // no rows: this cluster shares no flag with any other, so leaving is safe
    }
    /* THE ROWS THIS CLUSTER OWNS, WHICH IS NOT ALWAYS mBlk. The split is ceiling division, so the
     * last cluster can be short. Every on-chip extent below is built from `mThis`, so that block is
     * self-consistent rather than a special case -- and no cluster reads another's addressing. */
    const uint32_t mThis = SingleLayerLstmFwd::RowsOfBlock(B, mBlk, blockBase);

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

    const SingleLayerLstmProj::Layout PL(mThis, tilingData.tChunk, tilingData.kChunk, tilingData.projNChunk, I, H, B, T);
    /* sizeof(TIn) is what sizes the narrow staging planes and the W_hh^T widening chunk. op_host
     * passes the same number to SingleLayerLstmBudget::RecurrenceFits, so the shape this kernel
     * runs was accepted against THIS layout and not against a re-derivation of it. */
    const SingleLayerLstmFwd::Layout L(B, H, T, mThis, static_cast<uint32_t>(sizeof(TIn)));

    /* THE TWO SLABS THE CUBE READS, ALWAYS AS FP32. Mmad's operands must share a width and the
     * recurrence is fp32 at every dtype, so neither phase may take the caller's width into the
     * cube: at fp32 these alias the caller's own tensors, at fp16 and bf16 they are the workspace
     * images the AIVs widen in the prologue below.
     *
     * w[I:] is [H, 4H] -- exactly W_hh TRANSPOSED, which is what the recurrence's cube wants, and
     * it is a contiguous row range of the fused weight. A caller holding a PyTorch-style weight_hh
     * has to materialise that transpose once; here it is a pointer offset into the same image. */
    AscendC::GlobalTensor<float> xF32, wF32, wRec;
    if constexpr (sizeof(TIn) == sizeof(float)) {
        xF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        wF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
    } else {
        xF32.SetGlobalBuffer(ws + tilingData.offXF32);
        wF32.SetGlobalBuffer(ws + tilingData.offWF32);
    }
    wRec = wF32[static_cast<size_t>(I) * SingleLayerLstmFwd::GATES * H]; // W_hh^T, rows [I, I+H)

    /* THE WIDENING PROLOGUE, AND THE ONE HANDSHAKE IT COSTS. At fp16 and bf16 neither slab the cube
     * reads exists yet and only a vector core can convert, so the AIVs build both images, publish
     * them with a grid barrier, and then signal the cube once. At fp32 both sides skip it and the
     * round is not exchanged at all -- the guard is the same `if constexpr` on both cores, which is
     * what keeps the flag counts equal. */
    if ASCEND_IS_AIC {
        if constexpr (sizeof(TIn) != sizeof(float)) {
            SingleLayerLstmSync::CubeWaitVec();
        }
        SingleLayerLstmProj::CubeProject(xF32, wF32, bGM, blockBase, PL);
        SingleLayerLstmProj::CubeBoundary();
#ifndef SINGLE_LAYER_LSTM_ONLY_PHASE_A
        SingleLayerLstmFwd::CubeLoop<TIn>(wRec, hAllGM, blockBase, L);
#endif
    }
    if ASCEND_IS_AIV {
        /* blockDim and the cluster index come from TilingData, NOT from L.b / L.m: with a ragged
         * split the last cluster's `m` is short, so deriving the AIV count from it would give that
         * cluster a different band assignment and leave chunks of the image unwritten. */
        SingleLayerLstmFwd::WidenInputs<TIn>(xF32, xGM, wF32, wGM,
                                             static_cast<uint32_t>(T) * B * I,
                                             (I + H) * SingleLayerLstmFwd::GATES * H,
                                             cluster, tilingData.blockDim, L);
        if constexpr (sizeof(TIn) != sizeof(float)) {
            SingleLayerLstmSync::VecSignalCube();
        }
        SingleLayerLstmProj::VectorProject(igGM, blockBase, PL);
        SingleLayerLstmProj::VectorBoundary();
#ifndef SINGLE_LAYER_LSTM_ONLY_PHASE_A
        const SingleLayerLstmCube::RowStripe stripe = SingleLayerLstmCube::DrainStripe(L.m, SingleLayerLstmFwd::SPLIT, AscendC::GetSubBlockIdx());
        /* wantCo is 1 unconditionally: `tanhc` is a declared output, and an output nobody writes
         * returns whatever was in the caller's buffer. */
        SingleLayerLstmFwd::VectorLoop<TIn>(stripe, blockBase, igGM, h0GM, c0GM, hAllGM, cAllGM,
                                            storeGM, oTanhc, 1, L);
        AscendC::PipeBarrier<PIPE_ALL>();
        ScatterPlanes<TIn>(stripe, blockBase, hAllGM, cAllGM, storeGM, oY, oH, oC, oI, oJ, oF, oO, L,
                           tilingData.seqLenMax);
        ClearTanhcTail<TIn>(stripe, blockBase, oTanhc, L, tilingData.seqLenMax);
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
