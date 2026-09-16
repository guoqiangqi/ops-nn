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
 * THREE DTYPES, ONE SOURCE. `DTYPE_W` is injected by the ops build, one binary per entry of
 * config/ascend950/single_layer_lstm_binary.json, and names the width of w, init_h, init_c and y.
 * x, b and the seven saved outputs are DT_FLOAT in every combination. The ordinary projections
 * and recurrence use FP32. The experimental BF16 overflow prepass uses exact BF16 operands with
 * FP32 accumulation, and only replaces eligible nonfinite projections; it never narrows later
 * recurrent states. Phase C narrows y on the way out.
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

/* DTYPE_W IS INJECTED BY THE BUILD, ONE VALUE PER BINARY, and there is deliberately no fallback
 * definition here. A default would let a build that forgot to pass it compile silently as fp32 and
 * then return fp32 bytes through an fp16 tensor -- a shape-correct result whose every element is
 * wrong, which is the failure mode this whole operator's comments keep pointing at. Absent, it is a
 * compile error naming the identifier.
 *
 * IT IS w's DTYPE, NOT x's. x became DT_FLOAT in all three combinations when the inter-layer
 * activation stopped being narrowed (see the note on Input("x") in single_layer_lstm_def.cpp), so
 * DTYPE_X now reads `float` in the fp16 and bf16 binaries too and no longer distinguishes them.
 *
 * The two builds that do not go through the ops packaging pass it themselves:
 * tests/ut/op_kernel/CMakeLists.txt and the direct-launch translation units under
 * tests/st/src/torch-vf-testkit/csrc/ops/lstm/op_kernel/. */
using SingleLayerLstmIn = DTYPE_W;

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
                                     AscendC::GlobalTensor<float> outH, AscendC::GlobalTensor<float> outC,
                                     AscendC::GlobalTensor<float> outI, AscendC::GlobalTensor<float> outJ,
                                     AscendC::GlobalTensor<float> outF, AscendC::GlobalTensor<float> outO,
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
    AscendC::GlobalTensor<float> gate[SingleLayerLstmFwd::GATES] = {outI, outF, outJ, outO};

    /* THE SAME H CHUNK PHASE B USED. Phase B's UB planes are [rowsMax, nChunk], and this phase
     * borrows two of them, so it walks the same columns.
     *
     * `y` is the only NARROW output written here, and a column range of a narrow output is what
     * StoreStripeNarrowed is for -- see the note on its two arms. The seven saved planes are fp32,
     * so they go through StoreStripe, which needs no narrowing stage at all. */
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
                    SingleLayerLstmVec::StoreStripe(gate[g][off + nOff], buf, stripe.count, nCur, L.hid);
                } else {
                    SingleLayerLstmVec::StoreStripe(gate[g][off + nOff], zero, stripe.count, nCur, L.hid);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            if (live) {
                SingleLayerLstmVec::LoadStripe(buf, cAllGM[hOff + nOff], stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::StoreStripe(outC[off + nOff], buf, stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::LoadStripe(buf, hAllGM[hOff + nOff], stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                /* output_h and y are the SAME quantity written twice, once at each width: output_h
                 * is the saved state the backward reads and stays fp32, y is the operator's result
                 * and is narrowed. Both are declared outputs, so both are written from this one
                 * buffer rather than one being derived downstream. */
                SingleLayerLstmVec::StoreStripe(outH[off + nOff], buf, stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::StoreStripeNarrowed<TIn>(outY[off + nOff], nbuf, buf, stripe.count, nCur, L.hid);
            } else {
                SingleLayerLstmVec::StoreStripe(outC[off + nOff], zero, stripe.count, nCur, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                SingleLayerLstmVec::StoreStripe(outH[off + nOff], zero, stripe.count, nCur, L.hid);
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
                                      AscendC::GlobalTensor<float> outTanhc, const SingleLayerLstmFwd::Layout& L,
                                      uint32_t seqLenMax)
{
    if (stripe.count == 0 || seqLenMax >= L.steps) {
        return;
    }
    AscendC::LocalTensor<float> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);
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
            SingleLayerLstmVec::StoreStripe(outTanhc[off + nOff], zero, stripe.count, nCur, L.hid);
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
    /* THE BATCH IS WALKED IN BLOCKS OF `mBlk` ROWS, AND A CLUSTER MAY TAKE SEVERAL. `mBlk` is an
     * ON-CHIP extent -- the rows whose h_{t-1} fits L1 at this hidden_size -- so it does not grow
     * with the batch, and at B=16384 the grid needs 512 blocks against 16 clusters. Each cluster
     * starts at its own block and strides by the whole grid, which keeps the blocks disjoint
     * without any cross-cluster addressing.
     *
     * NO EARLY RETURN BEFORE THE WIDENING PROLOGUE. A cluster with no rows used to leave here, and
     * that is a hang waiting to happen: WidenInputs ends in a grid barrier over every AIV, so a
     * core that left first would park the rest forever. blockDim is capped so that every launched
     * cluster has at least one block, and the loop below simply runs zero times if it does not. */
    const uint32_t gridStride = tilingData.blockDim * mBlk;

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
    AscendC::GlobalTensor<TIn> wGM, h0GM, c0GM;
    AscendC::GlobalTensor<float> bGM, igGM, hAllGM, cAllGM, storeGM;
/* THE SAVED STATE GOES OUT AS fp32, WHATEVER THE OPERATOR'S OWN WIDTH IS.
 *
 * `y` is the operator's result and follows TIn. The seven planes below -- output_h, output_c,
 * out_i, out_j, out_f, out_o, out_tanhc -- are not results: they are the state SingleLayerLstmGrad
 * reads back, and they are already fp32 in this kernel's workspace. Narrowing them on the way out
 * only to widen them again in the backward throws away the precision the recurrence was computed
 * at, and the backward's gradients cannot recover it: measured against a float64 golden with the
 * fp32 reference as the denominator, the worst mare over the gradients is 0.82 - 0.99 with fp32
 * state and 13 - 105 with the state narrowed, against a limit of 2.0.
 */
    AscendC::GlobalTensor<TIn> oY;
    AscendC::GlobalTensor<float> oH, oC, oI, oJ, oF, oO, oTanhc;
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
    oH.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output_h));
    oC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output_c));
    oI.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_i));
    oJ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_j));
    oF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_f));
    oO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_o));
    oTanhc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_tanhc));

    /* THE TWO SLABS THE CUBE READS, ALWAYS AS FP32. Mmad's operands must share a width and the
     * recurrence is fp32 at every dtype, so neither phase may take the caller's width into the
     * cube: at fp32 these alias the caller's own tensors, at fp16 and bf16 they are the workspace
     * images the AIVs widen in the prologue below.
     *
     * w[I:] is [H, 4H] -- exactly W_hh TRANSPOSED, which is what the recurrence's cube wants, and
     * it is a contiguous row range of the fused weight. A caller holding a PyTorch-style weight_hh
     * has to materialise that transpose once; here it is a pointer offset into the same image. */
    AscendC::GlobalTensor<float> xF32, wF32, wRec;
    /* x IS fp32 AT EVERY OPERATOR WIDTH, SO THERE IS NOTHING TO WIDEN FOR IT.
     *
     * In a stacked LSTM layer l+1's x is layer l's h, which this operator already hands over at
     * fp32, and layer 0's is an exact widening of the caller's own tensor. Materialising it at the
     * operator's width in between would be an intermediate rounding the reference does not do:
     * measured at T=3 B=5 I=33 H=17 float16 with two layers, narrowing between layers puts the
     * backward's mare at 26.7 on the upper layer's dw_ih against a limit of 2.0, and keeping it
     * wide puts it at 0.97. w still has to be widened -- it is the caller's weight. */
    xF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    if constexpr (sizeof(TIn) == sizeof(float)) {
        wF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
    } else {
        wF32.SetGlobalBuffer(ws + tilingData.offWF32);
    }
    wRec = wF32[static_cast<size_t>(I) * SingleLayerLstmFwd::GATES * H]; // W_hh^T, rows [I, I+H)
    SingleLayerLstmOverflow::Args repair;
    repair.x=xF32; repair.w=wF32; repair.bias=bGM; repair.igates=igGM;
    repair.h0Bits.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(init_h));
    repair.hCache.SetGlobalBuffer(ws+tilingData.offHRepair);
    repair.hValid.SetGlobalBuffer(ws+tilingData.offHRepairValid);
    repair.guard.SetGlobalBuffer(ws+tilingData.offOverflowGuard);
    repair.batch=B; repair.inputPitch=I; repair.hiddenPitch=H; repair.steps=T;
    repair.logicalI=tilingData.logicalInputSize; repair.logicalH=tilingData.logicalHiddenSize;
    repair.cluster=cluster; repair.clusters=tilingData.blockDim;

    /* THE WIDENING PROLOGUE, AND THE ONE HANDSHAKE IT COSTS. At fp16 and bf16 neither slab the cube
     * reads exists yet and only a vector core can convert, so the AIVs build both images, publish
     * them with a grid barrier, and then signal the cube once. At fp32 both sides skip it and the
     * round is not exchanged at all -- the guard is the same `if constexpr` on both cores, which is
     * what keeps the flag counts equal. */
    if ASCEND_IS_AIC {
        if constexpr (sizeof(TIn) != sizeof(float)) {
            SingleLayerLstmSync::CubeWaitVec();
        }
        /* ONE BLOCK OF ROWS PER ITERATION, PHASE A AND PHASE B TOGETHER. They are partitioned on
         * exactly the same rows, so lifting phase A out of this loop would make it project rows
         * whose igates the block's phase B has not reached yet -- and igates is sized for the whole
         * batch, so that would be correct but would hold T*B*4H floats live for no gain. Keeping
         * the two adjacent also keeps the cross-core round count per block identical on both
         * halves, which is what the handshake needs. */
        for (uint32_t base = cluster * mBlk; base < B; base += gridStride) {
            const uint32_t mThis = SingleLayerLstmFwd::RowsOfBlock(B, mBlk, base);
            const SingleLayerLstmProj::Layout PL(mThis, tilingData.tChunk, tilingData.kChunk,
                                                 tilingData.projNChunk, I, H, B, T);
            /* sizeof(TIn) is what sizes the narrow staging planes and the W_hh^T widening chunk.
             * op_host passes the same number to SingleLayerLstmBudget::RecurrenceFits, so the shape
             * this kernel runs was accepted against THIS layout and not against a re-derivation of
             * it. */
            const SingleLayerLstmFwd::Layout L(B, H, T, mThis, static_cast<uint32_t>(sizeof(TIn)));
            /* The vector half computes phase A alone on this path, with no cross-core round, so
             * the cube must not run its own -- the handshake counts would diverge and the launch
             * would hang. The boundary round below still happens on both halves. */
            if (tilingData.projVec == 0) {
                SingleLayerLstmProj::CubeProject(xF32, wF32, bGM, base, PL);
            }
            SingleLayerLstmProj::CubeBoundary();
            if constexpr (SingleLayerLstmOverflow::IsBf16<TIn>::value) {
                repair.rowBase=base; repair.rows=mThis;
                SingleLayerLstmOverflow::CubeRepair(repair);
            }
#ifndef SINGLE_LAYER_LSTM_ONLY_PHASE_A
            SingleLayerLstmFwd::CubeLoop<TIn>(wRec, hAllGM, base, L);
#endif
            /* ONE MORE ROUND AT THE END OF EVERY BLOCK, AND IT IS NOT BOOKKEEPING. The next block's
             * phase A drains into the SAME VECOUT planes this block's last phase B round handed to
             * the AIVs, and the cube reaches that drain without waiting -- its first drain of a
             * chunk is the one that skips the wait, because in a single-block launch nothing had
             * been handed over yet. With blocks, something has: the AIVs are still copying the last
             * gates out of VECOUT. This is the same write-after-read barrier CubeBoundary provides
             * between phase A and phase B, at the other seam. Paid on the last block too, where it
             * is one idle round, rather than made conditional on a count both cores would have to
             * agree on. */
            SingleLayerLstmProj::CubeBoundary();
        }
    }
    if ASCEND_IS_AIV {
        /* ONCE PER LAUNCH, NOT ONCE PER ROW BLOCK. The image is whole-grid: every cluster's
         * cube reads all of w, so widening it again per block would redo the same bytes -- and the grid barrier inside would then have to be crossed a different
         * number of times by clusters holding different block counts, which is a hang rather than
         * an inefficiency.
         *
         * blockDim and the cluster index come from TilingData, NOT from a Layout's b / m: the band
         * assignment partitions a flat element range by AIV index, and a short last block would
         * otherwise give that cluster a different partition and leave chunks unwritten. `WL` is
         * built from the full `mBlk` for the same reason -- it is the value op_host checked, and
         * every cluster must get the same staging offsets out of it. */
        const SingleLayerLstmFwd::Layout WL(B, H, T, mBlk, static_cast<uint32_t>(sizeof(TIn)));
        SingleLayerLstmFwd::WidenInputs<TIn>(wF32, wGM, (I + H) * SingleLayerLstmFwd::GATES * H,
                                             cluster, tilingData.blockDim, WL);
        if constexpr (SingleLayerLstmOverflow::IsBf16<TIn>::value) {
            SingleLayerLstmOverflow::GuardWeights(repair);
        }
        if constexpr (sizeof(TIn) != sizeof(float)) {
            SingleLayerLstmSync::VecSignalCube();
        }
        for (uint32_t base = cluster * mBlk; base < B; base += gridStride) {
            const uint32_t mThis = SingleLayerLstmFwd::RowsOfBlock(B, mBlk, base);
            const SingleLayerLstmProj::Layout PL(mThis, tilingData.tChunk, tilingData.kChunk,
                                                 tilingData.projNChunk, I, H, B, T);
            const SingleLayerLstmFwd::Layout L(B, H, T, mThis, static_cast<uint32_t>(sizeof(TIn)));
            if (tilingData.projVec != 0) {
                const SingleLayerLstmProj::VecLayout VL2(mThis, I, H, B, T, tilingData.projVecKTile,
                                                         AscendC::GetSubBlockIdx());
                SingleLayerLstmProj::VectorProjectDirect(xF32, wF32, bGM, igGM, base, VL2);
            } else {
                SingleLayerLstmProj::VectorProject(igGM, base, PL);
            }
            SingleLayerLstmProj::VectorBoundary();
            if constexpr (SingleLayerLstmOverflow::IsBf16<TIn>::value) {
                repair.rowBase=base; repair.rows=mThis;
                SingleLayerLstmOverflow::VectorRepair(repair);
            }
#ifndef SINGLE_LAYER_LSTM_ONLY_PHASE_A
            const SingleLayerLstmCube::RowStripe stripe =
                SingleLayerLstmCube::DrainStripe(L.m, SingleLayerLstmFwd::SPLIT, AscendC::GetSubBlockIdx());
            /* wantCo is 1 unconditionally: `tanhc` is a declared output, and an output nobody writes
             * returns whatever was in the caller's buffer. */
            SingleLayerLstmFwd::VectorLoop<TIn>(stripe, base, igGM, h0GM, c0GM, hAllGM, cAllGM,
                                                storeGM, oTanhc, 1, L, repair.hCache, repair.hValid);
            AscendC::PipeBarrier<PIPE_ALL>();
            ScatterPlanes<TIn>(stripe, base, hAllGM, cAllGM, storeGM, oY, oH, oC, oI, oJ, oF, oO, L,
                               tilingData.seqLenMax);
            ClearTanhcTail<TIn>(stripe, base, oTanhc, L, tilingData.seqLenMax);
#endif
            /* The other half of the block-boundary round. It is AFTER the two epilogue phases on
             * purpose: what the cube must not overtake is this core's last read of VECOUT, and
             * ScatterPlanes reads VECCALC only -- but ordering the signal behind both of them costs
             * nothing and keeps the rule "the cube may touch UB again only once the AIVs have
             * finished with this block" true as written. */
            SingleLayerLstmProj::VectorBoundary();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
