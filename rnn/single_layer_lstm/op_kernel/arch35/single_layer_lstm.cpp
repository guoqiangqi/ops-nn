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
 * \brief Kernel entry for the SingleLayerLstm operator -- single layer, fp32, ONE launch, ascend950.
 *
 *   phase A   igates = x @ w[0:I] + b            single_layer_lstm_proj_impl.h
 *   ----      AIV <-> AIV barrier, through the cube
 *   phase B   the whole T-step recurrence        single_layer_lstm_loop_impl.h
 *   phase C   scatter into the eight outputs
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
__aicore__ inline void ScatterPlanes(const SingleLayerLstmCube::RowStripe& stripe, uint32_t blockBase,
                                     AscendC::GlobalTensor<float> hAllGM, AscendC::GlobalTensor<float> cAllGM,
                                     AscendC::GlobalTensor<float> storeGM, AscendC::GlobalTensor<float> outY,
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

    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;
    AscendC::Duplicate(zero, 0.0f, work);
    AscendC::PipeBarrier<PIPE_ALL>();

    // store slot -> output tensor. Slot order is i, f, j, o; output order is i, j, f, o.
    AscendC::GlobalTensor<float> gate[SingleLayerLstmFwd::GATES] = {outI, outF, outJ, outO};

    for (uint32_t t = 0; t < L.steps; ++t) {
        const uint32_t off = (t * L.mAll + gRow) * L.hid;
        const uint32_t sOff = (t * L.mAll + gRow) * SingleLayerLstmFwd::GATES * L.hid;
        /* Every plane is zero past seq_length. An output that is merely "not meaningful" there
         * still has to be WRITTEN: the caller allocates the outputs and nothing zeroes them, so an
         * untouched tail returns whatever was in that memory. */
        const bool live = (t < seqLenMax);

        for (uint32_t g = 0; g < SingleLayerLstmFwd::GATES; ++g) {
            if (live) {
                SingleLayerLstmFwd::LoadGatePlane(buf, storeGM[sOff], stripe.count, L.hid, g);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(gate[g][off], buf, work);
            } else {
                AscendC::DataCopy(gate[g][off], zero, work);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        /* output_c = cAll[1:], output_h = hAll[1:] -- slot 0 holds init_c / init_h, so slot t+1 is
         * step t. `y` is the same quantity as `output_h`; both are declared outputs, so both are
         * written from the one buffer rather than one being derived downstream. */
        const uint32_t hOff = ((t + 1) * L.mAll + gRow) * L.hid;
        if (live) {
            AscendC::DataCopy(buf, cAllGM[hOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(outC[off], buf, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(buf, hAllGM[hOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(outH[off], buf, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(outY[off], buf, work);
        } else {
            AscendC::DataCopy(outC[off], zero, work);
            AscendC::DataCopy(outH[off], zero, work);
            AscendC::DataCopy(outY[off], zero, work);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

/* `tanhc` is written straight into its output by phase B, so only its tail needs clearing. */
__aicore__ inline void ClearTanhcTail(const SingleLayerLstmCube::RowStripe& stripe, uint32_t blockBase,
                                      AscendC::GlobalTensor<float> outTanhc, const SingleLayerLstmFwd::Layout& L, uint32_t seqLenMax)
{
    if (stripe.count == 0 || seqLenMax >= L.steps) {
        return;
    }
    AscendC::LocalTensor<float> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);
    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;
    for (uint32_t t = seqLenMax; t < L.steps; ++t) {
        AscendC::DataCopy(outTanhc[(t * L.mAll + gRow) * L.hid], zero, work);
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

    /* `workspace` IS THE BASE OF THIS OPERATOR'S OWN AREA, and the offsets in TilingData are
     * relative to it. The framework requests the total from GetWorkspaceSizes, consumes its own
     * reserve, and hands the kernel a pointer PAST it -- so the kernel adds nothing. Getting that
     * backwards (reserve at the front, kernel skips it) puts every AIV exactly one reserve past the
     * end of the allocation: 507015, "The DDR address of the MTE instruction is out of range".
     * Measured through aclnn, not assumed. */
    __gm__ float* ws = reinterpret_cast<__gm__ float*>(workspace);

    AscendC::GlobalTensor<float> xGM, wGM, bGM, h0GM, c0GM, igGM, hAllGM, cAllGM, storeGM;
    AscendC::GlobalTensor<float> oY, oH, oC, oI, oJ, oF, oO, oTanhc;
    xGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    wGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
    bGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    h0GM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(init_h));
    c0GM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(init_c));
    igGM.SetGlobalBuffer(ws + tilingData.offIgates);
    hAllGM.SetGlobalBuffer(ws + tilingData.offHAll);
    cAllGM.SetGlobalBuffer(ws + tilingData.offCAll);
    storeGM.SetGlobalBuffer(ws + tilingData.offStore);
    oY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    oH.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output_h));
    oC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output_c));
    oI.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_i));
    oJ.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_j));
    oF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_f));
    oO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_o));
    oTanhc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_tanhc));

    const SingleLayerLstmProj::Layout PL(mBlk, tilingData.tChunk, tilingData.kChunk, I, H, B, T);
    const SingleLayerLstmFwd::Layout L(B, H, T, mBlk);

    if ASCEND_IS_AIC {
        SingleLayerLstmProj::CubeProject(xGM, wGM, bGM, blockBase, PL);
        SingleLayerLstmProj::CubeBoundary();
#ifndef SINGLE_LAYER_LSTM_ONLY_PHASE_A
        /* w[I:] is [H, 4H] -- exactly W_hh TRANSPOSED, which is what the recurrence's cube wants,
         * and it is a contiguous row range of the fused weight. A caller holding a PyTorch-style
         * weight_hh has to materialise that transpose once; here it is a pointer offset. */
        AscendC::GlobalTensor<float> wHhT;
        wHhT.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w) + static_cast<size_t>(I) * SingleLayerLstmFwd::GATES * H);
        SingleLayerLstmFwd::CubeLoop(wHhT, L);
#endif
    }
    if ASCEND_IS_AIV {
        SingleLayerLstmProj::VectorProject(igGM, blockBase, PL);
        SingleLayerLstmProj::VectorBoundary();
#ifndef SINGLE_LAYER_LSTM_ONLY_PHASE_A
        const SingleLayerLstmCube::RowStripe stripe = SingleLayerLstmCube::DrainStripe(L.m, SingleLayerLstmFwd::SPLIT, AscendC::GetSubBlockIdx());
        /* wantCo is 1 unconditionally: `tanhc` is a declared output, and an output nobody writes
         * returns whatever was in the caller's buffer. */
        SingleLayerLstmFwd::VectorLoop(stripe, blockBase, igGM, h0GM, c0GM, hAllGM, cAllGM, storeGM, oTanhc, 1, L);
        AscendC::PipeBarrier<PIPE_ALL>();
        ScatterPlanes(stripe, blockBase, hAllGM, cAllGM, storeGM, oY, oH, oC, oI, oJ, oF, oO, L, tilingData.seqLenMax);
        ClearTanhcTail(stripe, blockBase, oTanhc, L, tilingData.seqLenMax);
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
