/*!
 * \file block_lstm.cpp
 * \brief Kernel entry for unified TF BlockLSTM (V1+V2) -- forward, fp32, one launch.
 *
 *   phase A   igates = x @ w[0:I] + b            proj_impl.h
 *   phase B   the whole T-step recurrence        fwd_loop_impl.h
 *   phase C   scatter into the seven TF planes
 *
 * V1+V2 unified via gate_order attribute: "icfo" (V1) / "ifco" (V2).
 * Supports peephole, forget_bias, cell_clip.
 */
#include "kernel_operator.h"
#include "block_lstm_tiling.h"
#include "fwd_loop_impl.h"
#include "proj_impl.h"

namespace {

__aicore__ inline void ScatterPlanes(const ch::RowStripe& stripe, uint32_t blockBase,
                                     AscendC::GlobalTensor<float> hAllGM,
                                     AscendC::GlobalTensor<float> cAllGM,
                                     AscendC::GlobalTensor<float> storeGM,
                                     AscendC::GlobalTensor<float> outI, AscendC::GlobalTensor<float> outCs,
                                     AscendC::GlobalTensor<float> outF, AscendC::GlobalTensor<float> outO,
                                     AscendC::GlobalTensor<float> outCi, AscendC::GlobalTensor<float> outH,
                                     const fwd::Layout& L, uint32_t seqLenMax)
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

    AscendC::GlobalTensor<float> gate[4] = {outI, outF, outCi, outO};

    for (uint32_t t = 0; t < L.steps; ++t) {
        const uint32_t off = (t * L.mAll + gRow) * L.hid;
        const uint32_t sOff = (t * L.mAll + gRow) * fwd::GATES * L.hid;
        const bool live = (t < seqLenMax);

        for (uint32_t g = 0; g < fwd::GATES; ++g) {
            if (live) {
                fwd::LoadGatePlane(buf, storeGM[sOff], stripe.count, L.hid, g);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(gate[g][off], buf, work);
            } else {
                AscendC::DataCopy(gate[g][off], zero, work);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        const uint32_t hOff = ((t + 1) * L.mAll + gRow) * L.hid;
        if (live) {
            AscendC::DataCopy(buf, cAllGM[hOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(outCs[off], buf, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(buf, hAllGM[hOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(outH[off], buf, work);
        } else {
            AscendC::DataCopy(outCs[off], zero, work);
            AscendC::DataCopy(outH[off], zero, work);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void ClearCoTail(const ch::RowStripe& stripe, uint32_t blockBase,
                                   AscendC::GlobalTensor<float> outCo, const fwd::Layout& L,
                                   uint32_t seqLenMax)
{
    if (stripe.count == 0 || seqLenMax >= L.steps) {
        return;
    }
    AscendC::LocalTensor<float> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);
    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;
    for (uint32_t t = seqLenMax; t < L.steps; ++t) {
        AscendC::DataCopy(outCo[(t * L.mAll + gRow) * L.hid], zero, work);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace

extern "C" __global__ __aicore__ void block_lstm(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR out_i, GM_ADDR out_cs, GM_ADDR out_f,
    GM_ADDR out_o, GM_ADDR out_ci, GM_ADDR out_co, GM_ADDR out_h, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    __gm__ BlockLstmTilingData* tdp = (__gm__ BlockLstmTilingData*)tiling;
    AscendC::InitSocState();

    (void)seq_len_max;

    const uint32_t B = tdp->batch, I = tdp->inputSize, H = tdp->hiddenSize, T = tdp->timeStep;
    const uint32_t mBlk = tdp->rowsPerBlock;

    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * mBlk;
    if (blockBase >= B) {
        return;
    }

    __gm__ float* ws = (__gm__ float*)workspace;

    AscendC::GlobalTensor<float> xGM, wGM, bGM, h0GM, c0GM, igGM, hAllGM, cAllGM, storeGM;
    AscendC::GlobalTensor<float> wciGM, wcfGM, wcoGM;
    AscendC::GlobalTensor<float> oI, oCs, oF, oO, oCi, oCo, oH;
    xGM.SetGlobalBuffer((__gm__ float*)x);
    wGM.SetGlobalBuffer((__gm__ float*)w);
    bGM.SetGlobalBuffer((__gm__ float*)b);
    h0GM.SetGlobalBuffer((__gm__ float*)h_prev);
    c0GM.SetGlobalBuffer((__gm__ float*)cs_prev);
    igGM.SetGlobalBuffer(ws + tdp->offIgates);
    hAllGM.SetGlobalBuffer(ws + tdp->offHAll);
    cAllGM.SetGlobalBuffer(ws + tdp->offCAll);
    storeGM.SetGlobalBuffer(ws + tdp->offStore);
    wciGM.SetGlobalBuffer((__gm__ float*)wci);
    wcfGM.SetGlobalBuffer((__gm__ float*)wcf);
    wcoGM.SetGlobalBuffer((__gm__ float*)wco);
    oI.SetGlobalBuffer((__gm__ float*)out_i);
    oCs.SetGlobalBuffer((__gm__ float*)out_cs);
    oF.SetGlobalBuffer((__gm__ float*)out_f);
    oO.SetGlobalBuffer((__gm__ float*)out_o);
    oCi.SetGlobalBuffer((__gm__ float*)out_ci);
    oCo.SetGlobalBuffer((__gm__ float*)out_co);
    oH.SetGlobalBuffer((__gm__ float*)out_h);

    const proj::Layout PL(mBlk, tdp->tChunk, tdp->kChunk, I, H, B, T);
    const fwd::Layout L(B, H, T, mBlk);

    if ASCEND_IS_AIC {
        proj::CubeProject(xGM, wGM, bGM, blockBase, PL);
        proj::CubeBoundary();
        AscendC::GlobalTensor<float> wHhT;
        wHhT.SetGlobalBuffer((__gm__ float*)w + (size_t)I * fwd::GATES * H);
        fwd::CubeLoop(wHhT, L);
    }
    if ASCEND_IS_AIV {
        proj::VectorProject(igGM, blockBase, PL);
        proj::VectorBoundary();
        const ch::RowStripe stripe = ch::DrainStripe(L.m, fwd::SPLIT, AscendC::GetSubBlockIdx());
        fwd::VectorLoop(stripe, blockBase, igGM, h0GM, c0GM, hAllGM, cAllGM, storeGM, oCo, 1, L,
                        wciGM, wcfGM, wcoGM,
                        tdp->forgetBias, tdp->cellClip, tdp->usePeephole, tdp->gateOrder);
        AscendC::PipeBarrier<PIPE_ALL>();
        ScatterPlanes(stripe, blockBase, hAllGM, cAllGM, storeGM, oI, oCs, oF, oO, oCi, oH, L,
                      tdp->seqLenMax);
        ClearCoTail(stripe, blockBase, oCo, L, tdp->seqLenMax);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
