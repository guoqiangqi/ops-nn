/*!
 * \file block_lstm.cpp
 * \brief Kernel entry for unified TF BlockLSTM (V1+V2) -- forward, one launch.
 *
 *   phase A   igates = x @ w[0:I] + b            (input projection)
 *   phase B   the whole T-step recurrence        (forward loop)
 *   phase C   scatter into the seven TF planes
 *
 * V1+V2 unified via gate_order attribute: "icfo" (V1) / "ifco" (V2).
 * Supports peephole, forget_bias, cell_clip.
 */
#include "block_lstm_impl.h"
#ifdef KERNEL_USE_FP16
using DTYPE = half;
#else
using DTYPE = float;
#endif

namespace {

__aicore__ inline void ScatterPlanes(const ch::RowStripe& stripe, uint32_t blockBase,
                                     AscendC::GlobalTensor<DTYPE> hAllGM,
                                     AscendC::GlobalTensor<DTYPE> cAllGM,
                                     AscendC::GlobalTensor<DTYPE> storeGM,
                                     AscendC::GlobalTensor<DTYPE> outI, AscendC::GlobalTensor<DTYPE> outCs,
                                     AscendC::GlobalTensor<DTYPE> outF, AscendC::GlobalTensor<DTYPE> outO,
                                     AscendC::GlobalTensor<DTYPE> outCi, AscendC::GlobalTensor<DTYPE> outH,
                                     const fwd::Layout& L, uint32_t seqLenMax)
{
    if (stripe.count == 0) {
        return;
    }
    AscendC::LocalTensor<DTYPE> buf(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<DTYPE> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);

    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;
    AscendC::Duplicate<DTYPE>(zero, static_cast<DTYPE>(0), work);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<DTYPE> gate[4] = {outI, outF, outCi, outO};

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
                                   AscendC::GlobalTensor<DTYPE> outCo, const fwd::Layout& L,
                                   uint32_t seqLenMax)
{
    if (stripe.count == 0 || seqLenMax >= L.steps) {
        return;
    }
    AscendC::LocalTensor<DTYPE> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);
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

    __gm__ DTYPE* ws = (__gm__ DTYPE*)workspace;

    AscendC::GlobalTensor<DTYPE> xGM, wGM, bGM
    AscendC::GlobalTensor<float> bBiasGM, h0GM, c0GM, igGM, hAllGM, cAllGM, storeGM;
    AscendC::GlobalTensor<float> bBiasGM;
    AscendC::GlobalTensor<DTYPE> wciGM, wcfGM, wcoGM;
    AscendC::GlobalTensor<DTYPE> oI, oCs, oF, oO, oCi, oCo, oH;
    AscendC::GlobalTensor<float> bBiasGM;
    xGM.SetGlobalBuffer((__gm__ DTYPE*)x);
    wGM.SetGlobalBuffer((__gm__ DTYPE*)w);
    bGM.SetGlobalBuffer((__gm__ DTYPE*)b);
    bBiasGM.SetGlobalBuffer((__gm__ float*)b);
    bBiasGM.SetGlobalBuffer((__gm__ float*)b);
    bBiasGM.SetGlobalBuffer((__gm__ float*)b);
    h0GM.SetGlobalBuffer((__gm__ DTYPE*)h_prev);
    c0GM.SetGlobalBuffer((__gm__ DTYPE*)cs_prev);
    igGM.SetGlobalBuffer(ws + tdp->offIgates);
    hAllGM.SetGlobalBuffer(ws + tdp->offHAll);
    cAllGM.SetGlobalBuffer(ws + tdp->offCAll);
    storeGM.SetGlobalBuffer(ws + tdp->offStore);
    wciGM.SetGlobalBuffer((__gm__ DTYPE*)wci);
    wcfGM.SetGlobalBuffer((__gm__ DTYPE*)wcf);
    wcoGM.SetGlobalBuffer((__gm__ DTYPE*)wco);
    oI.SetGlobalBuffer((__gm__ DTYPE*)out_i);
    oCs.SetGlobalBuffer((__gm__ DTYPE*)out_cs);
    oF.SetGlobalBuffer((__gm__ DTYPE*)out_f);
    oO.SetGlobalBuffer((__gm__ DTYPE*)out_o);
    oCi.SetGlobalBuffer((__gm__ DTYPE*)out_ci);
    oCo.SetGlobalBuffer((__gm__ DTYPE*)out_co);
    oH.SetGlobalBuffer((__gm__ DTYPE*)out_h);

    const proj::Layout PL(mBlk, tdp->tChunk, tdp->kChunk, I, H, B, T);
    const fwd::Layout L(B, H, T, mBlk);

    if ASCEND_IS_AIC {
        proj::CubeProject(xGM, wGM, bBiasGM, blockBase, PL);
        proj::CubeBoundary();
        AscendC::GlobalTensor<DTYPE> wHhT;
        wHhT.SetGlobalBuffer((__gm__ DTYPE*)w + (size_t)I * fwd::GATES * H);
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
