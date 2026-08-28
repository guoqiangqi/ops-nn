/*!
 * \file block_lstm_grad.cpp
 * \brief Kernel entry for unified TF BlockLSTMGrad (V1+V2) -- fp32, ONE launch, Ascend 950PR.
 *
 *   phase A   reverse recurrence -> dG, dh/dcs carries, db accumulated in UB   blstm_grad_impl.h
 *   phase B   dX = dG @ w[0:I]^T                                              blstm_grad_impl.h
 *   phase C   dW += xh^T @ dG  (workspace partial + SyncAll<true> + deterministic sum)
 *
 * V1+V2 unified via gate_order attribute. Peephole gradients are computed when use_peephole=true.
 * cell_clip derivative is deliberately ignored (reproduces TF's own inconsistency).
 *
 * DETERMINISTIC REDUCTION: w_grad, b_grad, and peephole grads are written as per-cluster partials
 * to workspace. After all AIVs finish, SyncAll<true>() syncs only AIVs across clusters (AIC is
 * not involved -- it returns immediately from SyncAll<true>). Cluster 0's AIV-0 then reads all
 * partials and sums them in a fixed order, producing a deterministic result. This replaces the
 * non-deterministic atomic-add approach.
 */
#include "block_lstm_grad_impl.h"
#ifdef KERNEL_USE_FP16
using DTYPE = half;
#else
using DTYPE = float;
#endif

extern "C" __global__ __aicore__ void block_lstm_grad(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR in_i, GM_ADDR in_cs, GM_ADDR in_f, GM_ADDR in_o,
    GM_ADDR in_ci, GM_ADDR in_co, GM_ADDR in_h, GM_ADDR cs_grad, GM_ADDR h_grad, GM_ADDR x_grad,
    GM_ADDR cs_prev_grad, GM_ADDR h_prev_grad, GM_ADDR w_grad, GM_ADDR wci_grad, GM_ADDR wcf_grad,
    GM_ADDR wco_grad, GM_ADDR b_grad, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(BlockLstmGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(BlockLstmGradTilingData, tdp, tiling);
    AscendC::InitSocState();

    (void)b;

    /* seq_len_max is authoritative ON DEVICE. The tiling side only sees the tensor's VALUE when
     * the framework feeds it real data (aclnn / GEIR); under a raw kernel launch tiling gets
     * shape dicts only and silently falls back to T, which computes T reverse-recurrence steps
     * instead of seq_len_max -- an exponential-amplitude error, not a rounding one. Read the
     * scalar here and clamp to [0, T). Both the AIC and every AIV execute this load; it is
     * read-only, and every later use of the sequence length goes through Layout::seqMax, so one
     * override covers all three phases. */
    {
        const int64_t slm = *(reinterpret_cast<__gm__ int64_t*>(seq_len_max));
        if (slm >= 0 && slm < static_cast<int64_t>(tdp.timeStep)) {
            tdp.seqLenMax = static_cast<uint32_t>(slm);
        }
    }

    const blg::Layout L(tdp.batch, tdp.inputSize, tdp.hiddenSize, tdp.timeStep, tdp.seqLenMax,
                        tdp.rowsPerBlock, tdp.tChunkX, tdp.iChunk, tdp.tChunkW, tdp.jChunk);

    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * L.mBlk;
    if (blockBase >= L.b) {
        return;
    }

    __gm__ DTYPE* ws = (__gm__ DTYPE*)workspace;

    AscendC::GlobalTensor<DTYPE> xGM, csPrevGM, hPrevGM, wGM, fiGM, fcsGM, ffGM, foGM, fciGM, fcoGM,
        fhGM, csGradGM, hGradGM, dgGM, xhTGM, oXGM, oCspGM, oHpGM, oWGM, oBGM;
    AscendC::GlobalTensor<DTYPE> wciGM, wcfGM, wcoGM, oWciG, oWcfG, oWcoG;
    AscendC::GlobalTensor<DTYPE> wParGM, bParGM;
    xGM.SetGlobalBuffer((__gm__ DTYPE*)x);
    csPrevGM.SetGlobalBuffer((__gm__ DTYPE*)cs_prev);
    hPrevGM.SetGlobalBuffer((__gm__ DTYPE*)h_prev);
    wGM.SetGlobalBuffer((__gm__ DTYPE*)w);
    wciGM.SetGlobalBuffer((__gm__ DTYPE*)wci);
    wcfGM.SetGlobalBuffer((__gm__ DTYPE*)wcf);
    wcoGM.SetGlobalBuffer((__gm__ DTYPE*)wco);
    fiGM.SetGlobalBuffer((__gm__ DTYPE*)in_i);
    fcsGM.SetGlobalBuffer((__gm__ DTYPE*)in_cs);
    ffGM.SetGlobalBuffer((__gm__ DTYPE*)in_f);
    foGM.SetGlobalBuffer((__gm__ DTYPE*)in_o);
    fciGM.SetGlobalBuffer((__gm__ DTYPE*)in_ci);
    fcoGM.SetGlobalBuffer((__gm__ DTYPE*)in_co);
    fhGM.SetGlobalBuffer((__gm__ DTYPE*)in_h);
    csGradGM.SetGlobalBuffer((__gm__ DTYPE*)cs_grad);
    hGradGM.SetGlobalBuffer((__gm__ DTYPE*)h_grad);
    dgGM.SetGlobalBuffer(ws + tdp.offDg);
    xhTGM.SetGlobalBuffer(ws + tdp.offXhT + (size_t)cluster * (L.in + L.hid) * L.kTot);
    oXGM.SetGlobalBuffer((__gm__ DTYPE*)x_grad);
    oCspGM.SetGlobalBuffer((__gm__ DTYPE*)cs_prev_grad);
    oHpGM.SetGlobalBuffer((__gm__ DTYPE*)h_prev_grad);
    oWGM.SetGlobalBuffer((__gm__ DTYPE*)w_grad);
    oBGM.SetGlobalBuffer((__gm__ DTYPE*)b_grad);
    oWciG.SetGlobalBuffer((__gm__ DTYPE*)wci_grad);
    oWcfG.SetGlobalBuffer((__gm__ DTYPE*)wcf_grad);
    oWcoG.SetGlobalBuffer((__gm__ DTYPE*)wco_grad);

    wParGM.SetGlobalBuffer(ws + tdp.offWPar + (size_t)cluster * (L.in + L.hid) * L.n4);

    AscendC::LocalTensor<DTYPE> cUB(AscendC::TPosition::VECOUT, L.recCub, L.rowsMax * L.hid);

    if ASCEND_IS_AIC {
#ifndef BLG_ONLY_C
        blg::RecCube(wGM, cUB, L, tdp.gateOrder);
        blg::DxCube(wGM, dgGM, blockBase, L, tdp.gateOrder);
#endif
        blg::DwCube(xhTGM, dgGM, blockBase, L);
    }
    if ASCEND_IS_AIV {
        const uint32_t sub = AscendC::GetSubBlockIdx();
        bParGM.SetGlobalBuffer(ws + tdp.offBPar + (size_t)(cluster * 2 + sub) * L.n4);
        AscendC::LocalTensor<DTYPE> dbAcc(AscendC::TPosition::VECCALC, L.db, L.n4);
        AscendC::LocalTensor<DTYPE> zbuf(AscendC::TPosition::VECCALC, L.zbuf, L.in);
        AscendC::Duplicate<DTYPE>(dbAcc, static_cast<DTYPE>(0), L.n4);
        AscendC::Duplicate<DTYPE>(zbuf, static_cast<DTYPE>(0), L.in);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::GlobalTensor<DTYPE> peepParGM;
        if (tdp.usePeephole) {
            const size_t peepOff = (size_t)(cluster * 2 + sub) * 3 * L.hid;
            oWciG.SetGlobalBuffer(ws + tdp.offPeepPar + peepOff);
            oWcfG.SetGlobalBuffer(ws + tdp.offPeepPar + peepOff + L.hid);
            oWcoG.SetGlobalBuffer(ws + tdp.offPeepPar + peepOff + 2 * L.hid);
            AscendC::LocalTensor<DTYPE> zero(AscendC::TPosition::VECCALC, L.t3, L.hid);
            AscendC::Duplicate<DTYPE>(zero, static_cast<DTYPE>(0), L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(oWciG, zero, L.hid);
            AscendC::DataCopy(oWcfG, zero, L.hid);
            AscendC::DataCopy(oWcoG, zero, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

#ifndef BLG_ONLY_C
        blg::RecVector(cUB, ch::DrainStripe(L.mBlk, blg::SPLIT, sub), blockBase, fiGM, fcsGM, ffGM,
                       foGM, fciGM, fcoGM, csPrevGM, csGradGM, hGradGM, dgGM, oCspGM, oHpGM, L,
                       wciGM, wcfGM, wcoGM, oWciG, oWcfG, oWcoG,
                       tdp.usePeephole, tdp.gateOrder);

        if (L.seqMax < L.steps) {
            const ch::RowStripe st = ch::DrainStripe(L.mBlk, blg::SPLIT, sub);
            for (uint32_t t = L.seqMax; t < L.steps; ++t) {
                for (uint32_t r = 0; r < st.count; ++r) {
                    AscendC::DataCopy(oXGM[((t * L.mAll + blockBase + st.base + r) * L.in)], zbuf,
                                      L.in);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        blg::DxVector(oXGM, blockBase, sub, L);
#endif
        blg::BuildXhT(xGM, hPrevGM, fhGM, xhTGM, ch::DrainStripe(L.mBlk, blg::SPLIT, sub), blockBase,
                      L);
        blg::DwVector(wParGM, sub, L, tdp.gateOrder);

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(bParGM, dbAcc, L.n4);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dgGM);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::SyncAll<true>();

        if (cluster == 0 && sub == 0) {
            AscendC::GlobalTensor<DTYPE> wsGM;
            wsGM.SetGlobalBuffer(ws);
            blg::ReduceWGrad(oWGM, wsGM, tdp, L);
            blg::ReduceBGrad(oBGM, wsGM, tdp, L);
            if (tdp.usePeephole) {
                blg::ReducePeepGrad((__gm__ DTYPE*)wci_grad, (__gm__ DTYPE*)wcf_grad,
                                    (__gm__ DTYPE*)wco_grad, wsGM, tdp, L);
            } else {
                AscendC::LocalTensor<DTYPE> zero(AscendC::TPosition::VECCALC, L.db, L.hid);
                AscendC::Duplicate<DTYPE>(zero, static_cast<DTYPE>(0), L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                oWciG.SetGlobalBuffer((__gm__ DTYPE*)wci_grad);
                oWcfG.SetGlobalBuffer((__gm__ DTYPE*)wcf_grad);
                oWcoG.SetGlobalBuffer((__gm__ DTYPE*)wco_grad);
                AscendC::DataCopy(oWciG, zero, L.hid);
                AscendC::DataCopy(oWcfG, zero, L.hid);
                AscendC::DataCopy(oWcoG, zero, L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
