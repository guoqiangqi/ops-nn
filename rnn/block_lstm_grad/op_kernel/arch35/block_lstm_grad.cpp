/*!
 * \file block_lstm_grad.cpp
 * \brief Kernel entry for unified TF BlockLSTMGrad (V1+V2) -- fp32/fp16, ONE launch, Ascend 950PR.
 *
 *   phase 0  pad restage: x/w/peep/gates/cs_prev/h_prev/grads -> zero-padded ws copies
 *   phase A  reverse recurrence -> dG, dh/dcs carries, db accumulated in UB
 *   phase B  dX = dG @ w[0:I]^T
 *   phase C  dW += xh^T @ dG  (workspace partial + SyncAll<true> + deterministic sum)
 *
 * V1+V2 unified via gate_order attribute. Peephole gradients are computed when use_peephole=true.
 * cell_clip derivative is deliberately ignored (reproduces TF's own inconsistency).
 *
 * DETERMINISTIC REDUCTION: w_grad, b_grad, and peephole grads are written as per-cluster partials
 * to workspace. After all AIVs finish, SyncAll<true>() syncs only AIVs across clusters (AIC is
 * not involved -- it returns immediately from SyncAll<true>()). Cluster 0's AIV-0 then reads all
 * partials and sums them in a fixed order, producing a deterministic result. This replaces the
 * non-deterministic atomic-add approach.
 *
 * TF PARITY / ODD SHAPES: the op accepts ANY I and H. Phase 0 restages every REAL-extent user
 * input into a zero-padded workspace copy (padI/padH = extents rounded up to the dtype's C0),
 * byte-granular on the read side so no access crosses a tensor end; the whole compute then runs
 * in padded units; the eight GM outputs are written back at REAL extents, byte-granular on the
 * write side. The pad columns are zero and the weights' pad columns are zero, so every gate
 * gradient's pad lane is exactly zero and nothing leaks across the pad boundary.
 */
#include "block_lstm_grad_impl.h"
#ifdef KERNEL_USE_FP16
using DTYPE = half;
#else
using DTYPE = float;
#endif

namespace {

/* Byte-granular GM->UB read of n REAL elements (pads tails itself with zeros via the caller's
 * Duplicate). 4-arg pad form; DataCopyPadExtParams{} = no auto padding, byte units. */
__aicore__ inline void PadIn(AscendC::LocalTensor<DTYPE> ub,
                             const AscendC::GlobalTensor<DTYPE>& gm, uint32_t n)
{
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = n * sizeof(DTYPE);
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(ub, gm, p, AscendC::DataCopyPadExtParams<DTYPE>());
}

/* Byte-granular UB->GM write of n elements at a REAL-strided GM offset. */
__aicore__ inline void PadOut(AscendC::GlobalTensor<DTYPE> gm,
                              const AscendC::LocalTensor<DTYPE>& ub, uint32_t n)
{
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = n * sizeof(DTYPE);
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(gm, ub, p);
}

/* One [T,B,W] plane -> padded ws copy, this cluster's rows [r0,r1), this subcore's t parity.
 * A plain function, NOT a lambda: bisheng's device pass does not accept lambdas here. */
__aicore__ inline void PadTBW(__gm__ DTYPE* ws, uint32_t off, AscendC::GlobalTensor<DTYPE> src,
                              uint32_t wReal, uint32_t wPad, uint32_t sub, uint32_t r0,
                              uint32_t r1, uint32_t T, uint32_t B,
                              AscendC::LocalTensor<DTYPE>& stage)
{
    AscendC::GlobalTensor<DTYPE> dst;
    dst.SetGlobalBuffer(ws + off);
    for (uint32_t t = sub; t < T; t += 2) {
        for (uint32_t r = r0; r < r1; ++r) {
            PadIn(stage, src[(size_t)(t * B + r) * wReal], wReal);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (wPad > wReal) {
                AscendC::Duplicate<DTYPE>(stage[wReal], static_cast<DTYPE>(0), wPad - wReal);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            PadOut(dst[(size_t)(t * B + r) * wPad], stage, wPad);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

/* Phase 0: restage this cluster's share of the REAL inputs into padded ws copies.
 *
 * Partition (no two AIVs write the same byte):
 *   - [T,B,*] tensors (x, the 7 gate planes, cs_grad, h_grad): cluster c pads rows
 *     [blockBase, blockBase+mBlk) of every t; the two subcores split the t range by parity.
 *   - [B,*] tensors (cs_prev, h_prev): same row range, t==0 only; subcore parity of r instead.
 *   - w [I+H,4H] and peep [3,H]: cluster 0 only, sub0 does w, sub1 does peep.
 * Each plane row is read with its REAL length, the tail is zeroed in UB, and the padded row is
 * written with a byte-granular burst -- no access ever touches bytes past the user tensor. */
__aicore__ inline void PadGradInputs(__gm__ DTYPE* ws, const BlockLstmGradTilingData& tdp,
                                     uint32_t cluster, uint32_t sub, uint32_t blockBase,
                                     uint32_t mBlk, uint32_t B, uint32_t I, uint32_t H,
                                     uint32_t padI, uint32_t padH, uint32_t T,
                                     AscendC::GlobalTensor<DTYPE> xGM,
                                     AscendC::GlobalTensor<DTYPE> wGM,
                                     AscendC::GlobalTensor<DTYPE> wciGM,
                                     AscendC::GlobalTensor<DTYPE> wcfGM,
                                     AscendC::GlobalTensor<DTYPE> wcoGM,
                                     AscendC::GlobalTensor<DTYPE> in_i,
                                     AscendC::GlobalTensor<DTYPE> in_f,
                                     AscendC::GlobalTensor<DTYPE> in_o,
                                     AscendC::GlobalTensor<DTYPE> in_ci,
                                     AscendC::GlobalTensor<DTYPE> in_co,
                                     AscendC::GlobalTensor<DTYPE> in_h,
                                     AscendC::GlobalTensor<DTYPE> in_cs,
                                     AscendC::GlobalTensor<DTYPE> csGradGM,
                                     AscendC::GlobalTensor<DTYPE> hGradGM,
                                     AscendC::GlobalTensor<DTYPE> csPrevGM,
                                     AscendC::GlobalTensor<DTYPE> hPrevGM)
{
    const uint32_t r0 = blockBase;
    const uint32_t r1 = (blockBase + mBlk < B) ? (blockBase + mBlk) : B;
    const uint32_t wRow = GATES * padH;               // padded w row length
    uint32_t stageElems = (padI > padH) ? padI : padH;
    if (wRow > stageElems) { stageElems = wRow; }
    AscendC::LocalTensor<DTYPE> stage(AscendC::TPosition::VECCALC, 0, stageElems);

    /* the 7 forward gate planes live in ONE padded region [7, T, B, padH], internal order
     * i, f, o, ci, co, h, cs (the order RecVector consumes them in). */
    const uint32_t gateT = (size_t)T * B * padH;
    PadTBW(ws, tdp.offPadX, xGM, I, padI, sub, r0, r1, T, B, stage);
    PadTBW(ws, tdp.offPadGates + 0 * gateT, in_i, H, padH, sub, r0, r1, T, B, stage);
    PadTBW(ws, tdp.offPadGates + 1 * gateT, in_f, H, padH, sub, r0, r1, T, B, stage);
    PadTBW(ws, tdp.offPadGates + 2 * gateT, in_o, H, padH, sub, r0, r1, T, B, stage);
    PadTBW(ws, tdp.offPadGates + 3 * gateT, in_ci, H, padH, sub, r0, r1, T, B, stage);
    PadTBW(ws, tdp.offPadGates + 4 * gateT, in_co, H, padH, sub, r0, r1, T, B, stage);
    PadTBW(ws, tdp.offPadGates + 5 * gateT, in_h, H, padH, sub, r0, r1, T, B, stage);
    PadTBW(ws, tdp.offPadGates + 6 * gateT, in_cs, H, padH, sub, r0, r1, T, B, stage);
    PadTBW(ws, tdp.offPadCsG, csGradGM, H, padH, sub, r0, r1, T, B, stage);
    PadTBW(ws, tdp.offPadHG, hGradGM, H, padH, sub, r0, r1, T, B, stage);

    /* [B, H] pair, rows split by subcore parity */
    {
        AscendC::GlobalTensor<DTYPE> dstC, dstH;
        dstC.SetGlobalBuffer(ws + tdp.offPadCsP);
        dstH.SetGlobalBuffer(ws + tdp.offPadHp);
        for (uint32_t r = r0 + sub; r < r1; r += 2) {
            PadIn(stage, csPrevGM[(size_t)r * H], H);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (padH > H) {
                AscendC::Duplicate<DTYPE>(stage[H], static_cast<DTYPE>(0), padH - H);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            PadOut(dstC[(size_t)r * padH], stage, padH);
            AscendC::PipeBarrier<PIPE_ALL>();

            PadIn(stage, hPrevGM[(size_t)r * H], H);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (padH > H) {
                AscendC::Duplicate<DTYPE>(stage[H], static_cast<DTYPE>(0), padH - H);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            PadOut(dstH[(size_t)r * padH], stage, padH);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    if (blockBase == 0) {
        if (sub == 0) {
            /* w: [I+H, 4H] -> [padI+padH, 4*padH] */
            AscendC::GlobalTensor<DTYPE> dst;
            dst.SetGlobalBuffer(ws + tdp.offPadW);
            const uint32_t rowsReal = I + H;
            const uint32_t rowsPad = padI + padH;
            for (uint32_t row = 0; row < rowsReal; ++row) {
                PadIn(stage, wGM[(size_t)row * GATES * H], GATES * H);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (padH > H) {
                    AscendC::Duplicate<DTYPE>(stage[GATES * H], static_cast<DTYPE>(0),
                                              (size_t)GATES * (padH - H));
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                PadOut(dst[(size_t)row * wRow], stage, wRow);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (rowsPad > rowsReal) {
                AscendC::Duplicate<DTYPE>(stage, static_cast<DTYPE>(0), wRow);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t row = rowsReal; row < rowsPad; ++row) {
                    PadOut(dst[(size_t)row * wRow], stage, wRow);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        } else {
            /* peephole weights: [3, H] -> [3, padH] */
            const AscendC::GlobalTensor<DTYPE>* src[3] = {&wciGM, &wcfGM, &wcoGM};
            AscendC::GlobalTensor<DTYPE> dst;
            dst.SetGlobalBuffer(ws + tdp.offPadPeep);
            for (uint32_t p = 0; p < 3; ++p) {
                PadIn(stage, *src[p], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (padH > H) {
                    AscendC::Duplicate<DTYPE>(stage[H], static_cast<DTYPE>(0), padH - H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                PadOut(dst[p * padH], stage, padH);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

}   // namespace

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
     * the framework feeds it real data (GEIR); under a raw kernel launch tiling gets shape dicts
     * only and silently falls back to T, which computes T reverse-recurrence steps instead of
     * seq_len_max -- an exponential-amplitude error, not a rounding one. Read the scalar here and
     * clamp to [0, T). Both the AIC and every AIV execute this load; it is read-only, and every
     * later use of the sequence length goes through Layout::seqMax, so one override covers all
     * three phases. */
    {
        const int64_t slm = *(reinterpret_cast<__gm__ int64_t*>(seq_len_max));
        if (slm >= 0 && slm < static_cast<int64_t>(tdp.timeStep)) {
            tdp.seqLenMax = static_cast<uint32_t>(slm);
        }
    }

    const uint32_t I = tdp.inputSize, H = tdp.hiddenSize, B = tdp.batch;
    const uint32_t padI = tdp.padI, padH = tdp.padH;

    const blg::Layout L(B, padI, padH, tdp.timeStep, tdp.seqLenMax,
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

    /* REAL user tensors -- read ONLY by phase 0 (PadGradInputs), never by a compute phase. */
    AscendC::GlobalTensor<DTYPE> xReal, csPrevReal, hPrevReal, wReal, wciReal, wcfReal, wcoReal;
    AscendC::GlobalTensor<DTYPE> iReal, fReal, oReal, ciReal, coReal, hReal, csReal;
    AscendC::GlobalTensor<DTYPE> csGradReal, hGradReal;
    xReal.SetGlobalBuffer((__gm__ DTYPE*)x);
    csPrevReal.SetGlobalBuffer((__gm__ DTYPE*)cs_prev);
    hPrevReal.SetGlobalBuffer((__gm__ DTYPE*)h_prev);
    wReal.SetGlobalBuffer((__gm__ DTYPE*)w);
    wciReal.SetGlobalBuffer((__gm__ DTYPE*)wci);
    wcfReal.SetGlobalBuffer((__gm__ DTYPE*)wcf);
    wcoReal.SetGlobalBuffer((__gm__ DTYPE*)wco);
    iReal.SetGlobalBuffer((__gm__ DTYPE*)in_i);
    fReal.SetGlobalBuffer((__gm__ DTYPE*)in_f);
    oReal.SetGlobalBuffer((__gm__ DTYPE*)in_o);
    ciReal.SetGlobalBuffer((__gm__ DTYPE*)in_ci);
    coReal.SetGlobalBuffer((__gm__ DTYPE*)in_co);
    hReal.SetGlobalBuffer((__gm__ DTYPE*)in_h);
    csReal.SetGlobalBuffer((__gm__ DTYPE*)in_cs);
    csGradReal.SetGlobalBuffer((__gm__ DTYPE*)cs_grad);
    hGradReal.SetGlobalBuffer((__gm__ DTYPE*)h_grad);

    /* PADDED workspace copies -- what every compute phase actually reads. */
    {
        const uint32_t gateT = (size_t)tdp.timeStep * B * padH;
        dgGM.SetGlobalBuffer(ws + tdp.offDg);
        xhTGM.SetGlobalBuffer(ws + tdp.offXhT + (size_t)cluster * (padI + padH) * L.kTot);
        xGM.SetGlobalBuffer(ws + tdp.offPadX);
        fiGM.SetGlobalBuffer(ws + tdp.offPadGates + 0 * gateT);          // i
        ffGM.SetGlobalBuffer(ws + tdp.offPadGates + 1 * gateT);          // f
        foGM.SetGlobalBuffer(ws + tdp.offPadGates + 2 * gateT);          // o
        fciGM.SetGlobalBuffer(ws + tdp.offPadGates + 3 * gateT);         // ci
        fcoGM.SetGlobalBuffer(ws + tdp.offPadGates + 4 * gateT);         // co
        fhGM.SetGlobalBuffer(ws + tdp.offPadGates + 5 * gateT);          // h
        fcsGM.SetGlobalBuffer(ws + tdp.offPadGates + 6 * gateT);         // cs
        csGradGM.SetGlobalBuffer(ws + tdp.offPadCsG);
        hGradGM.SetGlobalBuffer(ws + tdp.offPadHG);
        csPrevGM.SetGlobalBuffer(ws + tdp.offPadCsP);
        hPrevGM.SetGlobalBuffer(ws + tdp.offPadHp);
        wGM.SetGlobalBuffer(ws + tdp.offPadW);
        wciGM.SetGlobalBuffer(ws + tdp.offPadPeep);
        wcfGM.SetGlobalBuffer(ws + tdp.offPadPeep + padH);
        wcoGM.SetGlobalBuffer(ws + tdp.offPadPeep + 2 * padH);
    }

    /* REAL GM outputs. */
    oXGM.SetGlobalBuffer((__gm__ DTYPE*)x_grad);
    oCspGM.SetGlobalBuffer((__gm__ DTYPE*)cs_prev_grad);
    oHpGM.SetGlobalBuffer((__gm__ DTYPE*)h_prev_grad);
    oWGM.SetGlobalBuffer((__gm__ DTYPE*)w_grad);
    oBGM.SetGlobalBuffer((__gm__ DTYPE*)b_grad);
    oWciG.SetGlobalBuffer((__gm__ DTYPE*)wci_grad);
    oWcfG.SetGlobalBuffer((__gm__ DTYPE*)wcf_grad);
    oWcoG.SetGlobalBuffer((__gm__ DTYPE*)wco_grad);

    wParGM.SetGlobalBuffer(ws + tdp.offWPar + (size_t)cluster * (padI + padH) * L.n4);

    AscendC::LocalTensor<DTYPE> cUB(AscendC::TPosition::VECOUT, L.recCub, L.rowsMax * L.hid);

    if ASCEND_IS_AIV {
        /* Phase 0: padded restage. padW/padPeep are written by cluster 0 but read by every
         * cluster's cube, so the write must be globally visible before any cube starts --
         * producer flush + grid barrier (the same pair phase C's reduction relies on), then
         * the per-cluster round that gates the cube's first w read. blockDim is B/mBlk
         * exactly, so every launched AIV arrives at the barrier. */
        const uint32_t sub = AscendC::GetSubBlockIdx();
        PadGradInputs(ws, tdp, cluster, sub, blockBase, L.mBlk, B, I, H, padI, padH, tdp.timeStep,
                      xReal, wReal, wciReal, wcfReal, wcoReal, iReal, fReal, oReal, ciReal, coReal,
                      hReal, csReal, csGradReal, hGradReal, csPrevReal, hPrevReal);
        {
            AscendC::GlobalTensor<DTYPE> padXGM;
            padXGM.SetGlobalBuffer(ws + tdp.offPadX);
            AscendC::DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(padXGM);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        /* Producer round pairing the cube's post-pad wait below: V2C is a barrier that needs
         * BOTH subcores, so every AIV rides it. One extra round on each side, before the
         * phases' own per-step rounds -- counts stay paired. */
        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if ASCEND_IS_AIC {
        sh::CubeWaitVec();
        sh::CubeSignalVec();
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
                       tdp.usePeephole, tdp.gateOrder, H);

        if (L.seqMax < L.steps) {
            /* x_grad rows beyond seq_len_max are zero (TF semantics); REAL I per row. */
            const ch::RowStripe st = ch::DrainStripe(L.mBlk, blg::SPLIT, sub);
            for (uint32_t t = L.seqMax; t < L.steps; ++t) {
                for (uint32_t r = 0; r < st.count; ++r) {
                    PadOut(oXGM[(size_t)((t * L.mAll + blockBase + st.base + r) * I)], zbuf, I);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        blg::DxVector(oXGM, blockBase, sub, L, I);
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
                PadOut(oWciG, zero, H);
                PadOut(oWcfG, zero, H);
                PadOut(oWcoG, zero, H);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
