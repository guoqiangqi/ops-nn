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

/* GM <-> UB with a REAL (non-C0-aligned) element count. The plain DataCopy
 * expresses lengths in 32-byte blocks and would corrupt any H % c0 != 0 row;
 * DataCopyPad is byte-granular on the GM side, which is exactly what the seven
 * TF outputs (real H) and the x/cs_prev/h_prev reads (real I/H rows) need.
 * UB-side rows still live in padded planes -- the offset within the plane is
 * the caller's business, this helper only moves `n` contiguous elements. */
__aicore__ inline void CopyGmReal(AscendC::GlobalTensor<DTYPE> gm,
                                  AscendC::LocalTensor<DTYPE> ub, uint32_t n)
{
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = n * sizeof(DTYPE);
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(gm, ub, p);
}

/* Phase 0: restage x [T,B,I] -> ws[offPadX] as [T,B,padI], w [I+H,4H] -> ws[offPadW] as
 * [padI+padH, 4*padH], b [4H] -> ws[offPadB] as [4*padH], all tails ZERO-filled.
 * AIV-issued (MTE2 read + MTE3 write), byte-granular DataCopyPad on both sides, so every
 * REAL extent and stride is exact and no access touches bytes beyond the user tensor.
 *
 * Partition: cluster c pads x rows [blockBase, min(blockBase+mBlk, B)) for ALL t -- the same
 * rows its own CubeProject then reads. w/b are written by cluster 0's AIVs only; the phase-0
 * round (VecSignalCube/VecWaitCube vs CubeWaitVec/CubeSignalVec) orders every cube's first
 * w read after that write has landed.
 *
 * The two AIVs of one cluster split the t range (even/odd) so neither does the whole stripe;
 * the subcore with nothing to do still participates in the round, as the flags require. */
__aicore__ inline void PadInputsToWs(AscendC::GlobalTensor<DTYPE> xGM,
                                     AscendC::GlobalTensor<DTYPE> wGM,
                                     AscendC::GlobalTensor<DTYPE> bGM,
                                     __gm__ DTYPE* ws, const BlockLstmTilingData& tdp,
                                     uint32_t blockBase, uint32_t mBlk, uint32_t B,
                                     uint32_t I, uint32_t H, uint32_t padI, uint32_t padH,
                                     uint32_t T)
{
    const uint32_t sub = AscendC::GetSubBlockIdx();
    /* UB staging budget: the largest unit moved is one x row group; rows are copied
     * one t-step stripe at a time (mBlk * padI elems) or, for w, one row (4*padH). */
    const uint32_t xRow = padI;                      // one x row, padded
    const uint32_t wRow = fwd::GATES * padH;         // one w row, padded
    const uint32_t bAll = fwd::GATES * padH;         // whole padded b
    uint32_t stageElems = xRow;
    if (wRow > stageElems) { stageElems = wRow; }
    if (bAll > stageElems) { stageElems = bAll; }
    AscendC::LocalTensor<DTYPE> stage(AscendC::TPosition::VECCALC, 0, stageElems);

    /* ---- x: this cluster's batch stripe, all t, split by subcore parity of t ---- */
    const uint32_t r0 = blockBase;
    const uint32_t r1 = (blockBase + mBlk < B) ? (blockBase + mBlk) : B;
    for (uint32_t t = sub; t < T; t += 2) {
        for (uint32_t r = r0; r < r1; ++r) {
            AscendC::DataCopyExtParams pe;
            pe.blockCount = 1;
            pe.blockLen = I * sizeof(DTYPE);          // REAL row length, bytes
            pe.srcStride = 0;
            pe.dstStride = 0;
            AscendC::DataCopyPad(stage, xGM[(size_t)(t * B + r) * I], pe,
                                 AscendC::DataCopyPadExtParams<DTYPE>());
            AscendC::PipeBarrier<PIPE_ALL>();
            if (padI > I) {
                AscendC::Duplicate<DTYPE>(stage[I], static_cast<DTYPE>(0), padI - I);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyExtParams pw;
            pw.blockCount = 1;
            pw.blockLen = padI * sizeof(DTYPE);       // padded row length, bytes
            pw.srcStride = 0;
            pw.dstStride = 0;
            AscendC::GlobalTensor<DTYPE> padXGM;
            padXGM.SetGlobalBuffer(ws + tdp.offPadX);
            AscendC::DataCopyPad(padXGM[(size_t)(t * B + r) * padI], stage, pw);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    if (blockBase == 0) {
        /* ---- w: [I+H, 4H] -> [padI+padH, 4*padH], subcore 0 does rows, subcore 1 does b ---- */
        if (sub == 0) {
            const uint32_t rowsReal = I + H;
            const uint32_t rowsPad = padI + padH;
            AscendC::GlobalTensor<DTYPE> padWGM;
            padWGM.SetGlobalBuffer(ws + tdp.offPadW);
            for (uint32_t row = 0; row < rowsReal; ++row) {
                AscendC::DataCopyExtParams pe;
                pe.blockCount = 1;
                pe.blockLen = (fwd::GATES * H) * sizeof(DTYPE);   // real row: 4*H bytes
                pe.srcStride = 0;
                pe.dstStride = 0;
                AscendC::DataCopyPad(stage, wGM[(size_t)row * fwd::GATES * H], pe,
                                     AscendC::DataCopyPadExtParams<DTYPE>());
                AscendC::PipeBarrier<PIPE_ALL>();
                if (padH > H) {
                    AscendC::Duplicate<DTYPE>(stage[fwd::GATES * H], static_cast<DTYPE>(0),
                                              (size_t)fwd::GATES * (padH - H));
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyExtParams pw;
                pw.blockCount = 1;
                pw.blockLen = (fwd::GATES * padH) * sizeof(DTYPE);
                pw.srcStride = 0;
                pw.dstStride = 0;
                AscendC::DataCopyPad(padWGM[(size_t)row * fwd::GATES * padH], stage, pw);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (rowsPad > rowsReal) {
                /* pad rows [rowsReal, rowsPad): one zero row, broadcast out */
                AscendC::Duplicate<DTYPE>(stage, static_cast<DTYPE>(0), wRow);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t row = rowsReal; row < rowsPad; ++row) {
                    AscendC::DataCopyExtParams pw2;
                    pw2.blockCount = 1;
                    pw2.blockLen = wRow * sizeof(DTYPE);
                    pw2.srcStride = 0;
                    pw2.dstStride = 0;
                    AscendC::DataCopyPad(padWGM[(size_t)row * fwd::GATES * padH], stage, pw2);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        } else {
            /* ---- b: [4H] -> [4*padH], gate row g at g*padH, zero tail ---- */
            AscendC::GlobalTensor<DTYPE> padBGM;
            padBGM.SetGlobalBuffer(ws + tdp.offPadB);
            for (uint32_t g = 0; g < fwd::GATES; ++g) {
                AscendC::DataCopyExtParams pe;
                pe.blockCount = 1;
                pe.blockLen = H * sizeof(DTYPE);
                pe.srcStride = 0;
                pe.dstStride = 0;
                AscendC::DataCopyPad(stage, bGM[g * H], pe,
                                 AscendC::DataCopyPadExtParams<DTYPE>());
                AscendC::PipeBarrier<PIPE_ALL>();
                if (padH > H) {
                    AscendC::Duplicate<DTYPE>(stage[H], static_cast<DTYPE>(0), padH - H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyExtParams pw;
                pw.blockCount = 1;
                pw.blockLen = padH * sizeof(DTYPE);
                pw.srcStride = 0;
                pw.dstStride = 0;
                AscendC::DataCopyPad(padBGM[g * padH], stage, pw);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

__aicore__ inline void ScatterPlanes(const ch::RowStripe& stripe, uint32_t blockBase,
                                     AscendC::GlobalTensor<DTYPE> hAllGM,
                                     AscendC::GlobalTensor<DTYPE> cAllGM,
                                     AscendC::GlobalTensor<DTYPE> storeGM,
                                     AscendC::GlobalTensor<DTYPE> outI, AscendC::GlobalTensor<DTYPE> outCs,
                                     AscendC::GlobalTensor<DTYPE> outF, AscendC::GlobalTensor<DTYPE> outO,
                                     AscendC::GlobalTensor<DTYPE> outCi, AscendC::GlobalTensor<DTYPE> outH,
                                     const fwd::Layout& L, uint32_t seqLenMax, uint32_t hidReal)
{
    if (stripe.count == 0) {
        return;
    }
    AscendC::LocalTensor<DTYPE> buf(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<DTYPE> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);

    const uint32_t workReal = stripe.count * hidReal;   // REAL elements per plane row-block
    const uint32_t workPad = stripe.count * L.hid;      // padded elements (zero-fill spans)
    const uint32_t gRow = blockBase + stripe.base;
    AscendC::Duplicate<DTYPE>(zero, static_cast<DTYPE>(0), workPad);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<DTYPE> gate[4] = {outI, outF, outCi, outO};

    for (uint32_t t = 0; t < L.steps; ++t) {
        const uint32_t off = (t * L.mAll + gRow) * hidReal;
        const uint32_t sOff = (t * L.mAll + gRow) * fwd::GATES * L.hid;
        const bool live = (t < seqLenMax);

        for (uint32_t g = 0; g < fwd::GATES; ++g) {
            if (live) {
                fwd::LoadGatePlane(buf, storeGM[sOff], stripe.count, L.hid, g);
                AscendC::PipeBarrier<PIPE_ALL>();
                CopyGmReal(gate[g][off], buf, workReal);
            } else {
                CopyGmReal(gate[g][off], zero, workReal);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        const uint32_t hOff = ((t + 1) * L.mAll + gRow) * L.hid;          // padded ws stride
        const uint32_t csOff = (t * L.mAll + gRow) * hidReal;             // real GM stride
        if (live) {
            AscendC::DataCopy(buf, cAllGM[hOff], workPad);
            AscendC::PipeBarrier<PIPE_ALL>();
            CopyGmReal(outCs[csOff], buf, workReal);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(buf, hAllGM[hOff], workPad);
            AscendC::PipeBarrier<PIPE_ALL>();
            CopyGmReal(outH[csOff], buf, workReal);
        } else {
            CopyGmReal(outCs[csOff], zero, workReal);
            CopyGmReal(outH[csOff], zero, workReal);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void ClearCoTail(const ch::RowStripe& stripe, uint32_t blockBase,
                                   AscendC::GlobalTensor<DTYPE> outCo, const fwd::Layout& L,
                                   uint32_t seqLenMax, uint32_t hidReal)
{
    if (stripe.count == 0 || seqLenMax >= L.steps) {
        return;
    }
    AscendC::LocalTensor<DTYPE> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);
    const uint32_t workReal = stripe.count * hidReal;
    const uint32_t gRow = blockBase + stripe.base;
    for (uint32_t t = seqLenMax; t < L.steps; ++t) {
        CopyGmReal(outCo[(t * L.mAll + gRow) * hidReal], zero, workReal);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace

// GEIR tiling debug v3
extern "C" __global__ __aicore__ void block_lstm(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR out_i, GM_ADDR out_cs, GM_ADDR out_f,
    GM_ADDR out_o, GM_ADDR out_ci, GM_ADDR out_co, GM_ADDR out_h, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(BlockLstmTilingData);
    GET_TILING_DATA_WITH_STRUCT(BlockLstmTilingData, tdp, tiling);
    AscendC::InitSocState();

    (void)seq_len_max;

    const uint32_t B = tdp.batch, I = tdp.inputSize, H = tdp.hiddenSize, T = tdp.timeStep;
    const uint32_t padI = tdp.padI, padH = tdp.padH;
    const uint32_t mBlk = tdp.rowsPerBlock;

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

    AscendC::GlobalTensor<DTYPE> xGM, wGM, bGM;
    AscendC::GlobalTensor<DTYPE> h0GM, c0GM, igGM, hAllGM, cAllGM, storeGM;
    AscendC::GlobalTensor<DTYPE> wciGM, wcfGM, wcoGM;
    AscendC::GlobalTensor<DTYPE> oI, oCs, oF, oO, oCi, oCo, oH;
    xGM.SetGlobalBuffer((__gm__ DTYPE*)x);
    wGM.SetGlobalBuffer((__gm__ DTYPE*)w);
    bGM.SetGlobalBuffer((__gm__ DTYPE*)b);
    h0GM.SetGlobalBuffer((__gm__ DTYPE*)h_prev);
    c0GM.SetGlobalBuffer((__gm__ DTYPE*)cs_prev);
    igGM.SetGlobalBuffer(ws + tdp.offIgates);
    hAllGM.SetGlobalBuffer(ws + tdp.offHAll);
    cAllGM.SetGlobalBuffer(ws + tdp.offCAll);
    storeGM.SetGlobalBuffer(ws + tdp.offStore);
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

    const proj::Layout PL(mBlk, tdp.tChunk, tdp.kChunk, padI, padH, B, T);
    const fwd::Layout L(B, padH, T, mBlk);

    if ASCEND_IS_AIV {
        /* Phase 0 (AIV): restage x/w/b into padded workspace copies. The strided GM
         * reads are byte-granular (DataCopyPad), so the REAL extents and strides are
         * honoured exactly, the pad columns/rows are zero-filled, and no load ever
         * reads past the end of a user tensor. Cluster c restages the x rows of its
         * own batch stripe (rows [blockBase, +mBlk)) -- the same partition the
         * projection then reads, so no cluster writes another's bytes. w/b are
         * restaged by cluster 0 only. */
        PadInputsToWs(xGM, wGM, bGM, ws, tdp, blockBase, mBlk, B, I, H, padI, padH, T);
        /* padW/padB are written by cluster 0 but read by EVERY cluster's cube, so the
         * write must be globally visible before any cube starts. Producer flush, then
         * the grid barrier -- the same pair the backward's phase-C reduction uses
         * (SyncAll<true> is a real ~0.3 us grid barrier; AIC returns from it
         * immediately, which is fine because the cube's ordering comes from the
         * per-cluster round below). blockDim is B/mBlk exactly, so every launched
         * AIV arrives at the barrier -- the early return above is unreachable on
         * the op path. */
        {
            AscendC::GlobalTensor<DTYPE> padXGM;
            padXGM.SetGlobalBuffer(ws + tdp.offPadX);
            AscendC::DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(padXGM);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        /* Per-cluster round: the cube may now read padX (this cluster's rows) and
         * padW/padB (globally landed). Every AIV rides it -- the flag is a barrier
         * that needs both subcores. */
        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if ASCEND_IS_AIC {
        /* Cube counterpart of the phase-0 round: wait for the pads, then ack so the
         * AIVs' VecWaitCube returns. */
        sh::CubeWaitVec();
        sh::CubeSignalVec();
        AscendC::GlobalTensor<DTYPE> padXGM, padWGM, padBGM;
        padXGM.SetGlobalBuffer(ws + tdp.offPadX);
        padWGM.SetGlobalBuffer(ws + tdp.offPadW);
        padBGM.SetGlobalBuffer(ws + tdp.offPadB);
        proj::CubeProject(padXGM, padWGM, padBGM, blockBase, PL);
        proj::CubeBoundary();
        AscendC::GlobalTensor<DTYPE> wHhT;
        wHhT.SetGlobalBuffer(ws + tdp.offPadW + (size_t)padI * fwd::GATES * padH);
        fwd::CubeLoop(wHhT, L);
    }
    if ASCEND_IS_AIV {
        proj::VectorProject(igGM, blockBase, PL);
        proj::VectorBoundary();
        const ch::RowStripe stripe = ch::DrainStripe(L.m, fwd::SPLIT, AscendC::GetSubBlockIdx());
        fwd::VectorLoop(stripe, blockBase, igGM, h0GM, c0GM, hAllGM, cAllGM, storeGM, oCo, 1, L,
                        wciGM, wcfGM, wcoGM,
                        tdp.forgetBias, tdp.cellClip, tdp.usePeephole, tdp.gateOrder, H);
        AscendC::PipeBarrier<PIPE_ALL>();
        ScatterPlanes(stripe, blockBase, hAllGM, cAllGM, storeGM, oI, oCs, oF, oO, oCi, oH, L,
                      tdp.seqLenMax, H);
        ClearCoTail(stripe, blockBase, oCo, L, tdp.seqLenMax, H);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
