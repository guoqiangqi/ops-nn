/*!
 * \file block_lstm.cpp
 * \brief Kernel entry for unified TF BlockLSTM (V1+V2) -- forward, one launch.
 *
 *   phase 0   pad restage: x/w/b -> zero-padded workspace copies (any I/H)
 *   phase A   igates = x @ w[0:I] + b            (input projection)
 *   phase B   the whole T-step recurrence        (forward loop)
 *   phase C   scatter into the seven TF planes
 *
 * V1+V2 unified via gate_order attribute: "icfo" (V1) / "ifco" (V2).
 * Supports peephole, forget_bias, cell_clip.
 *
 * ⚠ SINGLE TU, TWO DTYPES, RUNTIME DISPATCH -- the layer_norm_v3 / dynamic_rnn style.
 * The tiling side encodes the input dtype into the tiling key (1 = fp16, 0 = fp32,
 * see block_lstm_tiling.cpp); this entry decodes it and instantiates block_lstm_impl<T>
 * exactly once per dtype. No build-system dtype macros, no *_fp16.cpp twin TU.
 */
#include "block_lstm_impl.h"

namespace {

/* Forward declarations: the helpers below are defined after the driver that calls
 * them; two-phase lookup needs them visible at the template definition point. */
template <typename T>
__aicore__ inline void PadInputsToWs(AscendC::GlobalTensor<T> xGM,
                                     AscendC::GlobalTensor<T> wGM,
                                     AscendC::GlobalTensor<T> bGM,
                                     __gm__ T* ws, const BlockLstmTilingData& tdp,
                                     uint32_t blockBase, uint32_t mBlk, uint32_t B,
                                     uint32_t I, uint32_t H, uint32_t padI, uint32_t padH,
                                     uint32_t Tsteps);
template <typename T>
__aicore__ inline void ScatterPlanes(const ch::RowStripe& stripe, uint32_t blockBase,
                                     AscendC::GlobalTensor<T> hAllGM,
                                     AscendC::GlobalTensor<T> cAllGM,
                                     AscendC::GlobalTensor<T> storeGM,
                                     AscendC::GlobalTensor<T> outI, AscendC::GlobalTensor<T> outCs,
                                     AscendC::GlobalTensor<T> outF, AscendC::GlobalTensor<T> outO,
                                     AscendC::GlobalTensor<T> outCi, AscendC::GlobalTensor<T> outH,
                                     const fwd::Layout& L, uint32_t seqLenMax, uint32_t hidReal);
template <typename T>
__aicore__ inline void ClearCoTail(const ch::RowStripe& stripe, uint32_t blockBase,
                                   AscendC::GlobalTensor<T> outCo, const fwd::Layout& L,
                                   uint32_t seqLenMax, uint32_t hidReal);

/* Everything dtype-agnostic about the entry; T selects the impl instantiation. */
template <typename T>
__aicore__ inline void block_lstm_impl(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR out_i, GM_ADDR out_cs, GM_ADDR out_f,
    GM_ADDR out_o, GM_ADDR out_ci, GM_ADDR out_co, GM_ADDR out_h, GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(BlockLstmTilingData);
    GET_TILING_DATA_WITH_STRUCT(BlockLstmTilingData, tdp, tiling);
    AscendC::InitSocState();

    (void)seq_len_max;

    const uint32_t B = tdp.batch, I = tdp.inputSize, H = tdp.hiddenSize;
    const uint32_t Tsteps = tdp.timeStep;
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

    __gm__ T* ws = (__gm__ T*)workspace;

    AscendC::GlobalTensor<T> xGM, wGM, bGM;
    AscendC::GlobalTensor<T> h0GM, c0GM, igGM, hAllGM, cAllGM, storeGM;
    AscendC::GlobalTensor<T> wciGM, wcfGM, wcoGM;
    AscendC::GlobalTensor<T> oI, oCs, oF, oO, oCi, oCo, oH;
    xGM.SetGlobalBuffer((__gm__ T*)x);
    wGM.SetGlobalBuffer((__gm__ T*)w);
    bGM.SetGlobalBuffer((__gm__ T*)b);
    h0GM.SetGlobalBuffer((__gm__ T*)h_prev);
    c0GM.SetGlobalBuffer((__gm__ T*)cs_prev);
    igGM.SetGlobalBuffer(ws + tdp.offIgates);
    hAllGM.SetGlobalBuffer(ws + tdp.offHAll);
    cAllGM.SetGlobalBuffer(ws + tdp.offCAll);
    storeGM.SetGlobalBuffer(ws + tdp.offStore);
    wciGM.SetGlobalBuffer((__gm__ T*)wci);
    wcfGM.SetGlobalBuffer((__gm__ T*)wcf);
    wcoGM.SetGlobalBuffer((__gm__ T*)wco);
    oI.SetGlobalBuffer((__gm__ T*)out_i);
    oCs.SetGlobalBuffer((__gm__ T*)out_cs);
    oF.SetGlobalBuffer((__gm__ T*)out_f);
    oO.SetGlobalBuffer((__gm__ T*)out_o);
    oCi.SetGlobalBuffer((__gm__ T*)out_ci);
    oCo.SetGlobalBuffer((__gm__ T*)out_co);
    oH.SetGlobalBuffer((__gm__ T*)out_h);

    const proj::Layout PL(mBlk, tdp.tChunk, tdp.kChunk, padI, padH, B, Tsteps, sizeof(T));
    const fwd::Layout L(B, padH, Tsteps, mBlk, sizeof(T));

    if ASCEND_IS_AIV {
        /* Phase 0: restage x/w/b into padded workspace copies. The strided GM
         * reads are byte-granular (DataCopyPad), so the REAL extents and strides are
         * honoured exactly, the pad columns/rows are zero-filled, and no load ever
         * reads past the end of a user tensor. Cluster c restages the x rows of its
         * own batch stripe (rows [blockBase, +mBlk)) -- the same partition the
         * projection then reads, so no cluster writes another's bytes. w/b are
         * restaged by cluster 0 only. */
        PadInputsToWs(xGM, wGM, bGM, ws, tdp, blockBase, mBlk, B, I, H, padI, padH, Tsteps);
        /* padW/padB are written by cluster 0 but read by EVERY cluster's cube, so the
         * write must be globally visible before any cube starts. Producer flush, then
         * the grid barrier -- the same pair the backward's phase-C reduction uses
         * (SyncAll<true> is a real ~0.3 us grid barrier; AIC returns from it
         * immediately, which is fine because the cube's ordering comes from the
         * per-cluster round below). blockDim is B/mBlk exactly, so every launched
         * AIV arrives at the barrier -- the early return above is unreachable on
         * the op path. */
        {
            AscendC::GlobalTensor<T> padXGM;
            padXGM.SetGlobalBuffer(ws + tdp.offPadX);
            AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE>(padXGM);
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
        AscendC::GlobalTensor<T> padXGM, padWGM, padBGM;
        padXGM.SetGlobalBuffer(ws + tdp.offPadX);
        padWGM.SetGlobalBuffer(ws + tdp.offPadW);
        padBGM.SetGlobalBuffer(ws + tdp.offPadB);
        proj::CubeProject(padXGM, padWGM, padBGM, blockBase, PL);
        proj::CubeBoundary();
        AscendC::GlobalTensor<T> wHhT;
        wHhT.SetGlobalBuffer(ws + tdp.offPadW + (size_t)padI * fwd::GATES * padH);
        fwd::CubeLoop(wHhT, L);
    }
    if ASCEND_IS_AIV {
        proj::VectorProject(igGM, blockBase, PL);
        proj::VectorBoundary();
        const ch::RowStripe stripe = ch::DrainStripe(L.m, fwd::SPLIT,
                                                     AscendC::GetSubBlockIdx());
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

/* GM <-> UB with a REAL (non-C0-aligned) element count. The plain DataCopy
 * expresses lengths in 32-byte blocks and would corrupt any H % c0 != 0 row;
 * DataCopyPad is byte-granular on the GM side, which is exactly what the seven
 * TF outputs (real H) and the x/cs_prev/h_prev reads (real I/H rows) need.
 * UB-side rows still live in padded planes -- the offset within the plane is
 * the caller's business, this helper only moves `n` contiguous elements. */
template <typename T>
__aicore__ inline void CopyGmReal(AscendC::GlobalTensor<T> gm,
                                  const AscendC::LocalTensor<T>& ub, uint32_t n)
{
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = n * sizeof(T);
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(gm, ub, p);
}

template <typename T>
__aicore__ inline void ScatterPlanes(const ch::RowStripe& stripe, uint32_t blockBase,
                                     AscendC::GlobalTensor<T> hAllGM,
                                     AscendC::GlobalTensor<T> cAllGM,
                                     AscendC::GlobalTensor<T> storeGM,
                                     AscendC::GlobalTensor<T> outI, AscendC::GlobalTensor<T> outCs,
                                     AscendC::GlobalTensor<T> outF, AscendC::GlobalTensor<T> outO,
                                     AscendC::GlobalTensor<T> outCi, AscendC::GlobalTensor<T> outH,
                                     const fwd::Layout& L, uint32_t seqLenMax, uint32_t hidReal)
{
    if (stripe.count == 0) {
        return;
    }
    AscendC::LocalTensor<T> buf(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<T> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);

    const uint32_t workReal = stripe.count * hidReal;   // REAL elements per plane row-block
    const uint32_t workPad = stripe.count * L.hid;      // padded elements (zero-fill spans)
    const uint32_t gRow = blockBase + stripe.base;
    AscendC::Duplicate<T>(zero, static_cast<T>(0), workPad);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<T> gate[4] = {outI, outF, outCi, outO};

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

template <typename T>
__aicore__ inline void ClearCoTail(const ch::RowStripe& stripe, uint32_t blockBase,
                                   AscendC::GlobalTensor<T> outCo, const fwd::Layout& L,
                                   uint32_t seqLenMax, uint32_t hidReal)
{
    if (stripe.count == 0 || seqLenMax >= L.steps) {
        return;
    }
    AscendC::LocalTensor<T> zero(AscendC::TPosition::VECCALC, L.t2, L.plane);
    const uint32_t workReal = stripe.count * hidReal;
    const uint32_t gRow = blockBase + stripe.base;
    for (uint32_t t = seqLenMax; t < L.steps; ++t) {
        CopyGmReal(outCo[(t * L.mAll + gRow) * hidReal], zero, workReal);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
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
template <typename T>
__aicore__ inline void PadInputsToWs(AscendC::GlobalTensor<T> xGM,
                                     AscendC::GlobalTensor<T> wGM,
                                     AscendC::GlobalTensor<T> bGM,
                                     __gm__ T* ws, const BlockLstmTilingData& tdp,
                                     uint32_t blockBase, uint32_t mBlk, uint32_t B,
                                     uint32_t I, uint32_t H, uint32_t padI, uint32_t padH,
                                     uint32_t Tsteps)
{
    const uint32_t sub = AscendC::GetSubBlockIdx();
    /* UB staging budget: the largest unit moved is one x row group; rows are copied
     * one t-step stripe at a time (mBlk * padI elems) or, for w, one row (4*padH). */
    const uint32_t xRow = padI;                      // one x row, padded
    const uint32_t wRow = fwd::GATES * padH;   // one w row, padded
    const uint32_t bAll = fwd::GATES * padH;   // whole padded b
    uint32_t stageElems = xRow;
    if (wRow > stageElems) { stageElems = wRow; }
    if (bAll > stageElems) { stageElems = bAll; }
    AscendC::LocalTensor<T> stage(AscendC::TPosition::VECCALC, 0, stageElems);

    /* ---- x: this cluster's batch stripe, all t, split by subcore parity of t ---- */
    const uint32_t r0 = blockBase;
    const uint32_t r1 = (blockBase + mBlk < B) ? (blockBase + mBlk) : B;
    for (uint32_t t = sub; t < Tsteps; t += 2) {
        for (uint32_t r = r0; r < r1; ++r) {
            AscendC::DataCopyExtParams pe;
            pe.blockCount = 1;
            pe.blockLen = I * sizeof(T);          // REAL row length, bytes
            pe.srcStride = 0;
            pe.dstStride = 0;
            AscendC::DataCopyPad(stage, xGM[(size_t)(t * B + r) * I], pe,
                                 AscendC::DataCopyPadExtParams<T>());
            AscendC::PipeBarrier<PIPE_ALL>();
            if (padI > I) {
                AscendC::Duplicate<T>(stage[I], static_cast<T>(0), padI - I);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyExtParams pw;
            pw.blockCount = 1;
            pw.blockLen = padI * sizeof(T);       // padded row length, bytes
            pw.srcStride = 0;
            pw.dstStride = 0;
            AscendC::GlobalTensor<T> padXGM;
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
            AscendC::GlobalTensor<T> padWGM;
            padWGM.SetGlobalBuffer(ws + tdp.offPadW);
            for (uint32_t row = 0; row < rowsReal; ++row) {
                AscendC::DataCopyExtParams pe;
                pe.blockCount = 1;
                pe.blockLen = (fwd::GATES * H) * sizeof(T);   // real row: 4*H bytes
                pe.srcStride = 0;
                pe.dstStride = 0;
                AscendC::DataCopyPad(stage, wGM[(size_t)row * fwd::GATES * H], pe,
                                     AscendC::DataCopyPadExtParams<T>());
                AscendC::PipeBarrier<PIPE_ALL>();
                if (padH > H) {
                    AscendC::Duplicate<T>(stage[fwd::GATES * H], static_cast<T>(0),
                                          (size_t)fwd::GATES * (padH - H));
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyExtParams pw;
                pw.blockCount = 1;
                pw.blockLen = wRow * sizeof(T);
                pw.srcStride = 0;
                pw.dstStride = 0;
                AscendC::DataCopyPad(padWGM[(size_t)row * wRow], stage, pw);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (rowsPad > rowsReal) {
                AscendC::Duplicate<T>(stage, static_cast<T>(0), wRow);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t row = rowsReal; row < rowsPad; ++row) {
                    AscendC::DataCopyExtParams pw2;
                    pw2.blockCount = 1;
                    pw2.blockLen = wRow * sizeof(T);
                    pw2.srcStride = 0;
                    pw2.dstStride = 0;
                    AscendC::DataCopyPad(padWGM[(size_t)row * wRow], stage, pw2);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        } else {
            /* ---- b: [4H] -> [4*padH], gate row g at g*padH, zero tail ---- */
            AscendC::GlobalTensor<T> padBGM;
            padBGM.SetGlobalBuffer(ws + tdp.offPadB);
            for (uint32_t g = 0; g < fwd::GATES; ++g) {
                AscendC::DataCopyExtParams pe;
                pe.blockCount = 1;
                pe.blockLen = H * sizeof(T);
                pe.srcStride = 0;
                pe.dstStride = 0;
                AscendC::DataCopyPad(stage, bGM[g * H], pe,
                                     AscendC::DataCopyPadExtParams<T>());
                AscendC::PipeBarrier<PIPE_ALL>();
                if (padH > H) {
                    AscendC::Duplicate<T>(stage[H], static_cast<T>(0), padH - H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyExtParams pw;
                pw.blockCount = 1;
                pw.blockLen = padH * sizeof(T);
                pw.srcStride = 0;
                pw.dstStride = 0;
                AscendC::DataCopyPad(padBGM[g * padH], stage, pw);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

}   // namespace

extern "C" __global__ __aicore__ void block_lstm(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR out_i, GM_ADDR out_cs, GM_ADDR out_f,
    GM_ADDR out_o, GM_ADDR out_ci, GM_ADDR out_co, GM_ADDR out_h, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    /* TilingKey: 0 = fp32, 1 = fp16 (set by TilingFunc from the input desc).
     * The template instantiation below is the ONLY dtype decision point. */
    if (TILING_KEY_IS(1)) {
        block_lstm_impl<half>(seq_len_max, x, cs_prev, h_prev, w, wci, wcf, wco, b,
                              out_i, out_cs, out_f, out_o, out_ci, out_co, out_h,
                              workspace, tiling);
    } else {
        block_lstm_impl<float>(seq_len_max, x, cs_prev, h_prev, w, wci, wcf, wco, b,
                               out_i, out_cs, out_f, out_o, out_ci, out_co, out_h,
                               workspace, tiling);
    }
}
