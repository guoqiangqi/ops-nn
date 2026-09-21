/*!
 * \file lstm_block_cell.cpp
 * \brief LstmBlockCell kernel entry — single-step, fp32 (key=0) / fp16 (key=1).
 *
 * TF LSTMBlockCell: ONE GEMM `gates = [x, h_prev] @ w + b` + ONE ICFO activation.
 * No time loop, no persistence. Full-shape tiling (see fwd_layout.h): the GEMM
 * is split over batch rows (M, ceil-div across clusters, per-cluster rounds
 * when B is huge), hidden columns (N, nBlk tiles with a ragged padded tail)
 * and the concat K axis (two segments, kChunk blocks, ragged tails). ANY
 * B, I, H >= 1 launches with NO capacity refusal: the
 * host refuses only zero extents, inconsistent shapes and unsupported dtypes;
 * an oversized batch shrinks its per-round burst and iterates rounds.
 *
 * Structure (MIX_AIC_1_2, batch scheduling):
 *   AIV  pre-pass: b -> fp32 padded bias workspace [4, CeilAlign(H,16)]
 *   AIC  CubeProject: per (nTile, gate) pair groups, K-blocked GEMM with BT
 *        bias broadcast, drains into a 7-deep VECOUT ring (proj_impl.h)
 *   AIV  VectorCell: consumes pairs in order, ICFO activation with
 *        forget_bias / peephole / cell_clip, 7 [B, H] outputs via DataCopyPad
 *        (lstm_vec_vf.h)
 *
 * Template parameter T = DTYPE_X (injected by the build system, one .o per
 * OpDef .DataType entry): float (key=0), half (key=1).
 * The def-driven dtype mapping lives in lstm_block_cell_struct.h + TilingFunc.
 */
#include "kernel_operator.h"
#include "lstm_block_cell_tiling.h"
#include "lstm_block_cell_struct.h"   // TPL declarations (ASCENDC_TPL_ARGS_DECL / SEL)
#include "proj_impl.h"                // single-step cube projection (CubeProject)
#include "lstm_vec_vf.h"              // AIV compute (VectorCell, BiasPrepass)

template <uint32_t DTYPE>
__global__ __aicore__ void lstm_block_cell(
    GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w,
    GM_ADDR wci, GM_ADDR wcf, GM_ADDR wco, GM_ADDR b,
    GM_ADDR out_i, GM_ADDR out_cs, GM_ADDR out_f, GM_ADDR out_o,
    GM_ADDR out_ci, GM_ADDR out_co, GM_ADDR out_h,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::InitSocState();

    if constexpr (DTYPE == LSTM_BLOCK_CELL_DTYPE_FP32) {
        // fp32 TPL specialization — identical body, distinct symbol
    } else {
        // fp16 TPL specialization — identical body, distinct symbol
    }

    using T = DTYPE_X;   // float / half, injected by the build system

    /* ── Tiling acquisition — MUST go through the framework macro, NOT a raw
     * pointer. The build force-includes a generated tiling_data.h that
     * defines GET_TILING_DATA_PTR_WITH_STRUCT with two expansions:
     *   dynamic compile (binary reuse / runtime tiling): the macro is exactly
     *     `__gm__ const LstmBlockCellTilingData *tdp =
     *      (__gm__ const LstmBlockCellTilingData *)tiling;` — identical GM
     *     reads to the historical raw-pointer code;
     *   STATIC compile (GE graph with static shapes): the generated wrapper
     *     calls this kernel with tiling == nullptr and the macro instead
     *     builds tdp from the compile-time TilingFunc bytes baked into the
     *     translation unit (asc_op_compile_base/get_op_tiling.py,
     *     gen_usr_origin_kernel_function_call: "static shape need pass
     *     nullptr"). A raw pointer deref is AI Core Error 271 there — the
     * graph-mode 100% crash on static-compile graphs. */
    GET_TILING_DATA_PTR_WITH_STRUCT(LstmBlockCellTilingData, tdp, tiling);
    (void)tiling;   // static expansion ignores the (nullptr) arg

    const uint32_t B = tdp->batch;
    const uint32_t I = tdp->inputSize;
    const uint32_t H = tdp->hiddenSize;
    const float forgetBias = tdp->forgetBias;
    const float cellClip = tdp->cellClip;
    const bool usePeephole = (tdp->usePeephole != 0);

    /* ── M split: this cluster owns the UNIFORM row span
     * [cluster * rowsPerClusterTotal, +rowsPerClusterTotal) clipped to B and
     * digests it in `rounds` rounds of at most `rowsPerBlock` (mBlkBurst)
     * rows. Single-round shapes have rowsPerClusterTotal == rowsPerBlock:
     * exactly one round, byte-identical to the pre-multi-round kernel.
     * Layout is burst-priced (every on-chip plane sizes to one ROUND, which
     * is what PickTile's UB/L1 arithmetic budgeted).
     *
     * K-SPLIT path (tdp->kSplitMode != 0): the grid is
     * Ms' * SK clusters; cluster c = mIdx*SK + kIdx, so the M-strip index is
     * c/SK and the K-segment residue is c%SK. rowsPerClusterTotal is the
     * PER-STRIP span (the host already re-derived it over Ms' strips); the
     * span base is mIdx*span, NOT cluster*span. The host's empty-strip guard
     * guarantees every mIdx owns rows, so the KS path takes NO early return:
     * every launched block must reach the grid-wide AscendC::SyncAll() or
     * the barrier deadlocks. */
    const uint32_t burst = tdp->rowsPerBlock;
    const uint32_t clusterSpan = tdp->rowsPerClusterTotal;
    const bool ks = (tdp->kSplitMode != 0);
    const uint32_t sk = ks ? tdp->ksCores : 1;
    const uint32_t S = ks ? ch::CeilDiv(I + H, fwd::KsSegWidth(I + H, sk, tdp->ksSegWidth)) : 1;
    const fwd::Layout<T> L(B, I, H, burst, tdp->nBlk, tdp->kChunk, tdp->slots);

    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t mIdx = ks ? (cluster / sk) : cluster;
    const uint32_t kIdx = ks ? (cluster % sk) : 0;   // KS: segment residue; AIV: nTile residue
    const uint32_t spanBase = ks ? (mIdx * clusterSpan) : (cluster * clusterSpan);
    if (!ks && spanBase >= B) { return; }
    const uint32_t spanEnd = (spanBase + clusterSpan < B) ? (spanBase + clusterSpan) : B;
    const uint32_t rounds = ch::CeilDiv(spanEnd - spanBase, burst);
    /* KS partial addressing strides strips by the UNIFORM roundsMax (the
     * host sizes the workspace with it); a clipped tail strip runs fewer
     * ROUNDS but still addresses inside its own strip block. */
    const uint32_t roundsMax = ks ? ch::CeilDiv(clusterSpan, burst) : rounds;

    /* Data GM tensors use T; the fp32 bias workspace rides `workspace`. */
    AscendC::GlobalTensor<T> xGM, wGM, h0GM, csPrevGM, wciGM, wcfGM, wcoGM, bGM;
    AscendC::GlobalTensor<T> oI, oCs, oF, oO, oCi, oCo, oH;
    AscendC::GlobalTensor<float> wsGM;
    AscendC::GlobalTensor<float> partGM;   // KS: fp32 partial planes (experiment)
    xGM.SetGlobalBuffer((__gm__ T*)x);
    wGM.SetGlobalBuffer((__gm__ T*)w);
    h0GM.SetGlobalBuffer((__gm__ T*)h_prev);
    csPrevGM.SetGlobalBuffer((__gm__ T*)cs_prev);
    wciGM.SetGlobalBuffer((__gm__ T*)wci);
    wcfGM.SetGlobalBuffer((__gm__ T*)wcf);
    wcoGM.SetGlobalBuffer((__gm__ T*)wco);
    bGM.SetGlobalBuffer((__gm__ T*)b);
    wsGM.SetGlobalBuffer((__gm__ float*)workspace + tdp->offBiasF32);
    if (ks) {
        partGM.SetGlobalBuffer((__gm__ float*)workspace + tdp->offPartials);
    }
    oI.SetGlobalBuffer((__gm__ T*)out_i);
    oCs.SetGlobalBuffer((__gm__ T*)out_cs);
    oF.SetGlobalBuffer((__gm__ T*)out_f);
    oO.SetGlobalBuffer((__gm__ T*)out_o);
    oCi.SetGlobalBuffer((__gm__ T*)out_ci);
    oCo.SetGlobalBuffer((__gm__ T*)out_co);
    oH.SetGlobalBuffer((__gm__ T*)out_h);

    /* ── AIV pre-pass: fp32 padded bias workspace (ALL dtypes -- fp32 rides it
     * too so the AIC has exactly one, always-aligned bias source) ── */
    if ASCEND_IS_AIV {
        if (AscendC::GetSubBlockIdx() == 0) {
            lstm_vf::BiasPrepass<T>(bGM, wsGM, L);
            /* Make the AIC's MTE2 reads see this AIV's writes. */
            AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(wsGM);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        sh::VecSignalPrepass();
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    if (ks) {
        /* ── K-split: two-phase stream-K structure. Phase A: every
         * AIC computes its K-segments' partials straight to GM; phase B,
         * behind the own-AIC done flag + the AIV grid barrier (SyncAll),
         * the AIVs merge the S partials per (round, pair) and run the
         * production epilogue. The AIC may exit after its done-flag (the
         * flag rides PIPE_FIX behind every GM drain); every AIV MUST reach
         * SyncAll -- no early return, even with zero merge work. */
        if ASCEND_IS_AIC {
            sh::CubeWaitPrepass();
            for (uint32_t r = 0; r < rounds; ++r) {
                const uint32_t base = spanBase + r * burst;
                const uint32_t mThis = (burst < spanEnd - base) ? burst : (spanEnd - base);
                proj::CubeProjectKS<T>(xGM, h0GM, wGM, wsGM, partGM,
                                       mIdx, kIdx, r, base, mThis, L,
                                       sk, S, fwd::KsSegWidth(I + H, sk, tdp->ksSegWidth), roundsMax);
            }
            sh::CubeSignalKsDone();
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        /* AIV side. */
        sh::VecWaitKsDone();
        AscendC::SyncAll();
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base = spanBase + r * burst;
            const uint32_t mThis = (burst < spanEnd - base) ? burst : (spanEnd - base);
            const ch::RowStripe stripe = ch::DrainStripe(mThis, fwd::SPLIT, AscendC::GetSubBlockIdx());
            lstm_vf::VectorCellKS<T>(stripe, base, mIdx, kIdx, r, partGM,
                                     csPrevGM, wciGM, wcfGM, wcoGM,
                                     oI, oCs, oF, oO, oCi, oCo, oH,
                                     L, sk, S, tdp->kSplitMode, roundsMax,
                                     forgetBias, cellClip, usePeephole, tdp->tanhBk);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }

    /* ── AIC: the single-step GEMM, pair-grouped, ring-drained. One
     * CubeProject call per ROUND: each call runs the complete pair sequence
     * and its closing flag-hygiene loop (the last-RING consumed waits cover
     * every ring plane -- 7 consecutive pair indices hit all 7 residues), so
     * the ring returns to its launch state between rounds and the next round
     * safely restarts at pair 0. */
    if ASCEND_IS_AIC {
        sh::CubeWaitPrepass();
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base = spanBase + r * burst;
            const uint32_t mThis = (burst < spanEnd - base) ? burst : (spanEnd - base);
            proj::CubeProject<T>(xGM, h0GM, wGM, wsGM, base, mThis, L);
        }
    }

    /* ── AIV: ICFO activation + outputs. The round loop advances in lockstep
     * with the AIC's (same tiling fields -> same rounds), consuming each
     * round's pairs in the order the cube produces them. */
    if ASCEND_IS_AIV {
        for (uint32_t r = 0; r < rounds; ++r) {
            const uint32_t base = spanBase + r * burst;
            const uint32_t mThis = (burst < spanEnd - base) ? burst : (spanEnd - base);
            const ch::RowStripe stripe = ch::DrainStripe(mThis, fwd::SPLIT, AscendC::GetSubBlockIdx());
            lstm_vf::VectorCell<T>(stripe, base, csPrevGM, wciGM, wcfGM, wcoGM,
                                   oI, oCs, oF, oO, oCi, oCo, oH,
                                   L, forgetBias, cellClip, usePeephole, tdp->tanhBk);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
