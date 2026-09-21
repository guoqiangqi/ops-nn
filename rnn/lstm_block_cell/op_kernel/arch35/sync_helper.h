/* sync_helper.h -- ALL synchronization for the raw Ascend 950PR (dav_3510) kernels, in one place.
 *
 * WHY THIS IS ITS OWN HEADER, against the "split by who issues it" rule the other headers follow:
 *
 *   A HANDSHAKE IS A PROTOCOL, AND A PROTOCOL HAS TWO ENDS. The thing that goes wrong is not one
 *   side or the other -- it is the PAIRING. A dedicated cross-core measurement pins the pairing rule, because the three plausible
 *   pairings do not all work (1 set : 1 consume deadlocks, 2 : 2 deadlocks, 2 : 1 runs). Putting
 *   the two ends in two different files would separate exactly the thing that must be read
 *   together.
 *
 * So cube_helper.h and vec_helper.h are pure dataflow, and every ordering question lives here.
 *
 * TWO KINDS OF ORDERING, DO NOT CONFUSE THEM
 *   intra-core   between PIPES of one core (MTE2 / MTE1 / M / FIX / V / MTE3). Set+Wait on a
 *                typed HardEvent. Cheap, and purely local.
 *   cross-core   between the AIC and its two AIVs. CrossCoreSetFlag / CrossCoreWaitFlag.
 *                Semantics differ BY DIRECTION -- see below, this is the part that bites.
 */
#ifndef SYNC_HELPER_H
#define SYNC_HELPER_H

#include "kernel_operator.h"

namespace sh {

/* ---------------------------------------------------------------------------------------------
 * BATCH SCHEDULING (`__schedmode__` / `SetScheduleMode`) -- WHAT IT IS, AND WHY IT IS OFF HERE
 *
 * A reference note on another team's recurrent operator states that `ctx->SetScheduleMode(1)` is
 * REQUIRED, not an optimisation: a cross-core wait only holds if the AIC and its two AIVs are
 * dispatched as a BATCH, and without it the wait can be posted with nobody to answer it. Their
 * measurement: 3 hangs in 49 runs (~6%) without, 0 in 240 with -- concentrated on SMALL shapes,
 * where both AIVs reach the barrier at nearly the same moment.
 *
 * TWO SEPARATE LEVERS, AND ONLY ONE OF THEM EXISTS ON EACH PATH:
 *   op framework   `gert::TilingContext::SetScheduleMode(uint32_t)` -- tiling_context.h:226. It is
 *                  an OUTPUT SLOT of tiling, so it only exists when tiling runs.
 *   raw <<<>>>     `__schedmode__(N)` -- __clang_cce_defines.h:41, i.e.
 *                  `__attribute__((cce_schedule_mode(N)))`. There is no TilingContext on a raw
 *                  launch, so this attribute is the only lever there.
 *
 * ⚠ NOTHING ELSE IN THE TOOLKIT USES THE ATTRIBUTE -- a grep over the whole of $ASCEND_HOME_PATH
 * returns its own #define and nothing more. So its semantics are undocumented and unexercised.
 *
 * IT IS REAL, THOUGH. Measured: putting `__schedmode__(1)` on a `__global__ __mix__(1,2)` kernel
 * compiles clean and makes the object grow by 352 bytes, carrying `.ScheduleMode_<kernel>_mix_aic`
 * and `_mix_aiv` metadata that is absent without it.
 *
 * ⚠⚠ AND WE DO NOT SET IT, ANYWHERE. Measured on the BlockLstmV2 probe (a MIX(1,2) kernel whose
 * every timestep rides this exact handshake), three SMALL shapes x 60 runs x {with, without}:
 *
 *     4 8 16 32 / 5 1 16 32 / 1 8 16 64      0 hangs in all six cells, 360 runs total
 *
 * ⚠ READ THAT BOUND CORRECTLY. 0/60 excludes a ~6%-per-run rate (that would give 0 with
 * probability 0.94^60 ~ 2.4%). It says almost NOTHING about a rare one: those shapes ride roughly
 * 20 rounds per run, so 360 runs is ~7000 rounds, and a per-barrier hazard of ~1.2e-5
 * (measured for the GRID barrier) would predict ~0.09 hangs over the whole experiment. "It
 * passed" is not "it does not need it" -- that is the reference note's own argument, and it applies
 * to this measurement too.
 * ------------------------------------------------------------------------------------------- */

/* ---------------------------------------------------------------------------------------------
 * Intra-core: order one pipe against another, within a single core.
 *
 * Each is a Set immediately followed by a Wait on the same event id -- a full stop rather than
 * true overlap. That is deliberate for a functional reference: correctness first, and the pipe
 * pair stays legible at the call site. Software-pipelining these (Set early, Wait late, multiple
 * event ids) is a later optimisation, not a cleanup.
 * ------------------------------------------------------------------------------------------- */
template <AscendC::HardEvent E>
__aicore__ inline void PipeWait(event_t id = EVENT_ID0)
{
    AscendC::SetFlag<E>(id);
    AscendC::WaitFlag<E>(id);
}

__aicore__ inline void WaitMte2ToMte1() { PipeWait<AscendC::HardEvent::MTE2_MTE1>(); }  // GM->L1 before L1->L0
__aicore__ inline void WaitMte1ToM()    { PipeWait<AscendC::HardEvent::MTE1_M>(); }     // L1->L0/BT before Mmad
__aicore__ inline void WaitMToFix()     { PipeWait<AscendC::HardEvent::M_FIX>(); }      // Mmad before the drain
__aicore__ inline void WaitFixToM()     { PipeWait<AscendC::HardEvent::FIX_M>(); }      // drain read before reusing L0C
__aicore__ inline void WaitVToMte3()    { PipeWait<AscendC::HardEvent::V_MTE3>(); }     // vector math before UB->GM/L1

/* ⚠ Needed when the cube pushes L1 -> UB (MTE1) and then raises the cross-core flag, which is
 * raised FROM THE FIX PIPE and therefore orders only FIX work. Without this the AIV reads the UB
 * before the MTE1 copy lands -- measured at bad=4035/4096 on exactly that. */
__aicore__ inline void WaitMte1ToFix()  { PipeWait<AscendC::HardEvent::MTE1_FIX>(); }

/* ---------------------------------------------------------------------------------------------
 * Cross-core. Both ends of each protocol are adjacent ON PURPOSE.
 *
 * ⚠⚠ MODE 4 (intra-block) IS USED, NOT MODE 0x2. The reference (BlockLSTMV2 probe) used
 * mode 0x2 (`ffts_cross_core_sync` / `wait_flag_dev`) and measured it on a SINGLE MIX block
 * only. At blockDim=32 (groupDim=2 × groupBlockDim=16) the mode-0x2 flag leaks across MIX
 * blocks within a group, and the "barrier, not counting semaphore" pairing (both AIVs set,
 * cube waits x1) breaks: a flag set by one block's AIV is consumed by another block's AIC,
 * deadlocking the producer. Mode 4 (`set_intra_block` / `wait_intra_block`) is strictly
 * intra-MIX-block (1 AIC + 2 AIV) and is what every vendor MIX-1:2 op uses
 * (quant_batch_matmul_v3, mat_mul_v3 arch35). Mode-0x2 is reserved for SyncAll-style
 * global broadcasts, NOT for per-MIX-block AIC↔AIV handshakes at blockDim > 1.
 *
 * Mode-4 pairing rules (measured by vendor + confirmed by dav_c310 impl):
 *   set_intra_block from AIC  → flag visible to BOTH AIVs (subBlock-scoped: AIV0 sees
 *                               flagId, AIV1 sees flagId + INTRA_NUM=16).
 *   set_intra_block from AIV  → flag visible to AIC only (subBlock-scoped: AIC distinguishes
 *                               AIV0 by flagId and AIV1 by flagId + INTRA_NUM).
 *   wait_intra_block from AIC → must wait for BOTH AIVs: flagId AND flagId + INTRA_NUM.
 *   wait_intra_block from AIV→ waits for its own flagId (hardware routes by subBlockId).
 *
 * So the AIC sets/waits TWO flags (one per AIV slot), each AIV sets/waits ONE.
 * ------------------------------------------------------------------------------------------- */
constexpr uint16_t INTRA_NUM = 16;   // dav_c310 subBlock flag offset (AIV0: 0..15, AIV1: 16..31)

/* ---------------------------------------------------------------------------------------------
 * RING protocol (single-step full-shape kernel): the cube produces (nTile, gate)
 * PAIRS into a fwd::RING-deep VECOUT ring; the AIVs consume them one pair at a
 * time. One ready flag + one consumed flag per ring slot, so the cube may run at
 * most RING pairs ahead and each flag is set once and waited exactly once per
 * ring cycle.
 *
 * ⚠ (R2-06) MODE-4 FLAGS ARE COUNTERS, NOT ONE-SHOT BARRIERS. A set landing
 * while an earlier set on the same id is still unwaited ACCUMULATES -- it is
 * neither lost nor latched-as-edge. Proven on real 3510 by stress cases (fp32 B=1,
 * 140 pairs, the count==0 AIV pre-firing several consumed slots ahead of their
 * waits, 10/10 runs; and count==0 + 7-slot ring reuse, 10/10): both
 * forms MUST hang under any edge/one-shot semantics, and neither did. The
 * counter reading does NOT relax the cross-launch pairing discipline: a set
 * left unwaited at launch end stays armed into the NEXT launch and makes its
 * wait return early -- the cube's closing drain loop exists precisely to keep
 * every launch's set/wait ledger closed.
 *
 * ⚠ FLAG-ID BUDGET. 16 logical ids (each with an AIV1 shadow at +16):
 *   C2V ring   8..14   (7 ids; cube sets id and id+16, AIV waits id)
 *   V2C ring   0..6    (7 ids; AIV sets id, cube waits id and id+16)
 *   V2C prepass 7      (bias workspace ready; same pairing as V2C ring)
 * All 32 hardware slots distinct. RING == 7, not 8, precisely because the
 * prepass needs the 16th logical id.
 * ------------------------------------------------------------------------------------------- */
constexpr uint16_t C2V_RING_BASE = 8;    // ids 8..14
constexpr uint16_t V2C_RING_BASE = 0;    // ids 0..6
constexpr uint16_t V2C_PREPASS   = 7;

/* Cube -> AIV: pair `p`'s plane is drained and readable. */
__aicore__ inline void CubeSignalVecPair(uint32_t p)
{
    const uint16_t id = C2V_RING_BASE + (uint16_t)(p % 7u);
    AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(id);
    AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(id + INTRA_NUM);
}
__aicore__ inline void VecWaitCubePair(uint32_t p)
{
    /* ⚠ PIPE_V, NOT PIPE_S. The AIV's consumer of the
     * ring plane is the UB->UB DataCopy (copy_ubuf_to_ubuf: "only support
     * VecCore PIPE_V", dav_3510 kernel_operator_data_copy_impl.h:173). A
     * cross-core wait only gates the pipe it is issued on: on PIPE_S it
     * stalled the scalar pipe while the V-pipe copy raced ahead, read the
     * plane before the AIC's FIX drain landed, and released consumed early --
     * letting the AIC double-SetFlag an armed slot (documented UB: the later
     * wait spins forever = the intermittent AIC/VEC busy-spin hang). Vendor
     * pattern: wait on the pipe that consumes the data (conv3d_v2 dequant
     * PIPE_V; blaze block_epilogue_fixpipe "wait ... on the pipe that
     * consumes UB first"). */
    AscendC::CrossCoreWaitFlag<0x4, PIPE_V>(C2V_RING_BASE + (uint16_t)(p % 7u));
}

/* AIV -> cube: pair `p`'s plane has been copied out and may be reused. */
__aicore__ inline void VecSignalCubePair(uint32_t p)
{
    /* R2-03 (experiment B): PIPE_V, NOT PIPE_MTE3. On MTE3 the set left an
     * (often empty) queue and could fire before this AIV's own ready wait
     * had retired -- the count==0 fast path then emitted a stream of
     * pre-fired consumed sets several slots ahead of their waits, a
     * delivery pattern no vendor MIX op uses. The ready wait sits on
     * PIPE_V, so hanging the set on the SAME V queue makes same-queue
     * order enforce set-after-wait and caps the backlog at one set per
     * slot (vendor KFC enableMixDualMaster form, matmul_client.h:895).
     * count>0 ordering is unchanged (its set already follows the copy's
     * PIPE_ALL); flag id untouched. */
    AscendC::CrossCoreSetFlag<0x4, PIPE_V>(V2C_RING_BASE + (uint16_t)(p % 7u));
}
__aicore__ inline void CubeWaitVecPair(uint32_t p)
{
    /* ⚠ PIPE_FIX, NOT PIPE_M. This wait guards the
     * Fixpipe drain into ring plane p%7 (DrainToUB). On PIPE_M it stalled the
     * M pipe instead: the FIX pipe's drain was NOT gated (its only cross-pipe
     * dependency, the M_FIX fence, retires BEFORE the M pipe reaches this
     * wait), so the AIC could overwrite a plane the AIV had not copied out.
     * Vendor pattern: mat_mul_v3/arch35 mat_mul_fixpipe_opti.h:114 --
     * CrossCoreWaitFlag<MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG) immediately
     * before GetTensorC. */
    const uint16_t id = V2C_RING_BASE + (uint16_t)(p % 7u);
    AscendC::CrossCoreWaitFlag<0x4, PIPE_FIX>(id);
    AscendC::CrossCoreWaitFlag<0x4, PIPE_FIX>(id + INTRA_NUM);
    AscendC::PipeBarrier<PIPE_ALL>();
}

/* AIV -> cube: the fp32 padded bias workspace is filled (AIV pre-pass).
 * ⚠ ONE id per AIV: the hardware routes AIV1's set to id+16 by subBlockId; an
 * AIV setting its partner's slot directly corrupts the pairing the AIC's
 * double wait relies on. */
__aicore__ inline void VecSignalPrepass()
{
    AscendC::CrossCoreSetFlag<0x4, PIPE_MTE3>(V2C_PREPASS);
}
__aicore__ inline void CubeWaitPrepass()
{
    /* ⚠ PIPE_MTE2, NOT PIPE_M. This wait guards the
     * bias workspace reads, which are MTE2 copies (GM->L1 CopyInFlat /
     * CopyInNd2Nz inside CubeProject). On PIPE_M it stalled the M pipe and
     * left the MTE2 reads ungated -- the AIC could read the fp32 bias
     * workspace before the AIV pre-pass wrote it. Vendor pattern: wait on the
     * consuming pipe (same rule as every other cross-core wait here). */
    AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(V2C_PREPASS);
    AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(V2C_PREPASS + INTRA_NUM);
    AscendC::PipeBarrier<PIPE_ALL>();
}

/* ---------------------------------------------------------------------------------------------
 * K-SPLIT PHASE HANDOFF -- the K-split two-phase structure:
 * the AICs write their partials straight to GM (L0C->GM fixpipe), then every
 * AIV waits for its OWN AIC and only then joins the grid-wide
 * AscendC::SyncAll(). The ledger is one set + one wait per flag slot per
 * launch -- no ring, no reuse. Only used when tdp->kSplitMode != 0.
 *
 * ⚠ WHY THE AIV WAITS ON PIPE_MTE3: SyncAll() on 3510 is an AIV-only ffts
 * barrier whose ARRIVE instruction rides the MTE3 queue (dav_3510
 * kernel_operator_sync_impl.h: ffts_cross_core_sync(PIPE_MTE3, ...)). Enqueuing
 * this wait on the SAME queue makes the arrive queue-ordered behind the
 * own-AIC flag, so the barrier cannot pass while any AIC is still draining
 * (ops-nn kernel_matmul_streamk.h: CrossCoreWaitFlag<MODE_4, PIPE_MTE3> then
 * SyncAll -- the exact vendor form). After SyncAll() returns, EVERY cluster's
 * partials are GM-visible to every AIV.
 * ------------------------------------------------------------------------------------------- */
constexpr uint16_t KS_DONE = 8;   // C2V_RING slot 0's id; the ring is unused in KS mode

/* AIC: my LAST partial drain is on the FIX queue -- this set rides PIPE_FIX,
 * so it is delivered only after every GM write of the phase is complete. */
__aicore__ inline void CubeSignalKsDone()
{
    AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(KS_DONE);
    AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(KS_DONE + INTRA_NUM);
}
/* AIV: my AIC's partials are in GM. Call BEFORE AscendC::SyncAll(). */
__aicore__ inline void VecWaitKsDone()
{
    AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE3>(KS_DONE);
}

}   // namespace sh

#endif   // SYNC_HELPER_H
