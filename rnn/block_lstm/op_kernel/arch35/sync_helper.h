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
 * 20 rounds per run, so 360 runs is ~7000 rounds, and the per-barrier hazard measured for the GRID
 * barrier (probes/gridbar: ~1.2e-5) would predict ~0.09 hangs over the whole experiment. "It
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
 * ------------------------------------------------------------------------------------------- */
constexpr uint16_t FLAG_C2V = 8;
constexpr uint16_t FLAG_V2C = 9;

/* ---- CUBE -> VECTOR ----------------------------------------------------------------------
 * Plain set / wait. The cube raises it from the FIX pipe once the drain has landed; both AIVs
 * wait. Nothing subtle here.
 */
__aicore__ inline void CubeSignalVec() { AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_C2V); }
__aicore__ inline void VecWaitCube() { AscendC::CrossCoreWaitFlag(FLAG_C2V); }

/* ---- VECTOR -> CUBE ------------------------------------------------------------------------
 * ⚠⚠ THIS IS A BARRIER, NOT A COUNTING SEMAPHORE. Measured empirically (one build per
 * variant, because a wrong pairing DEADLOCKS and a deadlocked kernel cannot report -- so "did the
 * process exit at all" IS the measurement):
 *
 *     AIV0 only sets, cube waits x1   -> DEADLOCK
 *     both AIVs set,  cube waits x1   -> COMPLETES        <- the intended shape
 *     both AIVs set,  cube waits x2   -> DEADLOCK
 *
 * So BOTH subcores must set, and the cube consumes the round exactly ONCE. "2 producers, 1
 * consume" is not an imbalance to be fixed; the counting rules that govern the cube->vector
 * direction do NOT carry over.
 *
 * ⚠ The cube's wait sits in the M pipe, but its next read of the fed-back data is on MTE2/MTE1,
 * and a later instruction on a different pipe can issue past the wait. Hence the full barrier.
 * Blunt and correct; narrow it only once the numbers are established.
 *
 * In a recurrent loop this pair does DOUBLE DUTY: besides "h_t has landed", it is also what stops
 * the cube's step-(t+1) drain from overwriting the UB tile while the AIVs still read step t.
 */
__aicore__ inline void VecSignalCube() { AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_V2C); }
__aicore__ inline void CubeWaitVec()
{
    AscendC::CrossCoreWaitFlag<0x2, PIPE_M>(FLAG_V2C);
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace sh

#endif   // SYNC_HELPER_H
