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
 * \file sync_helper.h
 * \brief All synchronization for the dav_3510 LSTM kernels, in one place.
 *
 * WHY THIS IS ITS OWN HEADER, against the "split by who issues it" rule the other two follow:
 *
 *   A HANDSHAKE IS A PROTOCOL, AND A PROTOCOL HAS TWO ENDS. What goes wrong is not one side or the
 *   other -- it is the PAIRING. Cross-core measurement pins the pairing rule, because the three
 *   plausible pairings do not all work (1 set : 1 consume deadlocks, 2 : 2 deadlocks, 2 : 1 runs).
 *   Putting the two ends in two different files would separate exactly what must be read together.
 *
 * So cube_helper.h and vec_helper.h are pure dataflow, and every ordering question lives here.
 *
 * TWO KINDS OF ORDERING, DO NOT CONFUSE THEM
 *   intra-core   between PIPES of one core (MTE2 / MTE1 / M / FIX / V / MTE3). Set+Wait on a typed
 *                HardEvent. Cheap, and purely local.
 *   cross-core   between the AIC and its two AIVs. CrossCoreSetFlag / CrossCoreWaitFlag.
 *                Semantics differ BY DIRECTION -- see below, this is the part that bites.
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_SYNC_HELPER_H
#define OPS_RNN_SINGLE_LAYER_LSTM_SYNC_HELPER_H

#include "kernel_operator.h"

/* 命名空间用算子全名。它们原先叫 ch / vh / sh (cube / vector / sync helper)、fwd、proj --
 * 按范式取的短名, 读起来顺, 但摆在顶层是抢地盘: 同名的 fwd::Layout 在另一份 RNN 实现里也
 * 存在过, 两者一旦被同一次编译收进来就是 struct 重定义, 而报错只会说 "redefinition of
 * struct fwd::Layout", 不会告诉你是哪两个算子撞了。仓内的同类都用全名 (LstmGradRegbase、
 * ThnnFusedLstmCellNS), 这里照办。 */
namespace SingleLayerLstmSync {

/* ---------------------------------------------------------------------------------------------
 * Intra-core: order one pipe against another, within a single core.
 *
 * Each is a Set immediately followed by a Wait on the same event id -- a full stop rather than
 * true overlap. That is deliberate: correctness first, and the pipe pair stays legible at the call
 * site. Software-pipelining these (Set early, Wait late, multiple event ids) is a later
 * optimisation, not a cleanup.
 * ------------------------------------------------------------------------------------------- */
template <AscendC::HardEvent E>
__aicore__ inline void PipeWait(event_t id = EVENT_ID0)
{
    AscendC::SetFlag<E>(id);
    AscendC::WaitFlag<E>(id);
}

// GM->L1 before L1->L0
__aicore__ inline void WaitMte2ToMte1() { PipeWait<AscendC::HardEvent::MTE2_MTE1>(); }

// L1->L0/BT before Mmad
__aicore__ inline void WaitMte1ToM() { PipeWait<AscendC::HardEvent::MTE1_M>(); }

// Mmad before the drain
__aicore__ inline void WaitMToFix() { PipeWait<AscendC::HardEvent::M_FIX>(); }

// drain read before reusing L0C
__aicore__ inline void WaitFixToM() { PipeWait<AscendC::HardEvent::FIX_M>(); }

// vector math before UB->GM/L1
__aicore__ inline void WaitVToMte3() { PipeWait<AscendC::HardEvent::V_MTE3>(); }

/* Needed when the cube pushes L1 -> UB (MTE1) and then raises the cross-core flag, which is raised
 * FROM THE FIX PIPE and therefore orders only FIX work. Without this the AIV reads the UB before
 * the MTE1 copy lands -- measured at bad=4035/4096 on exactly that. */
__aicore__ inline void WaitMte1ToFix() { PipeWait<AscendC::HardEvent::MTE1_FIX>(); }

/* ---------------------------------------------------------------------------------------------
 * Cross-core. Both ends of each protocol are adjacent ON PURPOSE.
 * ------------------------------------------------------------------------------------------- */
constexpr uint16_t FLAG_C2V = 8;
constexpr uint16_t FLAG_V2C = 9;

/* ---- CUBE -> VECTOR ----------------------------------------------------------------------
 * Plain set / wait. The cube raises it from the FIX pipe once the drain has landed; both AIVs
 * wait. Nothing subtle here. */
__aicore__ inline void CubeSignalVec() { AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_C2V); }

__aicore__ inline void VecWaitCube() { AscendC::CrossCoreWaitFlag(FLAG_C2V); }

/* ---- VECTOR -> CUBE ------------------------------------------------------------------------
 * THIS IS A BARRIER, NOT A COUNTING SEMAPHORE. Measured one build per variant, because a wrong
 * pairing DEADLOCKS and a deadlocked kernel cannot report -- so "did the process exit at all" IS
 * the measurement:
 *
 *     AIV0 only sets, cube waits x1   -> DEADLOCK
 *     both AIVs set,  cube waits x1   -> COMPLETES        <- the intended shape
 *     both AIVs set,  cube waits x2   -> DEADLOCK
 *
 * So BOTH subcores must set, and the cube consumes the round exactly ONCE. "2 producers, 1
 * consume" is not an imbalance to be fixed; the counting rules that govern the cube->vector
 * direction do NOT carry over.
 *
 * The cube's wait sits in the M pipe, but its next read of the fed-back data is on MTE2/MTE1, and
 * a later instruction on a different pipe can issue past the wait. Hence the full barrier. Blunt
 * and correct; narrow it only once the numbers are established.
 *
 * In a recurrent loop this pair does DOUBLE DUTY: besides "h_t has landed", it is also what stops
 * the cube's step-(t+1) drain from overwriting the UB tile while the AIVs still read step t. */
__aicore__ inline void VecSignalCube() { AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_V2C); }

__aicore__ inline void CubeWaitVec()
{
    AscendC::CrossCoreWaitFlag<0x2, PIPE_M>(FLAG_V2C);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace SingleLayerLstmSync

#endif // OPS_RNN_SINGLE_LAYER_LSTM_SYNC_HELPER_H
