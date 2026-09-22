/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRU_BLOCK_CELL_SYNC_H
#define GRU_BLOCK_CELL_SYNC_H

// 同步事件族（namespace gru_block_cell::sync）。
// 一个握手的两端强制同文件相邻——配对错误（1 set : 1 consume / 2:2）会死锁，
// 且死锁的 kernel 无法自报。栅栏粒度口径见下方注释（均为实测结论）。

#include "kernel_operator.h"

// ===========================================================================
// gbc::sync:: — 全部同步。一个握手的两端强制同文件相邻（配对错误会死锁，且死锁的
// kernel 无法自报）。栅栏粒度口径（dav_3510，均为实测结论）：
// · V 管内（含 UB→UB DataCopy，CANN 走 copy_ubuf_to_ubuf 即 V 管指令）程序序
//   即硬件保序；PipeBarrier<PIPE_V> 在 3510 编译为空指令，仅作防御性标记。
// · 普通 V 管指令的跨管界面用**命名 hazard 定向事件**（同类改造实测快 13~17%
//   且输出逐位相同）：V 读→MTE3 = WaitVToMte3；V 写→MTE2 = WaitVToMte2；
//   Mmad 读 L0→MTE1 复装 = WaitMToMte1；SplitB 读 L1→MTE2 复写 = WaitMte1ToMte2。
// · ⚠⚠ **VF（__simd_vf__ 异步单元）相邻界面必须 PIPE_ALL，定向事件无效**：
//   实测把 VF 写→MTE3 降为 WaitVToMte3 后，r/u（普通 V 链）逐位正确而
//   c/h（VF 相邻链）全错——VF 的异步完成不被命名 V 管事件闭合。三类界面：
//   VF 写→MTE3 读、MTE3 读→VF 就地写、VF 读→MTE2 复写。
// · 同理 GM→UB（MTE2）写 → VF 读也必须 PIPE_ALL（实测降为 PIPE_MTE2 后
//   pass1 输出 100% 超差而 pass0 正常）。
// · 保留 PIPE_ALL 的其余场景：CubeWaitVec / VecWaitCube 尾随（flag wait 对
//   FIX 写 UB 的可见性未表征，收窄前须 camodel+真机 A/B 且输出逐位相同）、
//   launch 收尾冷路径（不要拿定向事件换冷路径屏障）。
// ===========================================================================
namespace gbc {
namespace sync {

// 核内：Set+Wait 同一事件 id 的全停（功能参考正确性优先；软件流水化留作优化）。
// ⚠ EVENT_ID0 为 cce_aicore_intrinsics.h 的全局枚举；SetFlag<E>/WaitFlag<E> 形参
// 为 int32_t（kernel_event.h SetFlagImpl(int32_t)）。
template <AscendC::HardEvent E>
__aicore__ inline void PipeWait(int32_t id = EVENT_ID0)
{
    AscendC::SetFlag<E>(id);
    AscendC::WaitFlag<E>(id);
}

__aicore__ inline void WaitMte2ToMte1() { PipeWait<AscendC::HardEvent::MTE2_MTE1>(); } // GM→L1 后
__aicore__ inline void WaitMte1ToM() { PipeWait<AscendC::HardEvent::MTE1_M>(); }       // L1→L0/BT 后
__aicore__ inline void WaitMToFix() { PipeWait<AscendC::HardEvent::M_FIX>(); }         // Mmad 后
__aicore__ inline void WaitFixToM() { PipeWait<AscendC::HardEvent::FIX_M>(); }         // drain 后复用 L0C

// ---- 定向化细分（范式 patterns.md 误区3错误3：热循环屏障换命名 hazard 的
// 定向事件，实测同类改造快 13~17% 且输出逐位相同；只排真正相关的那对流水）----
__aicore__ inline void WaitMToMte1() { PipeWait<AscendC::HardEvent::M_MTE1>(); } // Mmad 读 L0A/L0B/BT 后，MTE1 复用装载
__aicore__ inline void WaitMte1ToMte2()
{
    PipeWait<AscendC::HardEvent::MTE1_MTE2>();
} // SplitB 读 L1 b1 后，MTE2 复写 b1
__aicore__ inline void WaitVToMte3() { PipeWait<AscendC::HardEvent::V_MTE3>(); } // V 读消费完 → MTE3（置位/搬出）
__aicore__ inline void WaitVToMte2() { PipeWait<AscendC::HardEvent::V_MTE2>(); } // V 写消费完 → MTE2 复写
// （MTE3→V / VF 相邻界面不设定向事件：VF 异步完成不被命名事件闭合，见文件头）

// ---- 跨核（AIC ↔ 2 AIV）----
constexpr uint16_t FLAG_C2V = 8;
constexpr uint16_t FLAG_V2C = 9;

// CUBE → VECTOR：drain 落 UB 后由 FIX 管置位；两个 AIV 各自 wait。
__aicore__ inline void CubeSignalVec() { AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_C2V); }
__aicore__ inline void VecWaitCube() { AscendC::CrossCoreWaitFlag(FLAG_C2V); }

// VECTOR → CUBE：⚠ barrier 而非计数信号量——两个 AIV 都要 set，cube 恰好消费一次
// （1:1 与 2:2 配对均死锁，实测）。cube 的 wait 在 M 管，但对回灌数据的后续读在
// MTE2/MTE1，故附带全栅栏。
__aicore__ inline void VecSignalCube() { AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_V2C); }
__aicore__ inline void CubeWaitVec()
{
    AscendC::CrossCoreWaitFlag<0x2, PIPE_M>(FLAG_V2C);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace sync
} // namespace gbc

#endif // GRU_BLOCK_CELL_SYNC_H
