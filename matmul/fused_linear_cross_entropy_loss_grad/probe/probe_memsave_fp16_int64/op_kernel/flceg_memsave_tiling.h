/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details on using this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* probe_memsave_fp16_int64 — 省显存模式 prologue 模板穿刺（Kernel 直调独立工程）
 *
 * TilingKey(mode=memSave, dtype=fp16, idx=int64)
 * 穿刺目标（PLAN.md 迭代一穿刺列表 穿刺1）：
 *   省显存模式 prologue（fwdGemm 分块产出 + max-shift Exp + Div 归一化重建 P）可复用或形成风险结论
 *   验证场景：省显存模式正常 shape + BT=13 位图尾块（仅读前 BT 个 bit）
 *
 * 穿刺方式（多 kernel 直调，隔离段间 AIC↔AIV 编排风险——段间同步属主线 P-3 POC 范围）：
 *   kernel1 flceg_fwd_gemm   (__cube__)：logits[BTpad,V] FP32 = input[BTpad,H]·weight^T
 *                                    —— AscendC::Matmul 高阶 API（DAV_3510 KFC 路径，C=FP32 直写 GM workspace）
 *   kernel2 flceg_memsave_vector (__vector__)：P = exp(logits − logitsMax)/sumExpLogits（给定全局 max/sum，
 *                                    AP-004 禁止本地重算）→ U = P·grad − onehot·(1−maskBit) → Cast fp16 →
 *                                    U 物化 GM workspace [BTpad,V]（MemBase 兼容 API：Subs/Exp/Divs/Muls/Cast）
 *   kernel3 flceg_bwd_gemm   (__cube__)：dgrad = U·weight（K=V）、wgrad = U^T·input（K=BTpad，
 *                                    isTransposeA=true 免物化转置），enAtomic=0，FP32 L0C 累加单次舍入
 *
 * 本文件为 host/kernel 共享 tiling 头（plain struct，禁用 BEGIN_TILING_DATA_DEF/TILING_KEY_IS）。
 * kernel 侧 TCubeTiling 使用 AscendC::tiling::TCubeTiling（kernel_tiling/kernel_tiling.h 为纯 POD 头，
 * host 侧可直接 include；与 host 侧 optiling::TCubeTiling 字节布局兼容——仓内 950 arch35 先例口径）。
 */

#pragma once

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace FlcegMemsaveProbe {

// Vector 段 tile 常量（host 下发到 tiling，kernel 侧单一真值消费）
constexpr uint32_t FLCEG_PROBE_RB = 16;        // 行 tile：≤32（DAV_3510 2D strided 搬运 blockCount 隐式上限）
constexpr uint32_t FLCEG_PROBE_CB_MAX = 512;  // 列 tile 上限；host 按 V 自适应缩小（8 对齐保证 FP32 行 32B 对齐）

}  // namespace FlcegMemsaveProbe

// 穿刺 tiling 数据：plain struct（alignas(8)，自研 tiling 禁用废弃宏）
// 3 份 TCubeTiling 由 host 侧 matmul_tiling::MatmulApiTiling 产出（CANN 自有库结构，仅消费不自研）
#pragma pack(push, 8)
struct alignas(8) FlcegMemsaveTiling {
    // ── 全局维度 ──
    int64_t bt;        // 真实样本数（位图仅读前 BT 个 bit）
    int64_t btPad;     // 16 对齐后的行数（GEMM M/K 维对齐 + 补零行）
    int64_t v;         // 本卡词表分片（V ≥ 128）
    int64_t h;         // 隐藏维
    // ── Vector 段（省显存 prologue + 更新链 → U 物化）──
    uint32_t vecBtTile;   // rb（固定 16）
    uint32_t vecVTile;    // cb（host 自适应：min(V, 512)，8 对齐）
    uint32_t vecRowCnt;   // ceil(bt / rb)（行块仅覆盖真实 BT 行；补零行由 host memset 保证 U 为 0）
    uint32_t vecRowTail;  // 尾行块行数
    uint32_t vecColCnt;   // ceil(v / cb)
    uint32_t vecColTail;  // 尾列块列数
    uint32_t vecGrid;     // vector kernel 实际 gridDim（AIV 数或 tile 数较小者）
    uint32_t maskBytes;   // ceil(bt / 8)：位图字节数
    // ── fwd GEMM（M 块切分；N=V 不切——transB 列切片规避，穿刺简化项）──
    AscendC::tiling::TCubeTiling fwdT;   // SetShape(BTpad, V, H)：A=input(noTrans) B=weight(trans)
    uint32_t fwdMCnt;                    // ceil(btPad / fwdT.singleCoreM)
    // ── dgrad GEMM（M 块切分；N=H 不切）──
    AscendC::tiling::TCubeTiling dgradT;  // SetShape(BTpad, H, V)：A=U(noTrans) B=weight(noTrans)
    uint32_t dgradMCnt;                    // ceil(btPad / dgradT.singleCoreM)
    // ── wgrad GEMM（穿刺单块：transA 的 M 切分物理列切片规避，简化项）──
    AscendC::tiling::TCubeTiling wgradT;  // SetShape(V, H, BTpad)：A=U(transA=true) B=input(noTrans)
    uint32_t rsv0;
};
#pragma pack(pop)
