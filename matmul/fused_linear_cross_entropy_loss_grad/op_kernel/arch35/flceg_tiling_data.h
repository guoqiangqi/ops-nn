/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flceg_tiling_data.h
 * \brief fused_linear_cross_entropy_loss_grad A5 (DAV_3510/arch35) tiling data structure.
 *
 * 自研 plain struct（DESIGN.md §3.3）：全文禁用废弃宏 BEGIN_TILING_DATA_DEF / TILING_KEY_IS。
 * TCubeTiling 为 CANN 自有库结构，仅组合引用消费（非自研）：
 *   - kernel 侧与 host 侧共用同一头 "kernel_tiling/kernel_tiling.h"（host 树中该路径为符号链接，
 *     指向 asc/include/adv_api/kernel_tiling.h，两侧同一定义——仓先例 transpose_batch_mat_mul /
 *     mat_mul_v3 arch35 同款 include）；
 *   - 采用 AscendC::tiling::TCubeTiling（平铺、公有字段）：host 侧 MatmulApiTiling::GetTiling
 *     提供 kernel-side 结构重载（CANN 9.0.1 matmul_tiling.h L51），直接按字段填充本结构，
 *     序列化按内存布局原样下发；kernel 侧以 stack 指针供 Matmul::Init（api-matmul 反模式：
 *     tiling 元数据严禁经 UB/L1 中转，否则 MPU address access invalid）。
 */

#ifndef FLCEG_TILING_DATA_H
#define FLCEG_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

using FlcegTCubeTiling = AscendC::tiling::TCubeTiling;

#pragma pack(push, 8)
struct alignas(8) FlcegTilingData {
    // ── 全局维度与模式 ──
    int64_t bt;               // 样本 token 数（spec BT ∈ [0, 2^63-1]，支持 BT=0 空 tensor）
    int64_t v;                // 本卡词表分片（spec V ≥ 128）
    int64_t h;                // 隐藏维（spec H ∈ [0, 2^63-1]，支持 H=0 空输出）
    uint32_t tilingKey;       // mode×inDtype×idxDtype 运行期镜像（ASCENDC_TPL_SEL 编码）
    uint32_t blockDim;        // 参与核组数（1 AIC + 1 AIV/组；运行期动态获取，禁硬编码）
    // ── 段2：Vector（U = P·grad[:,None] − onehot·(1−maskBit)[:,None]）──
    uint32_t vecBtTile;       // rb：行方向 tile（16，≤32：DAV_3510 2D strided 搬运 blockCount 上限）
    uint32_t vecVTile;        // cb：列方向 tile（host 自适应，16 对齐）
    uint32_t vecRowCnt;       // ceil(BT / rb)
    uint32_t vecRowTail;      // 尾行块有效行数
    uint32_t vecColCnt;       // ceil(V / cb)
    uint32_t vecColTail;      // 尾列块有效列数
    uint32_t vecTileCnt;      // vecRowCnt × vecColCnt（AIV 间连续分块用）
    // ── 段3：双反向 GEMM（K 维不跨核切分；enAtomic=0；FP32 L0C 累加；输出单次舍入）──
    FlcegTCubeTiling dgradT;  // SetShape(M=BT, N=H, K=V)：A=U(transA=false)、B=weight
    FlcegTCubeTiling wgradT;  // SetShape(M=V, N=H, K=BT)：A=U(transA=true)、B=input
    FlcegTCubeTiling fwdT;    // memSave：SetShape(M=stripeRows, N=V, K=H)：A=input、B=weight(transB)
    uint32_t dgradBlockCnt;   // dgradMIdxCnt × dgradNIdxCnt
    uint32_t wgradBlockCnt;   // wgradMIdxCnt × wgradNIdxCnt
    uint32_t dgradMIdxCnt;    // ceil(BT / dgradT.singleCoreM)
    uint32_t dgradNIdxCnt;    // ceil(H / dgradT.singleCoreN)
    uint32_t wgradMIdxCnt;    // ceil(V / wgradT.singleCoreM)
    uint32_t wgradNIdxCnt;    // ceil(H / wgradT.singleCoreN)
    int32_t dgradTailM;       // dgrad 尾 M 块行数
    int32_t dgradTailN;       // dgrad 尾 N 块列数
    int32_t wgradTailM;       // wgrad 尾 M 块行数
    int32_t wgradTailN;       // wgrad 尾 N 块列数
    // ── 段1：fwdGemm stripe（仅 memSave；高性能模式置 0）──
    uint32_t stripeRows;      // R：stripe 行数（128：16 对齐、≥ rb 且为 rb 整数倍）
    uint32_t stripeCnt;       // ceil(BT / R)
    uint32_t stripeTailRows;  // 尾 stripe 行数
    uint32_t waveCnt;         // ceil(stripeCnt / 2)：双缓冲槽（slot = stripe%2）的 wave 数
    uint32_t fwdMIdxCnt;      // ceil(R / fwdT.singleCoreM)：单 stripe 内 M 块数（A=input 行连续切分）
    uint32_t fwdNIdxCnt;      // ceil(V / fwdT.singleCoreN)：N 块数（transB 列切分，穿刺简化项闭合）
    // ── workspace 布局（GM，host 计算，32B 对齐）──
    int64_t wsUSize;          // U：BT×V×sizeof(inDtype)；BT=0 时为 0
    int64_t wsLogitsSize;     // memSave：2×R×V×4B（stripe 双缓冲槽）；高性能模式为 0
};
#pragma pack(pop)

#endif  // FLCEG_TILING_DATA_H
