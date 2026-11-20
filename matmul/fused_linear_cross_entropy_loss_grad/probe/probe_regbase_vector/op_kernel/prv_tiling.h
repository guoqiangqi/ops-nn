/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details on how to use this file.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* prv_tiling.h — probe_regbase_vector 穿刺 TilingData（plain struct）
 *
 * 穿刺目标（PLAN.md 迭代二 穿刺2）：
 *   Vector 段 RegBase（__VEC_SCOPE__）vs MemBase 兼容基线 A/B 对比；
 *   tile 扩满（UB 248KB 预算）/ 双缓冲流水收益；两 GEMM 形状差异多核映射观察。
 *
 * 设计约束（DESIGN.md Design Contract / 迭代一穿刺先例）：
 *   - 自研 tiling 一律 plain struct（禁用 BEGIN_TILING_DATA_DEF / TILING_KEY_IS）；
 *   - 全部 int32 字段（含 2×TCubeTiling），host/kernel 布局一致，字拷贝安全；
 *   - TCubeTiling 为 CANN 自有结构（AscendC::tiling::TCubeTiling，kernel_tiling.h 尾部
 *     using 提升至全局），仅消费不自研。
 */

#ifndef PROBE_REGBASE_VECTOR_TILING_H
#define PROBE_REGBASE_VECTOR_TILING_H

#include <cstdint>
#include "adv_api/kernel_tiling.h"  // ::TCubeTiling（文件尾 using 提升至全局）

struct PrvTilingData {
    // ── 全局维度 ──
    int32_t bt;            // 样本 token 数
    int32_t v;             // 本卡词表分片大小
    int32_t h;             // 隐藏维（Vector 段不消费，GEMM/host 对账用）
    int32_t maskBytes;     // targetMask 字节数 = ceil(bt/8)
    // ── Vector 段 tile（rb×cb，行 tile 轮转映射 task t → core t % launchNum）──
    int32_t rb;            // 行 tile（16/8；2D 搬运 blockCount≤16 在 DAV_3510 隐式上限内）
    int32_t cb;            // 列 tile（64 倍数，保证 VF load 无 UB 越界 + 32B 行对齐）
    int32_t rowTileCnt;    // ceil(bt/rb)
    int32_t rowTail;       // bt - (rowTileCnt-1)*rb
    // ── 双反向 GEMM 任务映射（映射策略运行期参数化）──
    int32_t gemmMode;      // 0=dgrad-only 1=wgrad-only 2=统一任务池（both）
    int32_t mapMode;       // 0=连续分块 1=轮转分块 2=硬件调度（launch=任务总数，blockIdx 即任务号）
    int32_t dgradMCnt;     // dgrad M 方向块数（M=bt）
    int32_t dgradNCnt;     // dgrad N 方向块数（N=h）
    int32_t dgradBlockCnt;
    int32_t wgradMCnt;     // wgrad M 方向块数（M=v）
    int32_t wgradNCnt;     // wgrad N 方向块数（N=h）
    int32_t wgradBlockCnt;
    int32_t rsv;           // 对齐预留
    // ── GEMM tiling（host 侧 matmul_tiling::MultiCoreMatmulTiling 生成 → 序列化拷入）──
    TCubeTiling dgradT;    // dgrad：M=bt N=h K=v（A=U 非转置，B=weight）
    TCubeTiling wgradT;    // wgrad：M=v N=h K=bt（A=U^T，isTransposeA=true 与模板 IS_TRANS 一致）
};

static_assert(sizeof(PrvTilingData) % sizeof(int32_t) == 0,
    "PrvTilingData must be int32-field aligned for word copy");

// GM tiling → stack 字拷贝（直调先例同款；tiling 严禁经 UB/L1）
template <typename TilingType>
__aicore__ inline void PrvCopyTiling(TilingType* tiling, __gm__ uint8_t* tilingGM)
{
    uint32_t* ptr = reinterpret_cast<uint32_t*>(tiling);
    auto tiling32 = reinterpret_cast<__gm__ uint32_t*>(tilingGM);
    for (uint32_t i = 0; i < sizeof(TilingType) / sizeof(uint32_t); i++, ptr++) {
        *ptr = *(tiling32 + i);
    }
}

#endif  // PROBE_REGBASE_VECTOR_TILING_H
